"""One full-context router for MOE11's 64 complete dense stacks."""

from typing import NamedTuple

import torch
import torch.distributed as dist
from torch import Tensor, nn

from .moe11_balance import gather_and_solve

EXPERTS = 64
MATERIAL_STATES = 240
KING_STATES = 8
WING_STATES = 5
CONTEXTS = MATERIAL_STATES**2 * KING_STATES * WING_STATES
SCHEMA_HASH = 0x4D4F453B
LOADER_KEY = "moe11"


def relative_pawns(total: int, pawns: int) -> int:
    officers = total - pawns
    if not pawns:
        return 0
    if pawns <= officers:
        return 1
    return 2 if pawns <= officers + 2 else 3


MATERIAL = sorted(
    {
        (total, relative_pawns(total, pawns), heavy)
        for total in range(16)
        for pawns in range(min(8, total) + 1)
        for heavy, minimum in enumerate((1, 3, 1, 3, 0, 1))
        if total - pawns >= minimum and (heavy != 4 or total == pawns)
    }
)
assert len(MATERIAL) == MATERIAL_STATES


def center(bias: Tensor) -> Tensor:
    return bias - bias.mean()


class RoutePair(NamedTuple):
    primary: Tensor
    challenger: Tensor
    scores: Tensor
    forced: Tensor
    disagreement: Tensor


class JointRouter(nn.Module):
    def __init__(
        self,
        exploration: float,
        balance: bool,
        seed: int,
        feature_hash: int,
        *,
        dispatch_policy: str = "batch",
    ):
        super().__init__()
        self.exploration = exploration
        self.balance = balance
        self.dispatch_policy = dispatch_policy
        self.seed = seed
        self.feature_hash = feature_hash
        self.probe_step = 0
        # Each expert learns a linear score plus a nonlinear interaction of the
        # same eight context fields. Elementwise FP32 keeps export independent
        # of GEMM precision and of the number of contexts evaluated at once.
        self.fields = nn.ModuleList(
            nn.Embedding(size, 2 * EXPERTS)
            for size in (16, 4, 6, 16, 4, 6, WING_STATES, KING_STATES)
        )
        for field in self.fields:
            nn.init.uniform_(field.weight, -0.125, 0.125)
        self.register_buffer("material", torch.tensor(MATERIAL), persistent=False)
        self.register_buffer("bias", torch.zeros(EXPERTS))
        self.register_buffer("last_dispatch_bias", torch.zeros(EXPERTS))
        self.register_buffer(
            "uniform", torch.full((EXPERTS,), 1 / EXPERTS), persistent=False
        )
        self.register_buffer("traffic_ema", self.uniform.clone())
        self.register_buffer("primary_counts", torch.zeros(EXPERTS, dtype=torch.int64))
        self.register_buffer("probe_counts", torch.zeros_like(self.primary_counts))

    def get_extra_state(self):
        return {
            "schema": SCHEMA_HASH,
            "feature_hash": self.feature_hash,
            "seed": self.seed,
            "probe_step": self.probe_step,
        }

    def set_extra_state(self, state):
        if (state["schema"], state["feature_hash"]) != (SCHEMA_HASH, self.feature_hash):
            raise ValueError("MOE11 checkpoint routing or feature schema mismatch")
        self.seed = state["seed"]
        self.probe_step = state["probe_step"]

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        with torch.no_grad():
            self.bias.copy_(center(self.bias))
            self.last_dispatch_bias.copy_(center(self.last_dispatch_bias))

    def forward(self, context_id: Tensor) -> Tensor:
        material, geometry = (
            context_id // (KING_STATES * WING_STATES),
            context_id % (KING_STATES * WING_STATES),
        )
        own = self.material[material // MATERIAL_STATES].unbind(-1)
        enemy = self.material[material % MATERIAL_STATES].unbind(-1)
        inputs = (*own, *enemy, geometry // KING_STATES, geometry % KING_STATES)
        hidden = self.fields[0](inputs[0]).float()
        for field, ids in zip(self.fields[1:], inputs[1:]):
            hidden = hidden + field(ids).float()
        linear, interaction = hidden.chunk(2, dim=-1)
        return linear + interaction.relu()

    def inference_ids(self, context_id: Tensor) -> Tensor:
        return (self(context_id) + center(self.bias.detach())).argmax(dim=-1)

    @torch.no_grad()
    def batch_bias(self, logits: Tensor) -> Tensor:
        persistent = center(self.bias)
        if not self.balance:
            return persistent
        return center(
            gather_and_solve(logits, persistent, self.uniform, self.traffic_ema)
        )

    @torch.compiler.disable
    @torch.no_grad()
    def select(self, logits: Tensor, training: bool):
        persistent = center(self.bias)
        solved = self.batch_bias(logits) if training and self.balance else persistent
        dispatch = solved if self.dispatch_policy == "batch" else persistent

        scores = logits + dispatch
        primary = scores.argmax(dim=1)
        runner_up = scores.scatter(1, primary[:, None], -torch.inf).argmax(dim=1)
        if training:
            distributed = dist.is_available() and dist.is_initialized()
            rank = dist.get_rank() if distributed else 0
            # A saved counter and base seed define a fresh stream per rank and
            # training step, independent of lambda jitter and validation.
            generator = torch.Generator(device=logits.device).manual_seed(
                (self.seed + 0x9E3779B97F4A7C15 * self.probe_step + rank) % 2**64
            )
            random_id = torch.randint(
                EXPERTS - 1, primary.shape, device=primary.device, generator=generator
            )
            random_id = random_id + (random_id >= primary)
            explore = (
                torch.rand(primary.shape, device=primary.device, generator=generator)
                < self.exploration
            )
            challenger = torch.where(explore, random_id, runner_up)
            counts = torch.zeros_like(self.primary_counts).repeat(2, 1)
            counts[0].scatter_add_(0, primary, torch.ones_like(primary))
            counts[1].scatter_add_(0, challenger, torch.ones_like(challenger))
            if distributed:
                dist.all_reduce(counts)
            self.primary_counts.add_(counts[0])
            self.probe_counts.add_(counts[1])
            self.traffic_ema.lerp_(counts[0].float() / counts[0].sum(), 0.01)
            self.last_dispatch_bias.copy_(dispatch)
            self.bias.copy_(center(persistent.lerp(solved, 0.1)))
            self.probe_step += 1
        else:
            challenger = runner_up
        forced = primary != logits.argmax(dim=1)
        disagreement = (
            logits + (persistent if training else self.last_dispatch_bias)
        ).argmax(dim=1) != primary
        return (
            torch.stack((primary, challenger), dim=-1),
            dispatch,
            forced,
            disagreement,
        )

    def pair(self, context_id: Tensor, training: bool) -> RoutePair:
        logits = self(context_id)
        ids, dispatch, forced, disagreement = self.select(logits.detach(), training)
        selected_scores = logits.gather(1, ids) + dispatch[ids]
        return RoutePair(ids[:, 0], ids[:, 1], selected_scores, forced, disagreement)

    @torch.no_grad()
    def lookup_table(self, chunk_size: int = 8192) -> Tensor:
        # Build from the current weights and frozen bias on every export.
        device = self.bias.device
        table = torch.empty(CONTEXTS, dtype=torch.uint8, device=device)
        for start in range(0, CONTEXTS, chunk_size):
            end = min(start + chunk_size, CONTEXTS)
            ids = torch.arange(start, end, device=device)
            table[start:end] = self.inference_ids(ids)
        return table
