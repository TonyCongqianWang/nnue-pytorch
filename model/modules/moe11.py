"""One full-context router for MOE11's 64 complete dense stacks."""

import math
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
BALANCE_POWER = 0.55
BALANCE_STRENGTH = 0.40
BALANCE_MAX_STRENGTH = 1.0
TRAFFIC_DECAY = 0.90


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


def limit_score_range(logits: Tensor, maximum: float) -> Tensor:
    # Positive row-wise rescaling preserves raw top-1 preferences.
    logits = logits - logits.mean(dim=1, keepdim=True)
    span = logits.amax(dim=1, keepdim=True) - logits.amin(dim=1, keepdim=True)
    return logits * (maximum / span.clamp_min(maximum))


def router_z_loss(logits: Tensor) -> Tensor:
    centered = logits - logits.mean(dim=-1, keepdim=True)
    z = centered.logsumexp(dim=-1)
    floor = math.log(logits.shape[-1])
    # Remove the constant value at uniform logits for reporting clarity.
    return ((z - floor) * (z + floor)).mean()


def replace_last_with_uniform_probe(ranked_ids: Tensor, generator: torch.Generator):
    uniform = torch.randint(
        EXPERTS - 4, ranked_ids.shape[:1], device=ranked_ids.device, generator=generator
    )
    for blocked in ranked_ids.sort(dim=1).values.unbind(dim=1):
        uniform = uniform + (uniform >= blocked)
    return torch.cat((ranked_ids[:, :3], uniform[:, None]), dim=1)


class RouteCandidates(NamedTuple):
    primary: Tensor
    challengers: Tensor
    scores: Tensor
    forced: Tensor
    disagreement: Tensor
    z_loss: Tensor
    raw_logit_span: Tensor


class JointRouter(nn.Module):
    def __init__(
        self,
        exploration: float,
        balance: bool,
        seed: int,
        feature_hash: int,
        *,
        dispatch_policy: str = "batch",
        score_range: float = 0.0,
        bias_span: float = 0.0,
        z_loss_weight: float = 1e-4,
        num_candidates: int = 2,
        balance_source: str = "ema",
        bias_decay: float = 1.0,
        bias_update_rate: float = 0.1,
        soft_bias: str = "dispatch",
    ):
        super().__init__()
        self.exploration = exploration
        self.balance = balance
        self.dispatch_policy = dispatch_policy
        self.score_range = score_range
        self.bias_span = bias_span
        self.z_loss_weight = z_loss_weight
        self.num_candidates = num_candidates
        self.probe_outside_top_four = False
        self.balance_source = balance_source
        self.bias_decay = bias_decay
        self.bias_update_rate = bias_update_rate
        self.soft_bias = soft_bias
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
        self._init_controller_diagnostics()
        self._init_bias_diagnostics()
        self.register_buffer("traffic_ema", self.uniform.clone())
        self.register_buffer("primary_counts", torch.zeros(EXPERTS, dtype=torch.int64))
        self.register_buffer("probe_counts", torch.zeros_like(self.primary_counts))

    def _init_controller_diagnostics(self):
        target = (
            torch.arange(1, EXPERTS + 1, device=self.uniform.device)
            .float()
            .pow(-BALANCE_POWER)
        )
        self.register_buffer("rank_target", target / target.sum(), persistent=False)
        for name in (
            "last_baseline_traffic",
            "last_requested_traffic",
            "last_actual_traffic",
        ):
            self.register_buffer(name, self.uniform.clone(), persistent=False)

    def _init_bias_diagnostics(self):
        self.register_buffer(
            "last_starting_bias", torch.zeros_like(self.bias), persistent=False
        )
        self.register_buffer(
            "last_solved_bias", torch.zeros_like(self.bias), persistent=False
        )

    def __setstate__(self, state):
        super().__setstate__(state)
        if not hasattr(self, "score_range"):
            self.score_range = 0.0
            self._init_controller_diagnostics()
        if not hasattr(self, "bias_span"):
            self.bias_span = 4.0
            self.z_loss_weight = 0.0
        if not hasattr(self, "num_candidates"):
            self.num_candidates = 2
        if not hasattr(self, "probe_outside_top_four"):
            self.probe_outside_top_four = False
        if not hasattr(self, "bias_update_rate"):
            self.bias_update_rate = 0.1
        if not hasattr(self, "balance_source"):
            self.balance_source = "ema"
            self.bias_decay = 1.0
            self.soft_bias = "dispatch"
            self._init_bias_diagnostics()

    def get_extra_state(self):
        return {
            "schema": SCHEMA_HASH,
            "feature_hash": self.feature_hash,
            "seed": self.seed,
            "probe_step": self.probe_step,
            "score_range": self.score_range,
            "bias_span": self.bias_span,
            "z_loss_weight": self.z_loss_weight,
            "num_candidates": self.num_candidates,
            "balance_source": self.balance_source,
            "bias_decay": self.bias_decay,
            "bias_update_rate": self.bias_update_rate,
            "soft_bias": self.soft_bias,
        }

    def set_extra_state(self, state):
        if (state["schema"], state["feature_hash"]) != (SCHEMA_HASH, self.feature_hash):
            raise ValueError("MOE11 checkpoint routing or feature schema mismatch")
        self.seed = state["seed"]
        self.probe_step = state["probe_step"]
        self.score_range = state.get("score_range", 0.0)
        self.bias_span = state.get("bias_span", 4.0)
        self.z_loss_weight = state.get("z_loss_weight", 0.0)
        self.num_candidates = state.get("num_candidates", 2)
        self.balance_source = state.get("balance_source", "ema")
        self.bias_decay = state.get("bias_decay", 1.0)
        self.bias_update_rate = state.get("bias_update_rate", 0.1)
        self.soft_bias = state.get("soft_bias", "dispatch")

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        with torch.no_grad():
            self.bias.copy_(center(self.bias))
            self.last_dispatch_bias.copy_(center(self.last_dispatch_bias))

    def raw_logits(self, context_id: Tensor) -> Tensor:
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

    def dispatch_logits(self, logits: Tensor) -> Tensor:
        if not self.score_range:
            return logits
        return limit_score_range(logits, self.score_range)

    def forward(self, context_id: Tensor) -> Tensor:
        return self.dispatch_logits(self.raw_logits(context_id))

    def inference_ids(self, context_id: Tensor) -> Tensor:
        return (self(context_id) + center(self.bias.detach())).argmax(dim=-1)

    def starting_bias(self) -> Tensor:
        return center(self.bias.detach()) * self.bias_decay

    @torch.no_grad()
    def batch_bias(self, logits: Tensor, *, record: bool = False) -> Tensor:
        persistent = self.starting_bias()
        if not self.balance:
            return persistent
        solved, baseline, target = gather_and_solve(
            logits,
            persistent,
            self.rank_target,
            self.traffic_ema,
            BALANCE_STRENGTH,
            BALANCE_MAX_STRENGTH,
            self.bias_span,
            from_batch=self.balance_source == "batch",
        )
        if record:
            self.last_baseline_traffic.copy_(baseline)
            self.last_requested_traffic.copy_(target)
        return center(solved)

    @torch.compiler.disable
    @torch.no_grad()
    def select(self, logits: Tensor, training: bool):
        persistent = self.starting_bias() if training else center(self.bias)
        solved = (
            self.batch_bias(logits, record=True)
            if training and self.balance
            else persistent
        )
        dispatch = solved if self.dispatch_policy == "batch" else persistent

        scores = logits + dispatch
        primary = scores.argmax(dim=1)
        remaining = scores.scatter(1, primary[:, None], -torch.inf)
        if self.num_candidates == 2:
            challengers = remaining.argmax(dim=1, keepdim=True)
        else:
            challengers = remaining.topk(self.num_candidates - 1, dim=1).indices
        if training and (
            self.probe_outside_top_four
            or (self.num_candidates == 2 and self.exploration)
        ):
            distributed = dist.is_available() and dist.is_initialized()
            rank = dist.get_rank() if distributed else 0
            # A saved counter and base seed define a fresh stream per rank and
            # training step, independent of lambda jitter and validation.
            generator = torch.Generator(device=logits.device).manual_seed(
                (self.seed + 0x9E3779B97F4A7C15 * self.probe_step + rank) % 2**64
            )
            if self.probe_outside_top_four:
                ranked_ids = torch.cat((primary[:, None], challengers), dim=1)
                challengers = replace_last_with_uniform_probe(ranked_ids, generator)[
                    :, 1:
                ]
            else:
                random_id = torch.randint(
                    EXPERTS - 1,
                    primary.shape,
                    device=primary.device,
                    generator=generator,
                )
                random_id = random_id + (random_id >= primary)
                explore = (
                    torch.rand(
                        primary.shape, device=primary.device, generator=generator
                    )
                    < self.exploration
                )
                challengers = torch.where(
                    explore[:, None], random_id[:, None], challengers
                )
        if training:
            counts = torch.zeros_like(self.primary_counts).repeat(2, 1)
            counts[0].scatter_add_(0, primary, torch.ones_like(primary))
            probes = challengers.flatten()
            counts[1].scatter_add_(0, probes, torch.ones_like(probes))
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(counts)
            self.primary_counts.add_(counts[0])
            self.probe_counts.add_(counts[1])
            traffic = counts[0].float() / counts[0].sum()
            self.last_actual_traffic.copy_(traffic)
            # Bias correction gives the first observed batch full weight.
            step = self.probe_step + 1
            gain = (1 - TRAFFIC_DECAY) / (1 - TRAFFIC_DECAY**step)
            self.traffic_ema.lerp_(traffic, gain)
            self.last_dispatch_bias.copy_(dispatch)
            self.last_starting_bias.copy_(persistent)
            self.last_solved_bias.copy_(solved)
            self.bias.copy_(center(persistent.lerp(solved, self.bias_update_rate)))
            self.probe_step += 1
        forced = primary != logits.argmax(dim=1)
        disagreement = (
            logits + (persistent if training else self.last_dispatch_bias)
        ).argmax(dim=1) != primary
        return (
            torch.cat((primary[:, None], challengers), dim=1),
            dispatch,
            forced,
            disagreement,
        )

    def candidates(self, context_id: Tensor, training: bool) -> RouteCandidates:
        raw = self.raw_logits(context_id)
        logits = self.dispatch_logits(raw)
        # Selection updates the persistent buffer after collecting training traffic.
        soft_bias = (
            self.starting_bias()
            if training and self.soft_bias == "persistent"
            else None
        )
        ids, dispatch, forced, disagreement = self.select(logits.detach(), training)
        score_bias = dispatch if soft_bias is None else soft_bias
        selected_scores = logits.gather(1, ids) + score_bias[ids]
        detached = raw.detach()
        span = (detached.amax(dim=-1) - detached.amin(dim=-1)).mean()
        return RouteCandidates(
            ids[:, 0],
            ids[:, 1:],
            selected_scores,
            forced,
            disagreement,
            router_z_loss(raw),
            span,
        )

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
