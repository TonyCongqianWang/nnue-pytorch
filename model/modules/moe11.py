"""One full-context router for MOE11 complete dense stacks."""

import math
from typing import NamedTuple

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from .moe11_balance import gather_and_solve

EXPERTS = 64
SUPPORTED_EXPERT_COUNTS = (EXPERTS, 128)
MATERIAL_STATES = 240
WING_STATES = 5
CONTEXTS = MATERIAL_STATES**2 * WING_STATES
SCHEMA_HASH = 0x4D4F453D
LOADER_KEY = "moe11"
EMBEDDING_DIM = 512
BALANCE_POWER = -0.65
BALANCE_STRENGTH = 0.50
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


def replace_last_with_uniform_probe(
    ranked_ids: Tensor, generator: torch.Generator, num_experts: int
):
    uniform = torch.randint(
        num_experts - 4,
        ranked_ids.shape[:1],
        device=ranked_ids.device,
        generator=generator,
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
    comparison_id: Tensor | None = None


class JointRouter(nn.Module):
    compare_bias_multiplier: float | None = None
    extra_bias_multipliers: tuple[float, ...] = ()
    inference_bias_multiplier: float = 1.0
    rank_interval: int = 0
    rank_half_life: int = 8192

    @property
    def validation_biases(self):
        comparisons = (
            ()
            if self.compare_bias_multiplier is None
            else (("comparison", self.compare_bias_multiplier),)
        )
        return comparisons + tuple(
            (f"bias_{v}", v) for v in self.extra_bias_multipliers
        )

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
        num_experts: int = EXPERTS,
        bias_decay: float = 1.0,
        bias_update_rate: float = 0.1,
        balance_power: float = BALANCE_POWER,
        rank_interval: int = 0,
        rank_half_life: int = 8192,
        balance_strength: float = BALANCE_STRENGTH,
        balance_max_strength: float = BALANCE_MAX_STRENGTH,
        eval_only_bias: bool = False,
        balance_jitter: float = 0.0,
        balance_jitter_distribution: str = "uniform",
    ):
        super().__init__()
        if num_experts not in SUPPORTED_EXPERT_COUNTS:
            raise ValueError("MOE11 supports 64 or 128 experts")
        self.exploration = exploration
        self.balance = balance
        self.balance_strength = balance_strength
        self.balance_max_strength = balance_max_strength
        self.eval_only_bias = eval_only_bias
        self.balance_jitter = balance_jitter
        self.balance_jitter_distribution = balance_jitter_distribution
        self.dispatch_policy = dispatch_policy
        self.score_range = score_range
        self.bias_span = bias_span
        self.z_loss_weight = z_loss_weight
        self.num_candidates = num_candidates
        self.probe_outside_top_four = False
        self.bias_decay = bias_decay
        self.bias_update_rate = bias_update_rate
        self.seed = seed
        self.feature_hash = feature_hash
        self.probe_step = 0
        self.fields = nn.ModuleList(
            nn.Embedding(size, EMBEDDING_DIM)
            for size in (MATERIAL_STATES, MATERIAL_STATES, WING_STATES)
        )
        for field in self.fields:
            nn.init.uniform_(field.weight, -0.125, 0.125)
        self.projection = nn.Linear(EMBEDDING_DIM, num_experts, bias=False)
        self.register_buffer("bias", torch.zeros(num_experts))
        self.register_buffer("last_dispatch_bias", torch.zeros(num_experts))
        self.register_buffer(
            "uniform", torch.full((num_experts,), 1 / num_experts), persistent=False
        )
        self.rank_interval = rank_interval
        self.rank_half_life = rank_half_life
        self._init_controller_diagnostics(balance_power)
        self._init_bias_diagnostics()
        self.register_buffer("traffic_ema", self.uniform.clone())
        self.register_buffer(
            "primary_counts", torch.zeros(num_experts, dtype=torch.int64)
        )
        self.register_buffer("probe_counts", torch.zeros_like(self.primary_counts))

    @property
    def num_experts(self) -> int:
        return self.projection.out_features

    def _init_controller_diagnostics(self, balance_power: float = BALANCE_POWER):
        target = (
            torch.arange(1, self.num_experts + 1, device=self.uniform.device)
            .float()
            .pow(balance_power)
        )
        self.register_buffer("rank_target", target / target.sum(), persistent=False)
        self.register_buffer("raw_traffic_ema", self.uniform.clone(), persistent=False)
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
        if not hasattr(self, "projection"):
            raise ValueError("Unsupported MOE11 router architecture in pickled model")
        if self.fields[2].num_embeddings != WING_STATES:
            raise ValueError("MOE11 routing schema mismatch in pickled model")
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
        if not hasattr(self, "bias_decay"):
            self.bias_decay = 1.0
        if not hasattr(self, "balance_strength"):
            self.balance_strength = BALANCE_STRENGTH
        if not hasattr(self, "balance_max_strength"):
            self.balance_max_strength = BALANCE_MAX_STRENGTH
        if not hasattr(self, "eval_only_bias"):
            self.eval_only_bias = False
        if not hasattr(self, "balance_jitter"):
            self.balance_jitter = 0.0
        if not hasattr(self, "balance_jitter_distribution"):
            self.balance_jitter_distribution = "uniform"
        if not hasattr(self, "last_starting_bias"):
            self._init_bias_diagnostics()

    def get_extra_state(self):
        state = {
            "schema": SCHEMA_HASH,
            "num_experts": self.num_experts,
            "feature_hash": self.feature_hash,
            "seed": self.seed,
            "probe_step": self.probe_step,
            "score_range": self.score_range,
            "bias_span": self.bias_span,
            "z_loss_weight": self.z_loss_weight,
            "num_candidates": self.num_candidates,
            "bias_decay": self.bias_decay,
            "bias_update_rate": self.bias_update_rate,
            "balance_strength": self.balance_strength,
            "balance_max_strength": self.balance_max_strength,
            "eval_only_bias": self.eval_only_bias,
            "balance_jitter": self.balance_jitter,
            "balance_jitter_distribution": self.balance_jitter_distribution,
        }

        if self.rank_interval:
            # Conversion constructs the model without training options. Keep the
            # active permutation and EMA together with the saved batch counter.
            state.update(
                rank_interval=self.rank_interval,
                rank_half_life=self.rank_half_life,
                raw_traffic_ema=self.raw_traffic_ema.tolist(),
                rank_target=self.rank_target.tolist(),
            )
        return state

    def set_extra_state(self, state):
        if (state["schema"], state["feature_hash"]) != (SCHEMA_HASH, self.feature_hash):
            raise ValueError("MOE11 checkpoint routing or feature schema mismatch")
        if state.get("num_experts", EXPERTS) != self.num_experts:
            raise ValueError("MOE11 checkpoint expert count mismatch")
        self.seed = state["seed"]
        self.probe_step = state["probe_step"]
        if state.get("rank_interval"):
            self.rank_interval = state["rank_interval"]
            self.rank_half_life = state["rank_half_life"]
            for name in ("raw_traffic_ema", "rank_target"):
                buf = getattr(self, name)
                buf.copy_(buf.new_tensor(state[name]))
        self.score_range = state.get("score_range", 0.0)
        self.bias_span = state.get("bias_span", 4.0)
        self.z_loss_weight = state.get("z_loss_weight", 0.0)
        self.num_candidates = state.get("num_candidates", 2)
        self.bias_decay = state.get("bias_decay", 1.0)
        self.bias_update_rate = state.get("bias_update_rate", 0.1)
        self.balance_strength = state.get("balance_strength", BALANCE_STRENGTH)
        self.balance_max_strength = state.get(
            "balance_max_strength", BALANCE_MAX_STRENGTH
        )
        self.eval_only_bias = state.get("eval_only_bias", False)
        self.balance_jitter = state.get("balance_jitter", 0.0)
        self.balance_jitter_distribution = state.get(
            "balance_jitter_distribution", "uniform"
        )

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        with torch.no_grad():
            self.bias.copy_(center(self.bias))
            self.last_dispatch_bias.copy_(center(self.last_dispatch_bias))

    def raw_logits(
        self, context_id: Tensor, weights: tuple[Tensor, ...] | None = None
    ) -> Tensor:
        pair = context_id // WING_STATES
        if weights is None:
            weights = tuple(self.parameters())
        own, enemy, wing, projection = weights
        hidden = (
            F.embedding(pair // MATERIAL_STATES, own).float()
            + F.embedding(pair % MATERIAL_STATES, enemy).float()
            + F.embedding(context_id % WING_STATES, wing).float()
        )
        # Keep router logits in FP32 even if the evaluator uses autocast.
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            return F.linear(F.gelu(hidden), projection.float())

    def dispatch_logits(self, logits: Tensor) -> Tensor:
        if not self.score_range:
            return logits
        return limit_score_range(logits, self.score_range)

    def forward(self, context_id: Tensor) -> Tensor:
        return self.dispatch_logits(self.raw_logits(context_id))

    def inference_ids(self, context_id: Tensor) -> Tensor:
        return self.biased_ids(self(context_id), self.inference_bias_multiplier)

    def biased_ids(self, logits: Tensor, multiplier: float) -> Tensor:
        return (logits + center(self.bias.detach()) * multiplier).argmax(dim=-1)

    def starting_bias(self) -> Tensor:
        if self.eval_only_bias:
            return torch.zeros_like(self.bias)
        return center(self.bias.detach()) * self.bias_decay

    @torch.no_grad()
    def batch_bias(
        self,
        logits: Tensor,
        *,
        record: bool = False,
        starting_bias: Tensor | None = None,
    ) -> Tensor:
        persistent = self.starting_bias() if starting_bias is None else starting_bias
        if not self.balance:
            return persistent
        solved, baseline, target = gather_and_solve(
            logits,
            persistent,
            self.rank_target,
            self.balance_strength,
            self.balance_max_strength,
            self.bias_span,
        )
        if record:
            self.last_baseline_traffic.copy_(baseline)
            self.last_requested_traffic.copy_(target)
        return center(solved)

    def _update_ranking(self, raw_traffic: Tensor, step: int):
        gain = 1 - 2 ** (-1 / self.rank_half_life)
        self.raw_traffic_ema.lerp_(raw_traffic, gain)
        if step % self.rank_interval == 0:
            # Keep the previous order for exact ties. Only the next solve sees
            # the new targets. No expert parameters or optimizer state move.
            shares, prior = self.rank_target.sort(descending=True, stable=True)
            order = self.raw_traffic_ema[prior].argsort(descending=True, stable=True)
            self.rank_target.scatter_(0, prior[order], shares)

    @torch.compiler.disable
    @torch.no_grad()
    def select(self, logits: Tensor, training: bool):
        persistent = self.starting_bias() if training else center(self.bias)
        dispatch_logits = logits
        noise = None
        if training and self.balance_jitter:
            rank = (
                dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
            )
            # Keep jitter independent of the challenger and lambda random streams.
            seed = (
                (self.seed ^ 0xD1B54A32D192ED03)
                + 0x9E3779B97F4A7C15 * self.probe_step
                + rank
            )
            generator = torch.Generator(device=logits.device).manual_seed(seed % 2**64)
            noise = torch.empty_like(logits)
            if self.balance_jitter_distribution == "gaussian":
                noise.normal_(std=self.balance_jitter, generator=generator)
            else:
                noise.uniform_(
                    -self.balance_jitter, self.balance_jitter, generator=generator
                )
            dispatch_logits = logits + noise
        solved = (
            self.batch_bias(dispatch_logits, record=True)
            if training and self.balance
            else persistent
        )
        dispatch = solved if self.dispatch_policy == "batch" else persistent

        scores = dispatch_logits + dispatch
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
                challengers = replace_last_with_uniform_probe(
                    ranked_ids, generator, self.num_experts
                )[:, 1:]
            else:
                random_id = torch.randint(
                    self.num_experts - 1,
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
            # The batch solver already broadcasts global raw traffic when
            # starting from zero without jitter. Otherwise count it separately.
            count_raw = self.rank_interval and (
                not self.eval_only_bias or noise is not None
            )
            counts = torch.zeros_like(self.primary_counts).repeat(
                3 if count_raw else 2, 1
            )
            if count_raw:
                raw_ids = logits.argmax(dim=1)
                counts[2].scatter_add_(0, raw_ids, torch.ones_like(raw_ids))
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
            if self.rank_interval:
                raw = (
                    counts[2].float() / counts[2].sum()
                    if count_raw
                    else self.last_baseline_traffic
                )
                self._update_ranking(raw, step)
            history = self.bias * self.bias_decay if self.eval_only_bias else persistent
            self.bias.copy_(center(history.lerp(solved, self.bias_update_rate)))
            self.probe_step += 1
        forced = primary != logits.argmax(dim=1)
        disagreement = (
            logits + (persistent if training else self.last_dispatch_bias)
        ).argmax(dim=1) != primary
        ids = torch.cat((primary[:, None], challengers), dim=1)
        selected_noise = noise.gather(1, ids) if noise is not None else None
        return ids, dispatch, forced, disagreement, selected_noise

    @torch.no_grad()
    def jitter_assignment_metrics(self, context_id: Tensor, primary: Tensor):
        # Use the same pre-update bias for a separate, clean counterfactual solve.
        logits = self(context_id).detach()
        clean_bias = self.batch_bias(logits, starting_bias=self.last_starting_bias)
        clean_primary = (logits + clean_bias).argmax(dim=1)
        changed = primary != clean_primary

        bottom = torch.zeros_like(self.traffic_ema, dtype=torch.bool)
        bottom[self.traffic_ema.topk(self.num_experts // 4, largest=False).indices] = (
            True
        )
        return {
            "jitter_assignment_flip_rate": changed.float().mean(),
            "jitter_bottom_quarter_gained_rate": (changed & bottom[primary])
            .float()
            .mean(),
            "jitter_bottom_quarter_lost_rate": (changed & bottom[clean_primary])
            .float()
            .mean(),
        }

    def candidates(self, context_id: Tensor, training: bool) -> RouteCandidates:
        raw = self.raw_logits(context_id)
        logits = self.dispatch_logits(raw)
        ids, _, forced, disagreement, noise = self.select(logits.detach(), training)
        selected_scores = raw.gather(1, ids)
        if noise is not None:
            # Reuse the dispatch draw for soft routing and recovery, without bias.
            selected_scores = selected_scores + noise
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
            torch.stack(
                [self.biased_ids(logits, v) for _, v in self.validation_biases], dim=1
            )
            if not training and self.validation_biases
            else None,
        )

    @torch.no_grad()
    def lookup_table(
        self,
        chunk_size: int = 8192,
        *,
        unbiased: bool = False,
        multiplier: float | None = None,
    ) -> Tensor:
        # Build from the current weights and frozen bias on every export.
        if multiplier is None:
            multiplier = self.inference_bias_multiplier
        device = self.bias.device
        table = torch.empty(CONTEXTS, dtype=torch.uint8, device=device)
        for start in range(0, CONTEXTS, chunk_size):
            end = min(start + chunk_size, CONTEXTS)
            ids = torch.arange(start, end, device=device)
            table[start:end] = self.biased_ids(
                self(ids), 0.0 if unbiased else multiplier
            )
        return table
