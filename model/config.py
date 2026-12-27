import math
from dataclasses import dataclass, field
from typing import Annotated, Literal

import tyro
from tyro.conf import OmitArgPrefixes

from .modules import FeatureConfig, LayerStacksConfig
from .modules.moe11 import (
    BALANCE_MAX_STRENGTH,
    BALANCE_POWER,
    BALANCE_STRENGTH,
    EXPERTS,
    SUPPORTED_EXPERT_COUNTS,
)
from .optimizers import OptimizerConfig
from .quantize import QuantizationConfig


# 3 layer fully connected network
@dataclass(kw_only=True)
class ModelConfig(LayerStacksConfig):
    moe11: Annotated[bool, tyro.conf.arg(name="moe", aliases=("--moe11",))] = False
    """Learn one joint route for complete dense stacks."""
    moe_experts: int = EXPERTS
    """Number of learned dense stacks, either 64 or 128."""
    moe11_alpha: Annotated[
        float, tyro.conf.arg(name="moe-alpha", aliases=("--moe11-alpha",))
    ] = 1.0
    """Weight of the MOE11 candidate routing loss."""
    moe11_temperature: Annotated[
        float, tyro.conf.arg(name="moe-temperature", aliases=("--moe11-temperature",))
    ] = 1.0
    """Temperature for the biased candidate scores."""
    moe_kl_tau: float | None = None
    """Candidate loss temperature for forward KL. None uses expected loss."""
    moe_kl_smoothing: float = 0.05
    """Uniform smoothing fraction for the KL target distribution."""
    moe_margin_weight: float = 0.0
    """Auxiliary weight for correcting missed winning challengers."""
    moe_margin: float = 0.35
    """Raw score lead at which the challenger correction stops."""
    moe_margin_gain_scale: float = 0.002
    """Loss advantage at which the correction reaches full weight."""
    moe_margin_max_amplification: float = 1.0
    """Maximum margin multiplier as challenger probability approaches zero."""
    moe_margin_probability_scale: float = 0.014
    """Challenger probability where the extra margin multiplier is half its maximum."""
    moe11_candidates: Annotated[
        int, tyro.conf.arg(name="moe-candidates", aliases=("--moe11-candidates",))
    ] = 2
    """Number of experts in the routing objective, including the hard primary."""
    moe11_exploration: Annotated[
        float, tyro.conf.arg(name="moe-exploration", aliases=("--moe11-exploration",))
    ] = 0.05
    """Probability of a uniform challenger in Soft2. Soft4 uses ranked candidates."""
    moe11_dispatch: Annotated[
        Literal["batch", "persistent"],
        tyro.conf.arg(name="moe-dispatch", aliases=("--moe11-dispatch",)),
    ] = "batch"
    """Use the batch solve for dispatch, or use the persistent bias with next-batch updates."""
    moe11_bias_decay: Annotated[
        float, tyro.conf.arg(name="moe-bias-decay", aliases=("--moe11-bias-decay",))
    ] = 1.0
    """Retention of the previous bias before the solve or evaluation-only EMA update."""
    moe11_bias_update_rate: Annotated[
        float,
        tyro.conf.arg(
            name="moe-bias-update-rate", aliases=("--moe11-bias-update-rate",)
        ),
    ] = 0.1
    """Weight of the batch solution when updating persistent bias."""
    moe11_score_range: Annotated[
        float, tyro.conf.arg(name="moe-score-range", aliases=("--moe11-score-range",))
    ] = 0.0
    """Maximum per-position logit span. Zero disables the cap."""
    moe11_bias_span: Annotated[
        float, tyro.conf.arg(name="moe-bias-span", aliases=("--moe11-bias-span",))
    ] = 0.0
    """Maximum span of the controller's solved bias. Zero disables the cap."""
    moe11_z_loss_weight: Annotated[
        float,
        tyro.conf.arg(name="moe-z-loss-weight", aliases=("--moe11-z-loss-weight",)),
    ] = 1e-4
    """Weight of the centered pre-bias router z-loss."""
    moe11_balance: Annotated[
        bool, tyro.conf.arg(name="moe-balance", aliases=("--moe11-balance",))
    ] = True
    """Solve a detached dispatch bias on each training batch."""
    moe_balance_strength: float = BALANCE_STRENGTH
    """Lower bound on the batch controller's shrinkage toward the power-law target."""
    moe_balance_max_strength: float = BALANCE_MAX_STRENGTH
    """Upper bound on recovery. Set equal to the lower bound for flat shrinkage."""
    moe_eval_only_bias: bool = False
    """Keep the bias EMA for validation and export, starting each training solve at zero."""
    moe_compare_bias_multiplier: float | None = None
    """Also validate and export a second LUT using this fraction of the frozen bias."""
    moe_validation_bias_multipliers: str = ""
    """Additional comma-separated frozen bias multipliers for validation and LUT export."""
    moe_balance_jitter: float = 0.0
    """Shared jitter scale for training dispatch and routing loss. Zero disables it."""
    moe_balance_jitter_distribution: Literal["uniform", "gaussian"] = "uniform"
    """Uniform uses the scale as its half-width. Gaussian uses it as its standard deviation."""
    moe_rank_interval: int = 0
    """Reassign power-law targets after this many training batches. Zero keeps fixed ranks."""
    moe_rank_half_life: int = 8192
    """Half-life in training batches of the raw routing traffic used for ranking."""
    moe_balance_power: float = BALANCE_POWER
    """Exponent applied to the one-based expert rank to set target traffic."""
    moe11_probe_seed: Annotated[
        int, tyro.conf.arg(name="moe-probe-seed", aliases=("--moe11-probe-seed",))
    ] = 11
    """Base seed for the checkpointed challenger streams."""
    moe11_probe_chunk: Annotated[
        int, tyro.conf.arg(name="moe-probe-chunk", aliases=("--moe11-probe-chunk",))
    ] = 8192
    """Maximum rows per no-grad dense probe chunk."""

    def validation_bias_multipliers(self) -> tuple[float, ...]:
        if not self.moe_validation_bias_multipliers:
            return ()
        return tuple(float(v) for v in self.moe_validation_bias_multipliers.split(","))

    def __post_init__(self):
        if not self.moe11:
            return
        for name in ("moe11_score_range", "moe11_bias_span", "moe11_z_loss_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.moe11_dispatch not in ("batch", "persistent"):
            raise ValueError("MOE11 dispatch policy must be batch or persistent")
        if not 0.0 <= self.moe11_bias_decay <= 1.0:
            raise ValueError("MOE11 bias decay must be between zero and one")
        if not 0.0 <= self.moe11_bias_update_rate <= 1.0:
            raise ValueError("MOE11 bias update rate must be between zero and one")
        if not 0 <= self.moe_balance_strength <= BALANCE_MAX_STRENGTH:
            raise ValueError("MoE balance strength must be between zero and one")
        if not self.moe_balance_strength <= self.moe_balance_max_strength <= 1:
            raise ValueError("MoE maximum strength must be between strength and one")
        if self.moe_compare_bias_multiplier is not None and not (
            0 <= self.moe_compare_bias_multiplier <= 1
        ):
            raise ValueError("Comparison bias multiplier must be between zero and one")
        extra = self.validation_bias_multipliers()
        if any(
            not 0 <= v < 1 or v == self.moe_compare_bias_multiplier for v in extra
        ) or len(set(extra)) != len(extra):
            raise ValueError(
                "Additional validation multipliers must be unique, in [0,1), and distinct from the comparison"
            )
        if self.moe_eval_only_bias and (
            not self.moe11_balance or self.moe11_dispatch != "batch"
        ):
            raise ValueError("Evaluation-only bias requires batch balancing")
        if not math.isfinite(self.moe_balance_jitter) or self.moe_balance_jitter < 0:
            raise ValueError("MoE balance jitter must be finite and nonnegative")
        if self.moe_balance_jitter and (
            not self.moe11_balance or self.moe11_dispatch != "batch"
        ):
            raise ValueError("MoE balance jitter requires batch balancing")
        if self.moe_rank_interval < 0 or self.moe_rank_half_life <= 0:
            raise ValueError(
                "MoE ranking requires a nonnegative interval and positive half-life"
            )
        if self.moe_rank_interval and not self.moe11_balance:
            raise ValueError("MoE ranking requires balancing")
        if not math.isfinite(self.moe_balance_power) or self.moe_balance_power > 0:
            raise ValueError("MoE balance power must be finite and nonpositive")
        if self.ls_remap_data or self.ls_remap_table:
            raise ValueError("MOE11 requires all experts; clear layer-stack remapping")
        if self.moe_experts not in SUPPORTED_EXPERT_COUNTS:
            raise ValueError("MOE11 supports 64 or 128 experts")
        if not math.isfinite(self.moe11_alpha) or self.moe11_alpha < 0:
            raise ValueError("MOE11 alpha must be finite and nonnegative")
        if not math.isfinite(self.moe11_temperature) or self.moe11_temperature <= 0:
            raise ValueError("MOE11 temperature must be finite and positive")
        if self.moe_kl_tau is not None and (
            not math.isfinite(self.moe_kl_tau) or self.moe_kl_tau <= 0
        ):
            raise ValueError("MoE KL tau must be finite and positive")
        if not 0 <= self.moe_kl_smoothing <= 1:
            raise ValueError("MoE KL smoothing must be between zero and one")
        if not math.isfinite(self.moe_margin_weight) or self.moe_margin_weight < 0:
            raise ValueError("MoE margin weight must be finite and nonnegative")
        if self.moe_margin_weight:
            if not math.isfinite(self.moe_margin) or self.moe_margin <= 0:
                raise ValueError("MoE margin must be finite and positive")
            if (
                not math.isfinite(self.moe_margin_gain_scale)
                or self.moe_margin_gain_scale <= 0
            ):
                raise ValueError("MoE margin gain scale must be finite and positive")
        if (
            not math.isfinite(self.moe_margin_max_amplification)
            or self.moe_margin_max_amplification < 1
        ):
            raise ValueError(
                "MoE margin max amplification must be finite and at least one"
            )
        if not 0 < self.moe_margin_probability_scale <= 1:
            raise ValueError("MoE margin probability scale must be in (0, 1]")
        if self.moe11_candidates not in (2, 4):
            raise ValueError("MOE11 supports two or four candidates")
        if self.moe11_candidates == 4 and self.moe11_exploration:
            raise ValueError("Set MOE11 exploration to zero for deterministic Soft4")
        if not 0 <= self.moe11_exploration <= 1 or self.moe11_probe_chunk < 1:
            raise ValueError(
                "Invalid MOE11 exploration probability or probe chunk size"
            )

    @staticmethod
    def add_model_args(parser):
        parser.add_argument(
            "--l1",
            dest="L1",
            type=int,
            default=ModelConfig.L1,
        )
        parser.add_argument(
            "--l2",
            dest="L2",
            type=int,
            default=ModelConfig.L2,
        )

    @staticmethod
    def get_model_config(args) -> "ModelConfig":
        config = ModelConfig()
        config.L1 = args.L1
        config.L2 = args.L2
        return config

    # Not omitting prefix on purpose.
    quantize_config: QuantizationConfig = field(default_factory=QuantizationConfig)


@dataclass(kw_only=True)
class LambdaConfig:
    start_lambda: float | None = None
    """lambda to use at first epoch."""
    end_lambda: float | None = None
    """lambda to use at last epoch."""
    jitter_lambda_sample: float = 0.0035
    """std of normal distributed per sample jitter to add to lambda (0.0 = no jitter)."""
    jitter_lambda_batch: float = 0.007
    """std of normal distributed per batch jitter to add to lambda (0.0 = no jitter)."""
    jitter_decay_lambda_batch: float = 0.999
    """decay of batch jitter (0.0 means full decay -> independent jitter per batch. 1.0 = no decay, not allowed)."""
    lambda_: Annotated[float, tyro.conf.arg(name="lambda")] = 1.0
    """1.0=train on evaluations, 0.0=train on game results, interpolates between (default=1.0)."""
    lambda_schedule_steps: int = -1
    """Number of steps for the lambda schedule (default=-1, disabled/fallback to max_steps)."""
    lambda_cycle_warmup_pct: float = 0.25
    """Warmup percentage of the cycle steps."""
    lambda_cycle_delta: float = -0.3
    """The maximum delta added to the linear lambda change during the peak of the cycle."""
    lambda_cycle_jitter: bool = True
    """If True, the lambda jitter (both batch and sample) will be scaled by the cosine factor (0 to 1) of the cycle."""

    def __post_init__(self):
        if (self.start_lambda is not None) != (self.end_lambda is not None):
            raise ValueError(
                "Either both or none of start_lambda and end_lambda must be specified."
            )
        if self.start_lambda is None:
            self.start_lambda = self.lambda_
        if self.end_lambda is None:
            self.end_lambda = self.lambda_

        if (
            self.jitter_decay_lambda_batch < 0.0
            or self.jitter_decay_lambda_batch >= 1.0
        ):
            raise ValueError(
                "jitter_decay_lambda_batch must be in the range [0.0, 1.0)."
            )
        if self.jitter_lambda_batch < 0.0 or self.jitter_lambda_sample < 0.0:
            raise ValueError(
                "jitter_lambda_batch and jitter_lambda_sample must be non-negative."
            )
        if self.lambda_schedule_steps >= 0:
            if self.lambda_schedule_steps == 0:
                raise ValueError("lambda_schedule_steps must be positive.")
            if self.lambda_cycle_warmup_pct < 0.0 or self.lambda_cycle_warmup_pct > 1.0:
                raise ValueError(
                    "lambda_cycle_warmup_pct must be in the range [0.0, 1.0]."
                )


# parameters needed for the definition of the loss
@dataclass(kw_only=True)
class LossParams:
    in_offset: float = 285.2706341467852
    """offset for conversion to win on input"""
    out_offset: float = 289.1258344152218
    """offset for conversion to win on output"""
    in_scaling: float = 295.6539508488627
    """scaling for conversion to win on input"""
    out_scaling: float = 379.98724077106635
    """scaling for conversion to win on output"""
    lambda_config: OmitArgPrefixes[LambdaConfig] = field(default_factory=LambdaConfig)
    """lambda configuration parameters"""
    pow_exp: float = 2.4340402395048404
    """exponent of the power law used for the mean error"""
    qp_asymmetry: float = 0.22866886710086187
    """Adjust loss if q (prediction) > p (reference)"""
    w1: float = 0.0
    """weight boost parameter 1 (default=0.0)"""
    w2: float = 0.5
    """weight boost parameter 2 (default=0.5)"""
    tb_remap_base: float = 4000.0
    """Tablebase score remapping base value (default=7000.0)"""
    tb_remap_scale: float = 4000.0
    """Tablebase score remapping scale value (default=20000.0)"""
    tb_remap_decay: float = 0.85
    """Tablebase score remapping decay parameter (default=0.8)"""


@dataclass(kw_only=True)
class NNUEConfig(FeatureConfig):
    use_fake_act_quantization: bool = True
    """Whether to use fake quantization with STE for activations during training."""
    use_fake_weight_quantization: bool = True
    """Whether to use fake quantization with STE for weights during training."""
    fake_quant_warmup_steps: int = 0
    """Train without fake quantization (activations and weights) for the first N steps."""
    init_seed: int = -1
    """Seed torch right before the model is built, so the initialization is reproducible; -1 leaves it unseeded."""

    model_config: OmitArgPrefixes[ModelConfig] = field(default_factory=ModelConfig)
    loss_params: OmitArgPrefixes[LossParams] = field(default_factory=LossParams)
    optimizer_config: OmitArgPrefixes[OptimizerConfig] = field(
        default_factory=OptimizerConfig
    )
