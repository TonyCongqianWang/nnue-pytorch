from dataclasses import dataclass, field
from typing import Annotated, Literal

import tyro
from tyro.conf import OmitArgPrefixes

from .modules import FeatureConfig, LayerStacksConfig
from .optimizers import OptimizerConfig
from .quantize import QuantizationConfig


# 3 layer fully connected network
@dataclass(kw_only=True)
class ModelConfig(LayerStacksConfig):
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
    leela96_loss_weight: float = 1.0
    """Loss weight of the rows from leela96 files."""
    bt6_game_loss_weight: float = 1.0
    """Loss weight of the BT6-labelled game rows (search-tree samples excluded)."""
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
    target_mode: Literal["official", "dual_pf"] = "official"
    """How scores become expected results: 'official' uses out_offset / out_scaling for all rows, 'dual_pf' only for
    BT6 and tablebase rows, bt4_out_* for BT4 rows and ltc_out_* for fishtest LTC rows. The names of the binpacks
    tell the sources apart (SourceKind in the data loader)."""
    bt4_out_offset: float = 289.1258344152218
    """Offset for BT4 rows in dual_pf mode."""
    bt4_out_scaling: float = 379.98724077106635
    """Scaling for BT4 rows in dual_pf mode."""
    ltc_out_offset: float = 0.0
    """Offset for LTC rows, whose scores are UCI centipawns, in dual_pf mode."""
    ltc_out_scaling: float = 170.0
    """Scaling for LTC rows in dual_pf mode."""
    ls_bagging_fraction: float = 1.0
    """Share of the training positions that each member of the layer-stack ensemble (--ls-ensemble) learns from. A
    hash of the position chooses them, so a member never sees the others, whatever the epoch, file or process."""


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
    anchor_wd: float = 0.0
    """Weight decay towards the weights that the run started from instead of zero (L2-SP): every step moves the weights by lr * anchor_wd of the distance. 0 = off."""
    anchor_scope: Literal["full", "partial"] = "full"
    """What the anchor holds: 'full' = all weights, 'partial' = the layer stacks and the virtual feature weights. Never biases."""

    model_config: OmitArgPrefixes[ModelConfig] = field(default_factory=ModelConfig)
    loss_params: OmitArgPrefixes[LossParams] = field(default_factory=LossParams)
    optimizer_config: OmitArgPrefixes[OptimizerConfig] = field(
        default_factory=OptimizerConfig
    )
