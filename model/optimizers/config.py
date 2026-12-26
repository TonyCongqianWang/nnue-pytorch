import os
from dataclasses import dataclass
from typing import Literal

from .adamw_wrapper import AdamWConfig, AdamWWrapper
from .rangerlite_wrapper import RangerLiteConfig, RangerLiteWrapper
from .schedulefree_wrapper import ScheduleFreeConfig, ScheduleFreeWrapper

OPTIMIZER_WRAPPERS = {
    "schedulefree": ScheduleFreeWrapper,
    "ranger21": lambda cfg: RangerLiteWrapper(cfg, legacy_mode=True),
    "rangerlite": lambda cfg: RangerLiteWrapper(cfg, legacy_mode=False),
    "adamw": AdamWWrapper,
}


@dataclass(kw_only=True)
class OptimizerConfig(RangerLiteConfig, ScheduleFreeConfig, AdamWConfig):
    optimizer_name: Literal["schedulefree", "ranger21", "rangerlite", "adamw"] = "adamw"
    """Which optimizer to use. Note that ranger21 is a specific configuration of rangerlite emulating ranger21 behaviour with legacy_mode=True."""

    ft_weight_decay: float = 0.02
    """Weight decay to apply to the feature transformer parameters."""

    virtual_ft_weight_decay: float = 0.02
    """Weight decay to apply to the virtual feature transformer parameters."""

    dense_weight_decay: float = 0.0
    """Weight decay to apply to the dense layer parameters."""

    factorized_weight_decay: float = 4.0e-5
    """Weight decay to apply to the factorized dense layer parameters."""

    lr: float = 4.0e-4
    """Initial learning rate."""

    ft_bucket_lr_mult: float = 0.25
    """Learning-rate multiplier for the bucketed rows of factorized feature transformer inputs
    (e.g. K14M9's king-bucket rows); their shared virtual rows keep the FT rate."""

    ft_state_lr_share: float = 0.5
    """Share of the learning rate of the virtual rows that goes to the ones by material state (K14M9).
    The ones for all material states get the rest, so the learning rate of their sum is always the FT
    rate. 0 disables the factorizer by material state, 1 the one for all material states."""

    threat_lr_mult: float = 0.5
    """Learning-rate multiplier for the Full_Threats rows."""

    hier_virtual_lr_mult: float = 0.15
    """Learning-rate multiplier for hierarchical virtual factor tables (--ft-hier-factors)."""

    def __post_init__(self):
        if not 0.0 <= self.ft_state_lr_share <= 1.0:
            raise ValueError(
                f"ft_state_lr_share must be in [0, 1], got {self.ft_state_lr_share}."
            )

    def get_optimizer_wrapper(self):
        optimizer_name = self.optimizer_name.lower().strip()
        wrapper_factory = OPTIMIZER_WRAPPERS.get(optimizer_name)
        if wrapper_factory is None:
            valid_names = ", ".join(repr(name) for name in OPTIMIZER_WRAPPERS)
            raise ValueError(
                f"Unknown optimizer_name: '{optimizer_name}'. Expected one of {valid_names}."
            )
        wrapper = wrapper_factory(self)

        info_str = (
            f"[OptimizerConfig] Using {optimizer_name} optimizer with lr: {self.lr}"
        )
        if (
            self.dense_weight_decay > 0.0
            or self.ft_weight_decay > 0.0
            or self.virtual_ft_weight_decay > 0.0
        ):
            info_str += (
                f" and ft_weight_decay: {self.ft_weight_decay}, "
                f"virtual_ft_weight_decay: {self.virtual_ft_weight_decay}, "
                f"dense_weight_decay: {self.dense_weight_decay}"
            )
        if int(os.environ.get("RANK", "0")) == 0:
            print(info_str + ".")
        return wrapper
