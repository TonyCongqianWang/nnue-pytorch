import argparse
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated

import tyro

from .full_threats import FullThreats
from .input_feature import InputFeature
from .k14h9 import K14H9
from .pp_3wide import PP3Wide

_FEATURE_COMPONENTS: dict[str, type[InputFeature]] = {
    "K14H9^": K14H9,
    "Full_Threats": FullThreats,
    "PP_3Wide": PP3Wide,
}

DEFAULT_FEATURES = "Full_Threats+PP_3Wide+K14H9^"


def get_feature_cls(name: str) -> list[Callable[[int], InputFeature]]:
    parts = name.split("+")
    return [_FEATURE_COMPONENTS[p] for p in parts]


def get_available_features() -> list[str]:
    return list(_FEATURE_COMPONENTS.keys())


@dataclass(kw_only=True)
class FeatureConfig:
    features: Annotated[
        str,
        tyro.conf.arg(
            help="The feature set to use. Available: "
            + ", ".join(get_available_features())
            + ". Combine with +, e.g. Full_Threats+PP_3Wide+K14H9^"
        ),
    ] = DEFAULT_FEATURES


def add_feature_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--features",
        dest="features",
        default=DEFAULT_FEATURES,
        help="The feature set to use. Available: "
        + ", ".join(get_available_features())
        + ". Combine with +, e.g. Full_Threats+PP_3Wide+K14H9^",
    )


__all__ = [
    "K14H9",
    "FeatureConfig",
    "FullThreats",
    "InputFeature",
    "PP3Wide",
    "add_feature_args",
    "get_available_features",
    "get_feature_cls",
]
