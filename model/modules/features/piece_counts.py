import torch
from torch import nn

from .input_feature import InputFeature


class PieceCounts(InputFeature):
    """One row for 0, 1 or 2+ pieces per non-king type and relative color."""

    HASH = 0xC032000A
    FEATURE_NAME = "PieceCounts"
    INPUT_FEATURE_NAME = "PieceCounts"
    MAX_ACTIVE_FEATURES = 10

    NUM_INPUTS = 30
    NUM_REAL_FEATURES = 30
    EXPORT_WEIGHT_DTYPE = torch.int8

    def __init__(self, num_outputs: int, hier_factors: bool = False):
        super().__init__()

        self.num_outputs = num_outputs
        self.weight = nn.Parameter(
            torch.zeros(self.NUM_INPUTS, num_outputs, dtype=torch.float32)
        )

    @torch.no_grad()
    def coalesce(self) -> None:
        pass

    @torch.no_grad()
    def zero_virtual_weights(self) -> None:
        pass

    @torch.no_grad()
    def init_weights(self) -> None:
        pass

    @torch.no_grad()
    def get_export_weights(self) -> torch.Tensor:
        return self.weight.data.clone()

    @torch.no_grad()
    def load_export_weights(self, export_weight: torch.Tensor) -> None:
        self.weight.data.copy_(export_weight)
