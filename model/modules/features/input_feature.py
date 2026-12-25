import math
from abc import ABC, abstractmethod

import torch
from torch import nn


class InputFeature(nn.Module, ABC):
    NAME: str
    HASH: int
    NUM_INPUTS: int
    MAX_ACTIVE_FEATURES: int
    NUM_REAL_FEATURES: int
    EXPORT_WEIGHT_DTYPE: torch.dtype = torch.int16
    # The rows form NUM_BUCKETS consecutive blocks of NUM_INPUTS // NUM_BUCKETS rows (K32H3: one per
    # king bucket and state), and the active rows of one perspective all fall in a single block.
    NUM_BUCKETS: int = 1

    def virtual_layout(self) -> tuple[torch.Tensor, int] | None:
        """(virtual_weight, num_buckets) for a feature whose effective weight is
        ``weight + virtual_weight.repeat(num_buckets, 1)``, else None. merged_weight() and the
        fused merge kernel (fused_weight_quant) both build the weight from it. Features with several
        such blocks of rows override weight_segments() instead."""
        return None

    def weight_segments(
        self,
    ) -> list[tuple[torch.Tensor, torch.Tensor | None, int]] | None:
        """[(weight, virtual_weight, num_buckets)] of consecutive row blocks which are each merged as
        in virtual_layout(), or None for a feature without virtual weights."""
        layout = self.virtual_layout()
        return None if layout is None else [(self.weight, *layout)]

    def list_buckets(self) -> tuple[int, int] | None:
        """(first_row, rows_per_bucket) of the rows whose highest active one names the bucket of a
        perspective, else None. Every perspective needs an active row there."""
        if self.NUM_BUCKETS <= 1:
            return None
        return 0, self.NUM_INPUTS // self.NUM_BUCKETS

    def merged_weight(self) -> torch.Tensor:
        """Return effective weight matrix (with virtual weights merged if applicable)."""
        segments = self.weight_segments()
        if segments is None:
            return self.weight
        merged = [
            weight if virtual is None else weight + virtual.repeat(num_buckets, 1)
            for weight, virtual, num_buckets in segments
        ]
        return merged[0] if len(merged) == 1 else torch.cat(merged)

    @abstractmethod
    def coalesce(self) -> None: ...

    @abstractmethod
    def zero_virtual_weights(self) -> None: ...

    @abstractmethod
    def init_weights(self) -> None: ...

    @abstractmethod
    def get_export_weights(self) -> torch.Tensor: ...

    @abstractmethod
    def load_export_weights(self, export_weight: torch.Tensor) -> None: ...

    def clip_weights(self, quantization) -> None:
        min_w, max_w = quantization.get_ft_weight_bounds(self.EXPORT_WEIGHT_DTYPE)
        self.weight.data.clamp_(min_w, max_w)

    def reset_parameters(self):
        sigma = math.sqrt(1 / self.NUM_INPUTS)
        with torch.no_grad():
            self.weight.uniform_(-sigma, sigma)
