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

    def weight_segments(
        self,
    ) -> list[tuple[torch.Tensor, torch.Tensor | None, int]] | None:
        """[(weight, virtual_weight, num_buckets)] of the consecutive blocks of rows of a feature with
        virtual weights, else None. The effective weight of a block is
        ``weight + virtual_weight.repeat(num_buckets, 1)``. merged_weight() and the fused merge
        kernel (fused_weight_quant) both build the weight from it."""
        return None

    def list_buckets(self) -> tuple[int, int] | None:
        """(first_row, rows_per_bucket) of the rows whose highest active one names the bucket of a
        perspective, else None. Every perspective needs an active row there."""
        return None

    def virtual_factors(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Optional list of (virtual_table, row_map) additive factorizers.
        row_map is int32 of length NUM_INPUTS; entries < 0 skip adding."""
        return []

    def merged_weight(self) -> torch.Tensor:
        """Return effective weight matrix (with virtual weights merged if applicable)."""
        factors = self.virtual_factors()
        if factors:
            w = self.weight
            for v, rmap in factors:
                valid = rmap >= 0
                if valid.all():
                    w = w + v[rmap]
                else:
                    idx = rmap.clamp(min=0)
                    w = w + v[idx] * valid.unsqueeze(1).to(w.dtype)
            return w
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
