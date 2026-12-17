from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from ..quantize import QuantizationManager

try:
    from .grouped_linear import grouped_l1, grouped_l1_applicable, grouped_l1_preferred
except (ImportError, OSError, RuntimeError):
    grouped_l1 = None

    def grouped_l1_applicable(x, weight, bias, count) -> bool:
        return False

    def grouped_l1_preferred(count) -> bool:
        return False


class PackedStackRows(NamedTuple):
    positions: torch.Tensor
    tile_stacks: torch.Tensor
    tile_size: int

    @staticmethod
    def from_indices(indices: torch.Tensor, count: int) -> "PackedStackRows":
        """Group rows once, padding each expert to a whole number of BMM tiles."""
        indices = indices.reshape(-1).long()
        batch = len(indices)
        tile_size = min(32, batch)
        sorted_ids, order = indices.sort()
        counts = torch.zeros(count, dtype=torch.int32, device=indices.device)
        counts.scatter_add_(0, indices, torch.ones_like(indices, dtype=torch.int32))
        tiles = (counts + tile_size - 1) // tile_size
        ends = tiles.cumsum(0, dtype=torch.int32)
        padding = tiles * tile_size - counts
        before = padding.cumsum(0, dtype=torch.int32) - padding
        packed = torch.arange(batch, device=indices.device) + before[sorted_ids]
        positions = torch.empty_like(order).scatter_(0, order, packed)

        # Static upper bound avoids synchronizing the device to read the tile count.
        capacity = (batch + tile_size - 1) // tile_size + min(count, batch) - 1
        slots = torch.arange(capacity, dtype=torch.int32, device=indices.device)
        tile_stacks = torch.searchsorted(ends, slots, right=True).clamp_max(count - 1)
        return PackedStackRows(positions, tile_stacks, tile_size)

    def pack(self, x: torch.Tensor) -> torch.Tensor:
        capacity = self.tile_stacks.numel() * self.tile_size
        return x.new_zeros((capacity, x.shape[1])).index_copy_(0, self.positions, x)


class StackedLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        count: int,
        quantization: QuantizationManager | None = None,
        layer_key: str | None = None,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.count = count
        self.linear = nn.Linear(in_features, out_features * count)

        self.quantization = quantization
        self.layer_key = layer_key

        self.group_factor_w = nn.ParameterList()
        self.group_factor_b = nn.ParameterList()
        self.group_maps: list[torch.Tensor] = []

        self._init_uniformly()

    def set_group_factors(self, maps: list[torch.Tensor]) -> None:
        """maps[f][stack] = group id of the stack under factor f (zero-initialised tables)."""
        for m in maps:
            g = int(m.max()) + 1
            self.group_factor_w.append(
                nn.Parameter(torch.zeros(g * self.out_features, self.in_features))
            )
            self.group_factor_b.append(nn.Parameter(torch.zeros(g * self.out_features)))
            self.register_buffer(
                f"group_map_{len(self.group_maps)}", m.clone().long(), persistent=False
            )
            self.group_maps.append(m.clone().long())

    @torch.no_grad()
    def keep_first_stacks(self, count: int) -> None:
        """Drop all but the first `count` stacks (before any group factors are set)."""
        rows = count * self.out_features
        self.linear.weight = nn.Parameter(self.linear.weight[:rows].clone())
        self.linear.bias = nn.Parameter(self.linear.bias[:rows].clone())
        self.linear.out_features = rows
        self.count = count

    @torch.no_grad()
    def coalesce_group_factors(self) -> None:
        ge = self.group_expansion()
        if ge is None:
            return
        self.linear.weight.add_(ge[0])
        self.linear.bias.add_(ge[1])
        for fw, fb in zip(self.group_factor_w, self.group_factor_b):
            fw.zero_()
            fb.zero_()

    def group_expansion(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """(count*out, in) weight and (count*out,) bias contributions of the group factors, or None."""
        if len(self.group_maps) == 0:
            return None
        w = 0
        b = 0
        for f, (fw, fb) in enumerate(zip(self.group_factor_w, self.group_factor_b)):
            m = getattr(self, f"group_map_{f}").to(fw.device)
            w = w + fw.view(-1, self.out_features, self.in_features)[m].reshape(
                self.count * self.out_features, self.in_features
            )
            b = b + fb.view(-1, self.out_features)[m].reshape(
                self.count * self.out_features
            )
        return w, b

    @torch.no_grad()
    def _init_uniformly(self) -> None:
        init_weight = self.linear.weight[0 : self.out_features, :]
        init_bias = self.linear.bias[0 : self.out_features]

        self.linear.weight.copy_(init_weight.repeat(self.count, 1))
        self.linear.bias.copy_(init_bias.repeat(self.count))

    def merged_parameters(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.linear.weight, self.linear.bias

    def prepare(self, fake_quantize_weights: bool):
        weight, bias = self.merged_parameters()
        ge = self.group_expansion()
        if ge is not None:
            weight = weight + ge[0]
            bias = bias + ge[1]
        if fake_quantize_weights:
            if self.quantization is None or self.layer_key is None:
                raise RuntimeError(
                    "self.quantization and self.layer_key are required to use fake quantize weights."
                )
            weight = self.quantization.fake_quantize_weights(
                weight, f"{self.layer_key}_weight"
            )
            bias = self.quantization.fake_quantize_weights(
                bias, f"{self.layer_key}_bias"
            )

        return weight, bias

    def forward(
        self,
        x: torch.Tensor,
        ls_indices: torch.Tensor,
        fake_quantize_weights: bool = False,
        prepared: tuple[torch.Tensor, torch.Tensor] | None = None,
        routing: PackedStackRows | None = None,
    ) -> torch.Tensor:
        weight, bias = (
            self.prepare(fake_quantize_weights) if prepared is None else prepared
        )

        if routing is not None:
            weights = weight.reshape(self.count, self.out_features, self.in_features)
            tile_weights = weights.index_select(0, routing.tile_stacks)
            tile_bias = bias.view(self.count, 1, self.out_features).index_select(
                0, routing.tile_stacks
            )
            inputs = x.view(-1, routing.tile_size, self.in_features)
            return torch.baddbmm(
                tile_bias, inputs, tile_weights.transpose(1, 2)
            ).flatten(0, 1)

        if grouped_l1_preferred(self.count) and grouped_l1_applicable(
            x, weight, bias, self.count
        ):
            return grouped_l1(x, weight, bias, ls_indices, self.count)

        stacked_output = F.linear(x, weight, bias)

        return self.select_output(stacked_output, ls_indices)

    def select_output(
        self, stacked_output: torch.Tensor, ls_indices: torch.Tensor
    ) -> torch.Tensor:
        reshaped_output = stacked_output.reshape(-1, self.out_features)

        idx_offset = torch.arange(
            0,
            ls_indices.shape[0] * self.count,
            self.count,
            device=stacked_output.device,
        )
        indices = ls_indices.flatten() + idx_offset

        selected_output = reshaped_output[indices]

        return selected_output

    @torch.no_grad()
    def at_index(self, index: int) -> nn.Linear:
        layer = nn.Linear(self.in_features, self.out_features)

        begin = index * self.out_features
        end = (index + 1) * self.out_features

        layer.weight.copy_(self.linear.weight[begin:end, :])
        layer.bias.copy_(self.linear.bias[begin:end])
        ge = self.group_expansion()
        if ge is not None:
            layer.weight.add_(ge[0][begin:end, :])
            layer.bias.add_(ge[1][begin:end])

        return layer


class FactorizedStackedLinear(StackedLinear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        count: int,
        quantization: QuantizationManager,
        layer_key: str,
        *,
        shared_factorizer: bool = True,
    ):
        super().__init__(in_features, out_features, count, quantization, layer_key)

        # Consume the same initialization RNG so changing the factorizer keeps the
        # later layers and router identical at a fixed seed.
        shared = nn.Linear(in_features, out_features)
        self.factorized_linear = shared if shared_factorizer else None
        self.zero_virtual_weights()

    def merged_parameters(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.factorized_linear is None:
            return super().merged_parameters()
        return (
            self.linear.weight + self.factorized_linear.weight.repeat(self.count, 1),
            self.linear.bias + self.factorized_linear.bias.repeat(self.count),
        )

    @torch.no_grad()
    def zero_virtual_weights(self):
        if self.factorized_linear is not None:
            self.factorized_linear.weight.zero_()
            self.factorized_linear.bias.zero_()

    @torch.no_grad()
    def at_index(self, index: int) -> nn.Linear:
        layer = super().at_index(index)

        if self.factorized_linear is not None:
            layer.weight.add_(self.factorized_linear.weight)
            layer.bias.add_(self.factorized_linear.bias)

        return layer

    @torch.no_grad()
    def coalesce_weights(self) -> None:
        if self.factorized_linear is not None:
            for i in range(self.count):
                begin = i * self.out_features
                end = (i + 1) * self.out_features
                self.linear.weight[begin:end, :].add_(self.factorized_linear.weight)
                self.linear.bias[begin:end].add_(self.factorized_linear.bias)
        self.coalesce_group_factors()
        self.zero_virtual_weights()
