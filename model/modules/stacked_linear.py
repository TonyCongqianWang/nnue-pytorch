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
    permutation: torch.Tensor
    sorted_indices: torch.Tensor
    positions: torch.Tensor
    tile_stacks: torch.Tensor
    tile_size: int

    @staticmethod
    def from_indices(indices: torch.Tensor, count: int) -> "PackedStackRows":
        indices = indices.reshape(-1).long()
        permutation = indices.argsort()
        sorted_indices = indices[permutation]
        counts = torch.zeros(count, dtype=torch.int32, device=indices.device)
        counts = counts.scatter_add(
            0, indices, torch.ones_like(indices, dtype=torch.int32)
        )
        batch_size = len(indices)
        tile_size = min(128, batch_size)
        tile_counts = (counts + tile_size - 1) // tile_size
        tile_offsets = tile_counts.cumsum(0, dtype=torch.int32)
        padding = tile_counts * tile_size - counts
        padding_before = padding.cumsum(0, dtype=torch.int32) - padding
        positions = (
            torch.arange(batch_size, device=indices.device)
            + padding_before[sorted_indices]
        )

        # Each occupied stack can introduce at most one partially filled tile.
        # This shape bound avoids reading router results back to the host.
        num_tiles = (
            (batch_size + tile_size - 1) // tile_size + min(count, batch_size) - 1
        )
        tiles = torch.arange(num_tiles, dtype=torch.int32, device=indices.device)
        tile_stacks = torch.searchsorted(tile_offsets, tiles, right=True).clamp_max(
            count - 1
        )
        return PackedStackRows(
            permutation, sorted_indices, positions, tile_stacks, tile_size
        )

    def pack_sorted(self, values: torch.Tensor) -> torch.Tensor:
        capacity = self.tile_stacks.numel() * self.tile_size
        return values.new_zeros((capacity, values.shape[1])).index_copy(
            0, self.positions, values
        )

    def restore(self, values: torch.Tensor) -> torch.Tensor:
        selected = values.index_select(0, self.positions)
        return torch.empty_like(selected).index_copy(0, self.permutation, selected)


class StackedLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        count: int,
        quantization: QuantizationManager | None = None,
        layer_key: str | None = None,
        *,
        bias: bool = True,
        dual_bias: bool = False,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.count = count
        self.linear = nn.Linear(
            in_features, out_features * count, bias=bias and not dual_bias
        )
        self.bias_width = 2 * out_features if dual_bias else out_features if bias else 0
        if dual_bias:
            bound = in_features**-0.5
            self.activation_bias = nn.Parameter(
                torch.empty(count * self.bias_width).uniform_(-bound, bound)
            )
        else:
            self.register_parameter("activation_bias", None)
        if self.linear.bias is None:
            self.register_buffer(
                "_zero_bias", torch.zeros(count * out_features), persistent=False
            )

        self.quantization = quantization
        self.layer_key = layer_key

        self.group_factor_w = nn.ParameterList()
        self.group_factor_b = nn.ParameterList()
        self.group_maps: list[torch.Tensor] = []

        self._init_uniformly()

    def __setstate__(self, state):
        super().__setstate__(state)
        if not hasattr(self, "bias_width"):
            # Whole-model .pt files created by the two-layer trainer.
            self.bias_width = self.out_features
            self.register_parameter("activation_bias", None)

    def stack_bias(self) -> torch.Tensor | None:
        return (
            self.activation_bias
            if self.activation_bias is not None
            else self.linear.bias
        )

    def set_group_factors(self, maps: list[torch.Tensor]) -> None:
        """maps[f][stack] = group id of the stack under factor f (zero-initialised tables)."""
        for m in maps:
            g = int(m.max()) + 1
            self.group_factor_w.append(
                nn.Parameter(torch.zeros(g * self.out_features, self.in_features))
            )
            if self.bias_width:
                self.group_factor_b.append(
                    nn.Parameter(torch.zeros(g * self.bias_width))
                )
            self.register_buffer(
                f"group_map_{len(self.group_maps)}", m.clone().long(), persistent=False
            )
            self.group_maps.append(m.clone().long())

    @torch.no_grad()
    def keep_first_stacks(self, count: int) -> None:
        """Drop all but the first `count` stacks (before any group factors are set)."""
        rows = count * self.out_features
        self.linear.weight = nn.Parameter(self.linear.weight[:rows].clone())
        if self.linear.bias is not None:
            self.linear.bias = nn.Parameter(self.linear.bias[:rows].clone())
        else:
            self._zero_bias = self._zero_bias[:rows].clone()
        if self.activation_bias is not None:
            self.activation_bias = nn.Parameter(
                self.activation_bias[: count * self.bias_width].clone()
            )
        self.linear.out_features = rows
        self.count = count

    @torch.no_grad()
    def coalesce_group_factors(self) -> None:
        ge = self.group_expansion()
        if ge is None:
            return
        self.linear.weight.add_(ge[0])
        if self.bias_width:
            self.stack_bias().add_(ge[1])
        for factor in (*self.group_factor_w, *self.group_factor_b):
            factor.zero_()

    def group_expansion(self) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        """(count*out, in) weight and (count*out,) bias contributions of the group factors, or None."""
        if len(self.group_maps) == 0:
            return None
        w = 0
        b = 0 if self.bias_width else None
        for f, fw in enumerate(self.group_factor_w):
            m = getattr(self, f"group_map_{f}").to(fw.device)
            w = w + fw.view(-1, self.out_features, self.in_features)[m].reshape(
                self.count * self.out_features, self.in_features
            )
            if self.bias_width:
                fb = self.group_factor_b[f]
                b = b + fb.view(-1, self.bias_width)[m].reshape(
                    self.count * self.bias_width
                )
        return w, b

    @torch.no_grad()
    def _init_uniformly(self) -> None:
        init_weight = self.linear.weight[0 : self.out_features, :]
        self.linear.weight.copy_(init_weight.repeat(self.count, 1))
        if self.bias_width:
            bias = self.stack_bias()
            bias.copy_(bias[: self.bias_width].repeat(self.count))

    def forward(
        self,
        x: torch.Tensor,
        ls_indices: torch.Tensor,
        fake_quantize_weights: bool = False,
        routing: PackedStackRows | None = None,
    ):
        weight, bias = self.effective_parameters()
        if fake_quantize_weights:
            if self.quantization is None or self.layer_key is None:
                raise RuntimeError(
                    "self.quantization and self.layer_key are required to use fake quantize weights."
                )
            weight = self.quantization.fake_quantize_weights(
                weight, f"{self.layer_key}_weight"
            )
            if bias is not None:
                key = (
                    "ls_l1_bias"
                    if self.activation_bias is not None
                    else f"{self.layer_key}_bias"
                )
                bias = self.quantization.fake_quantize_weights(bias, key)

        linear_bias = bias if self.linear.bias is not None else None
        if routing is not None:
            weights = weight.reshape(self.count, self.out_features, self.in_features)
            tile_weights = weights.index_select(0, routing.tile_stacks)
            tile_inputs = x.reshape(-1, routing.tile_size, self.in_features)
            y = torch.bmm(tile_inputs, tile_weights.transpose(1, 2)).reshape(
                -1, self.out_features
            )
        else:
            kernel_bias = self._zero_bias if linear_bias is None else linear_bias
            if grouped_l1_preferred(self.count) and grouped_l1_applicable(
                x, weight, kernel_bias, ls_indices, self.count
            ):
                y = grouped_l1(x, weight, kernel_bias, ls_indices, self.count)
            else:
                y = self.select_output(F.linear(x, weight, linear_bias), ls_indices)

        if self.activation_bias is not None:
            bias = bias.view(self.count, self.bias_width)[ls_indices.flatten()]
            return y, routing.pack_sorted(bias) if routing is not None else bias
        return y

    def effective_parameters(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        weight = self.linear.weight
        bias = self.stack_bias()
        ge = self.group_expansion()
        if ge is not None:
            weight = weight + ge[0]
            if bias is not None:
                bias = bias + ge[1]
        return weight, bias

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
        layer = nn.Linear(
            self.in_features, self.out_features, bias=self.linear.bias is not None
        )

        begin = index * self.out_features
        end = (index + 1) * self.out_features

        layer.weight.copy_(self.linear.weight[begin:end, :])
        if layer.bias is not None:
            layer.bias.copy_(self.linear.bias[begin:end])
        ge = self.group_expansion()
        if ge is not None:
            layer.weight.add_(ge[0][begin:end, :])
            if layer.bias is not None:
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
        dual_bias: bool = False,
    ):
        super().__init__(
            in_features,
            out_features,
            count,
            quantization,
            layer_key,
            dual_bias=dual_bias,
        )

        self.factorized_linear = nn.Linear(
            in_features, out_features, bias=not dual_bias
        )
        self.zero_virtual_weights()

    def effective_parameters(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        weight = self.linear.weight + self.factorized_linear.weight.repeat(
            self.count, 1
        )
        bias = self.stack_bias()
        if self.factorized_linear.bias is not None:
            bias = bias + self.factorized_linear.bias.repeat(self.count)
        ge = self.group_expansion()
        if ge is not None:
            weight = weight + ge[0]
            bias = bias + ge[1]
        return weight, bias

    @torch.no_grad()
    def zero_virtual_weights(self):
        self.factorized_linear.weight.zero_()
        if self.factorized_linear.bias is not None:
            self.factorized_linear.bias.zero_()

    @torch.no_grad()
    def at_index(self, index: int) -> nn.Linear:
        layer = super().at_index(index)

        layer.weight.add_(self.factorized_linear.weight)
        if layer.bias is not None:
            layer.bias.add_(self.factorized_linear.bias)

        return layer

    @torch.no_grad()
    def coalesce_weights(self) -> None:
        weight, bias = self.effective_parameters()
        self.linear.weight.copy_(weight)
        self.stack_bias().copy_(bias)
        for factor in (*self.group_factor_w, *self.group_factor_b):
            factor.zero_()
        self.zero_virtual_weights()
