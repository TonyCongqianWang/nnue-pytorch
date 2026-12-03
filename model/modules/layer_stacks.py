from collections.abc import Generator

import torch
from torch import nn

from ..quantize import QuantizationManager
from .config import LayerStacksConfig
from .stack_table import table_from_str
from .stacked_linear import FactorizedStackedLinear, PackedStackRows, StackedLinear

# Number of states of each layer-stack key (see LayerStacksConfig.ls_keys)
STACK_KEY_STATES = {"piececount": 8, "queen": 4, "pawnhalf": 3, "manyoffi": 2}


def stack_keys(ls_keys: str) -> list[str]:
    """The layer-stack keys (--ls-keys) in index order."""
    keys = [k for k in ls_keys.split(":") if k]
    for k in keys:
        assert k in STACK_KEY_STATES, (
            f"unknown layer-stack key {k!r} (known: {sorted(STACK_KEY_STATES)})"
        )
    assert len(set(keys)) == len(keys), f"repeated layer-stack key in {keys}"
    return keys


def stack_count(keys: list[str]) -> int:
    count = 1
    for k in keys:
        count *= STACK_KEY_STATES[k]
    return count


class LayerStacks(nn.Module):
    def __init__(
        self, count: int, config: LayerStacksConfig, quantization: QuantizationManager
    ):
        super().__init__()

        raw_count = count
        if config.ls_remap_table:
            remap = torch.tensor(table_from_str(config.ls_remap_table, raw_count))
            assert bool((remap[remap] == remap).all()), (
                "a fallback stack must not be remapped itself"
            )
        else:
            remap = torch.arange(raw_count)
        live = torch.nonzero(remap == torch.arange(raw_count)).flatten()
        stored = torch.full((raw_count,), -1, dtype=torch.long)
        stored[live] = torch.arange(len(live))
        count = len(live)

        self.raw_count = raw_count
        self.count = count
        self.L1 = config.L1
        self.residual_width = config.residual_width
        if self.residual_width not in (0, 16, 32):
            raise ValueError("residual_width must be 0, 16, or 32")
        if self.residual_width and config.residual_depth < 2:
            raise ValueError("residual_depth must be at least 2")
        if config.residual_grouped_mm and not self.residual_width:
            raise ValueError("residual_grouped_mm requires residual_width")
        self.residual_grouped_mm = config.residual_grouped_mm
        self.L2 = self.residual_width or config.L2
        self.L3 = self.residual_width or config.L3
        self.quantization = quantization

        # Factorizer only for the first layer because later
        # there's a non-linearity and factorization breaks.
        # This is by design. The weights in the further layers should be
        # able to diverge a lot.
        self.l1 = FactorizedStackedLinear(
            self.L1,
            self.L2,
            raw_count,
            quantization,
            "ls_l1",
            dual_bias=bool(self.residual_width),
        )
        self.l2 = StackedLinear(
            self.L2 * 2,
            self.L3,
            raw_count,
            quantization,
            "ls_l2",
            dual_bias=bool(self.residual_width),
        )
        self.extra_hidden = nn.ModuleList()
        if self.residual_width:
            self.extra_hidden.extend(
                StackedLinear(
                    self.L3 * 2,
                    self.L3,
                    raw_count,
                    quantization,
                    "ls_l2",
                    dual_bias=True,
                )
                for _ in range(config.residual_depth - 2)
            )

        self.output = StackedLinear(
            self.L2 * 2 + self.L3 * 2 * (1 + len(self.extra_hidden)),
            1,
            raw_count,
            quantization,
            "ls_output",
            bias=not self.residual_width,
        )
        if count != raw_count:
            for layer in self.projections():
                layer.keep_first_stacks(count)

        if self.output.linear.bias is not None:
            with torch.no_grad():
                self.output.linear.bias.zero_()

        factors = [f for f in config.ls_factors.split(":") if f]
        if factors:
            maps = self.factor_maps(raw_count, factors, stack_keys(config.ls_keys))
            self.set_group_factors([m[live] for m in maps])

        self.register_buffer("stack_remap", stored[remap], persistent=False)
        self.register_buffer("stack_fallback", remap.clone())

    def __setstate__(self, state):
        super().__setstate__(state)
        if not hasattr(self, "residual_width"):
            self.residual_width = 0
            self.extra_hidden = nn.ModuleList()
        if not hasattr(self, "residual_grouped_mm"):
            self.residual_grouped_mm = False

    def projections(self) -> tuple[StackedLinear, ...]:
        return self.l1, self.l2, *self.extra_hidden, self.output

    def forward(
        self,
        x: torch.Tensor,
        ls_indices: torch.Tensor,
        fake_quantize_acts: bool = True,
        fake_quantize_weights: bool = True,
    ):
        if self.residual_width:
            return self.forward_residual(
                x, ls_indices, fake_quantize_acts, fake_quantize_weights
            )

        l1c_ = self.l1(x, ls_indices, fake_quantize_weights)

        # Extract the short-path skip connection before fake quantization
        l1x_out = l1c_[:, -2].view(-1, 1) - l1c_[:, -1].view(-1, 1)
        l1x_ = l1c_

        l1_sqr = torch.pow(l1x_, 2.0)
        if fake_quantize_acts:
            l1_sqr = self.quantization.fake_quantize_ls_act(l1_sqr)

        l1_sqr = l1_sqr * (self.quantization.sqr_crelu_correction_factor)

        if fake_quantize_acts:
            l1x_ = self.quantization.fake_quantize_ls_act(l1x_)

        l1x_ = torch.cat([l1_sqr, l1x_], dim=1)
        l1x_ = self.quantization.clip_ls_act(l1x_)

        l2c_ = self.l2(l1x_, ls_indices, fake_quantize_weights)
        l2x_ = l2c_

        l2_sqr = torch.pow(l2x_, 2.0)
        if fake_quantize_acts:
            l2_sqr = self.quantization.fake_quantize_ls_act(l2_sqr)

        l2_sqr = l2_sqr * (self.quantization.sqr_crelu_correction_factor)

        if fake_quantize_acts:
            l2x_ = self.quantization.fake_quantize_ls_act(l2x_)

        l2x_ = torch.cat([l2_sqr, l2x_], dim=1)
        l2x_ = self.quantization.clip_ls_act(l2x_)

        l3_input = torch.cat([l1x_, l2x_], dim=1)

        l3c_ = self.output(l3_input, ls_indices, fake_quantize_weights)

        if fake_quantize_acts:
            l1x_out = self.quantization.fake_quantize_skip_act(l1x_out)

        l3x_ = l3c_ + l1x_out
        if fake_quantize_acts:
            l3x_ = self.quantization.fake_quantize_output(l3x_)

        assert l3x_.shape[1] == 1, (
            f"Expected output shape (batch_size, 1), got {l3x_.shape}"
        )
        return l3x_

    def forward_residual(
        self, x, ls_indices, fake_quantize_acts, fake_quantize_weights
    ):
        routing = None
        if self.residual_grouped_mm and x.shape[0]:
            routing = PackedStackRows.from_indices(ls_indices, self.count)
            x = routing.pack_sorted(x.index_select(0, routing.permutation))
            ls_indices = routing.sorted_indices

        acts = []
        state = None
        for layer in self.projections()[:-1]:
            branch, bias = layer(x, ls_indices, fake_quantize_weights, routing)
            if state is None:
                state = branch
            else:
                state = (state + branch) * 0.5
                if fake_quantize_acts:
                    state = self.quantization.fake_quantize_residual(state)

            square_bias, linear_bias = bias.chunk(2, dim=1)
            square = (state + square_bias).square()
            linear = state + linear_bias
            if fake_quantize_acts:
                square = self.quantization.fake_quantize_ls_act(square)
                linear = self.quantization.fake_quantize_ls_act(linear)
            square = square * self.quantization.sqr_crelu_correction_factor
            x = self.quantization.clip_ls_act(torch.cat((square, linear), dim=1))
            acts.append(x)

        score = self.output(
            torch.cat(acts, dim=1), ls_indices, fake_quantize_weights, routing
        )
        score = score + state[:, -2:-1] - state[:, -1:]
        if routing is not None:
            score = routing.restore(score)
        return (
            self.quantization.fake_quantize_output(score)
            if fake_quantize_acts
            else score
        )

    @staticmethod
    def factor_maps(
        count: int, names: list[str], keys: list[str]
    ) -> list[torch.Tensor]:
        """Group id of every stack under each named factor: a key, or keys joined by '+' (e.g.
        "piececount+queen"). The stack index is the mixed-radix index of the keys."""
        assert count == stack_count(keys), (count, keys)
        rest = torch.arange(count)
        values = {}
        for k in reversed(keys):
            values[k] = rest % STACK_KEY_STATES[k]
            rest = rest // STACK_KEY_STATES[k]
        maps = []
        for name in names:
            group = torch.zeros(count, dtype=torch.long)
            for k in name.split("+"):
                assert k in values, (
                    f"layer-stack factor {name!r} uses {k!r}, not in --ls-keys {keys}"
                )
                group = group * STACK_KEY_STATES[k] + values[k]
            maps.append(group)
        return maps

    def set_group_factors(self, maps: list[torch.Tensor]) -> None:
        for layer in self.projections():
            layer.set_group_factors(maps)

    def group_factor_params(self, biases: bool) -> list:
        out = []
        for layer in self.projections():
            out += list(layer.group_factor_b if biases else layer.group_factor_w)
        return out

    @torch.no_grad()
    def zero_virtual_weights(self) -> None:
        self.l1.zero_virtual_weights()

    @torch.no_grad()
    def get_coalesced_layer_stacks(
        self,
    ) -> Generator[tuple[nn.Linear, ...], None, None]:
        # During training the buckets are represented by a single, wider, layer.
        # This representation needs to be transformed into individual layers
        # for the serializer, because the buckets are interpreted as separate layers.
        for j in range(self.count):
            yield tuple(layer.at_index(j) for layer in self.projections())

    @torch.no_grad()
    def coalesce_layer_stacks_inplace(self) -> None:
        self.l1.coalesce_weights()
        for layer in self.projections()[1:]:
            layer.coalesce_group_factors()
