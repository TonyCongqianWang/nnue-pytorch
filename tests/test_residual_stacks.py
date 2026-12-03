import copy

import pytest
import torch

from model.modules.config import LayerStacksConfig
from model.modules.layer_stacks import LayerStacks
from model.quantize import QuantizationConfig, QuantizationManager


@pytest.mark.parametrize(("l1", "depth"), [(1280, 4), (1024, 6)])
def test_packed_residual_outputs_and_gradients(l1, depth):
    torch.manual_seed(42)
    config = LayerStacksConfig(
        L1=l1,
        residual_width=16,
        residual_depth=depth,
        ls_keys="piececount",
        ls_factors="piececount",
    )
    ordinary = LayerStacks(8, config, QuantizationManager(QuantizationConfig()))
    packed = copy.deepcopy(ordinary)
    packed.residual_grouped_mm = True

    # Skip some stacks and give one stack more rows than a single tile.
    indices = torch.tensor([7] * 134 + [5] * 42 + [0] * 3)
    indices = indices[torch.randperm(len(indices))]
    x = (torch.randint(0, 128, (len(indices), l1)).float() / 128).requires_grad_()
    x_packed = x.detach().clone().requires_grad_()
    target = torch.randn(len(indices), 1)

    assert len(packed.projections()) == depth + 1
    assert packed.output.in_features == 2 * 16 * depth
    expected = ordinary(x, indices)
    actual = packed(x_packed, indices)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    (expected * target).mean().backward()
    (actual * target).mean().backward()
    torch.testing.assert_close(x_packed.grad, x.grad, atol=1e-6, rtol=1e-5)
    for (name, ref), (new_name, param) in zip(
        ordinary.named_parameters(), packed.named_parameters(), strict=True
    ):
        assert name == new_name
        torch.testing.assert_close(param.grad, ref.grad, atol=1e-6, rtol=1e-5)
