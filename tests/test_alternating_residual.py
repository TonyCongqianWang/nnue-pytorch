import pytest
import torch

from model.modules.config import LayerStacksConfig
from model.modules.layer_stacks import LayerStacks
from model.quantize import QuantizationConfig, QuantizationManager


@pytest.mark.parametrize(("blocks", "expected"), [(1, 0.34375), (2, 0.2109375)])
def test_residual_average_asymmetric_square_and_final_skip(blocks, expected):
    config = LayerStacksConfig(residual_blocks=blocks, ls_keys="", ls_factors="")
    quantization = QuantizationManager(QuantizationConfig())
    model = LayerStacks(1, config, quantization)
    assert model.L3 == 16
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.l1.linear.bias[[0, -2, -1]] = torch.tensor([0.5, 0.5, 0.25])
        hidden = model.projections()[1:-1]
        for reduce, project in zip(hidden[::2], hidden[1::2]):
            reduce.linear.weight[0, 0] = -1
            reduce.linear.weight[1, 0] = 1
            project.linear.weight[-2, :2] = 1
        model.output.linear.weight[0, -2] = 0.25

    x = torch.zeros(1, 1024)
    indices = torch.zeros(1, dtype=torch.long)
    result = model(x, indices, fake_quantize_acts=False, fake_quantize_weights=False)
    torch.testing.assert_close(result, torch.tensor([[expected]]), rtol=0, atol=0)
    torch.testing.assert_close(
        model(x, indices), quantization.fake_quantize_output(result), rtol=0, atol=0
    )
