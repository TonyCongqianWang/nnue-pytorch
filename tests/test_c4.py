"""C4 fine-tuning on the K14M9 model produced by the BT6 step."""

import pytest
import torch

from model.config import LossParams, ModelConfig, NNUEConfig
from model.nnue import NNUE, calculate_sf_loss
from trainer.engine import SimpleTrainer


@pytest.mark.parametrize("source", [0, 1, 2, 3])
def test_dual_pf_uses_source_curve_and_preserves_results(source):
    params = LossParams(target_mode="dual_pf", out_offset=200, out_scaling=300)
    # Force BT4 and BT6 to have distinct curves even though C4 sets them equal.
    offset, scale = {
        0: (params.bt4_out_offset, params.bt4_out_scaling),
        2: (params.ltc_out_offset, params.ltc_out_scaling),
    }.get(source, (params.out_offset, params.out_scaling))
    expected = LossParams(out_offset=offset, out_scaling=scale)
    result = torch.tensor([0.0, 0.5, 1.0, 2.0])
    score = torch.tensor([-80.0, 60.0, 320.0, -160.0])
    pred = torch.zeros_like(score)
    for blend in [0.0, 0.7, 1.0]:
        want = calculate_sf_loss(pred, score, result, expected, blend)
        got = calculate_sf_loss(pred, score, result + 10 * source, params, blend)
        torch.testing.assert_close(got, want)


def test_partial_anchor_uses_current_group_lr():
    config = NNUEConfig(
        features="K14M9^",
        model_config=ModelConfig(L1=64),
        anchor_scope="partial",
        anchor_wd=2.0,
    )
    nnue = NNUE(config)
    ft = nnue.model.input.features[-1]
    dense = nnue.model.layer_stacks.l1.linear
    trainer = SimpleTrainer.__new__(SimpleTrainer)
    trainer.model = nnue
    trainer.optimizer = torch.optim.SGD(nnue.parameters(), lr=0.1)
    trainer._init_anchors()
    trainer.optimizer.param_groups[0]["lr"] = 0.125
    for p, anchored in [
        (ft.weight, False),
        (ft.virtual_weight, True),
        (ft.virtual_state_weight, True),
        (dense.weight, True),
        (dense.bias, False),
    ]:
        initial = p.detach().clone()
        with torch.no_grad():
            p.add_(1)
        trainer._apply_anchors()
        torch.testing.assert_close(p, initial + (0.75 if anchored else 1.0))
