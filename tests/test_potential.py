import math

import pytest
import torch

from model import NNUE, ModelConfig, NNUEConfig
from model.nnue import calculate_sf_loss
from model.potential import PotentialStats, conditional_penalty


def test_penalty_only_sees_conditional_means():
    score = torch.tensor([[-999.0], [-512.0], [0.0], [1.0]])
    p = torch.tensor(
        [[2.0, 4.0], [-2.0, -4.0], [1.0, 3.0], [3.0, 1.0]], requires_grad=True
    )
    loss = conditional_penalty(score, p)
    assert loss.item() == 2
    loss.backward()
    assert torch.equal(p.grad[:2], torch.zeros(2, 2))
    assert torch.equal(p.grad[2:], torch.full((2, 2), 0.5))


def test_outward_correlations_and_tail_counts():
    stats = PotentialStats(torch.device("cpu"))
    # Within either bucket the extensions are perfectly opposed, even though
    # their global correlation is positive. Split one bucket across batches.
    score = torch.tensor([[0.0], [0.0], [128.0], [128.0]])
    p = torch.tensor([[100.0, 0.0], [0.0, -100.0], [300.0, -200.0], [200.0, -300.0]])
    h = torch.tensor([[0.0, -100.0], [100.0, 0.0], [0.0, -100.0], [100.0, 0.0]])
    for sl in (slice(0, 1), slice(1, None)):
        stats.update(score[sl], h[sl], p[sl])
    metrics = stats.summarize()
    assert metrics["potential/corr_total"] == pytest.approx(1)
    assert metrics["potential/corr_P"] == pytest.approx(0.6)
    assert metrics["potential/corr_P_within_eval"] == pytest.approx(-1)
    assert metrics["potential/up_only_64"] == metrics["potential/down_only_64"] == 1
    assert metrics["potential/both_64"] == 2
    assert metrics["potential/expected_both_64"] == 2.5
    assert metrics["potential/up_only_128"] == 0
    assert metrics["potential/both_128"] == 2


def test_no_variation_has_undefined_correlation():
    stats = PotentialStats(torch.device("cpu"))
    assert not stats.summarize()
    stats.update(torch.zeros(3, 1), torch.zeros(3, 2), torch.full((3, 2), 0.7))
    assert math.isnan(stats.summarize()["potential/corr_P"])


def test_potential_training_and_checkpoint():
    config = NNUEConfig(
        model_config=ModelConfig(L1=32, ls_factors="", ls_keys="manyoffi")
    )
    config.optimizer_config.optimizer_name = "adamw"
    model = NNUE(config)
    stacks = model.model.layer_stacks
    x = torch.rand(8, 32)
    idx = torch.arange(8) % 2
    original = stacks(x, idx).detach()
    config.potential_heads = True
    model.enable_potential_heads()
    optimizers, _ = model.configure_optimizers()
    optimizer = optimizers[0]
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 12 + 2 * 258
    main, h, p = stacks(x, idx, return_potential=True)
    assert torch.equal(main, original)
    assert not h.any() and not p.any()
    scale = model.model.quantization.nnue2score
    score = torch.linspace(-300, 300, 8).view(-1, 1)
    outcome = torch.zeros_like(score)
    batch = (None, None, None, None, outcome, score, idx)
    loss = model.compute_loss_with_scorenet((main, h, p), batch, 0)
    h_loss = calculate_sf_loss(
        (main + h) * scale,
        score,
        outcome,
        config.loss_params,
        model.current_lambda,
        torch.tensor([0.9, 0.1]),
    )
    expected = torch.autograd.grad(h_loss, h)[0]
    h.retain_grad()
    loss.backward()
    torch.testing.assert_close(h.grad, expected)
    optimizer.step()
    assert stacks.potential_baseline.weight.any()
    assert stacks.potential.linear.bias.any()
    assert torch.equal(original, stacks(x, idx))
    restored = NNUE(config)
    restored.load_state_dict(model.state_dict())
    outputs = restored.model.layer_stacks(x, idx, return_potential=True)
    for actual, ref in zip(outputs, stacks(x, idx, return_potential=True), strict=True):
        torch.testing.assert_close(actual, ref)
    model.eval()
    model.on_validation_epoch_start()
    with torch.no_grad():
        model.compute_loss_with_scorenet(outputs, batch, 1)
    assert model.on_validation_epoch_end()["potential/positions"] == 8
