"""The callbacks that average the weights (--ema-decay) and hold them near the start (--anchor-wd)."""

import types

import pytest
import torch

import model as M
from trainer.callbacks import L2SPAnchor, WeightEMA


class _Trainer:
    """As much of SimpleTrainer as the callbacks use."""

    def __init__(self, rank=0, lr=0.1):
        torch.manual_seed(0)
        self.model = torch.nn.ModuleDict(
            {
                "model": torch.nn.ModuleDict(
                    {
                        "input": torch.nn.Linear(3, 3),
                        "layer_stacks": torch.nn.Linear(3, 3),
                    }
                )
            }
        )
        self.rank = rank
        self.global_step = 0
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=lr)

    def step(self, *callbacks):
        for c in callbacks:
            c.on_train_batch_start(self, None, 0)
        with torch.no_grad():
            for p in self.model.parameters():
                p.add_(torch.randn_like(p))
        self.optimizer.param_groups[0]["lr"] *= 0.5  # a scheduler
        self.global_step += 1
        for c in callbacks:
            c.on_train_batch_end(self)


def test_ema_is_the_average_and_survives_a_resume():
    decay, interval, steps = 0.9, 2, 200
    trainer = _Trainer()
    ema = WeightEMA(decay, interval)
    ema.on_train_start(trainer)
    name = "model.input.weight"
    expected = trainer.model["model"]["input"].weight.detach().clone()
    for step in range(1, steps + 1):
        trainer.step(ema)
        if step % interval == 0:
            d = min(decay, step / (step + 10)) ** interval
            now = trainer.model["model"]["input"].weight.detach()
            expected = d * expected + (1 - d) * now
        if step == steps // 2 + 1:
            checkpoint = {}
            ema.on_save_checkpoint(trainer, checkpoint)
            ema = WeightEMA(decay, interval)
            ema.on_load_checkpoint(trainer, checkpoint)
            ema.on_train_start(trainer)
    assert torch.allclose(ema.weights[name], expected, atol=1e-5)

    checkpoint = {
        "state_dict": {k: v.clone() for k, v in trainer.model.state_dict().items()}
    }
    with pytest.raises(ValueError, match="no averaged weights"):
        M.use_ema_weights(checkpoint)
    ema.on_save_checkpoint(trainer, checkpoint)
    M.use_ema_weights(checkpoint)
    assert torch.equal(checkpoint["state_dict"][name], ema.weights[name])


def test_only_the_first_rank_averages():
    trainer = _Trainer(rank=1)
    ema = WeightEMA(0.9, 1)
    ema.on_train_start(trainer)
    trainer.step(ema)
    checkpoint = {}
    ema.on_save_checkpoint(trainer, checkpoint)
    assert checkpoint == {}


@pytest.mark.parametrize("scope", ["full", "partial"])
def test_anchor_pulls_with_the_lr_of_the_step(scope):
    trainer = _Trainer(lr=0.1)
    anchor = L2SPAnchor(weight_decay=2.0, scope=scope)
    anchor.on_train_start(trainer)
    start = {n: p.detach().clone() for n, p in trainer.model.named_parameters()}

    moved = {}

    def record(self, trainer, *_):
        moved.update(
            {n: p.detach().clone() for n, p in trainer.model.named_parameters()}
        )

    probe = types.SimpleNamespace(on_train_batch_start=lambda *_: None)
    probe.on_train_batch_end = types.MethodType(record, probe)
    trainer.step(probe, anchor)
    for n, p in trainer.model.named_parameters():
        held = "bias" not in n and (scope == "full" or "layer_stacks" in n)
        pull = 0.1 * 2.0 * (start[n] - moved[n]) if held else 0.0
        assert torch.allclose(p, moved[n] + pull, atol=1e-6), n


def test_anchor_survives_a_resume():
    trainer = _Trainer()
    anchor = L2SPAnchor(1.0)
    anchor.on_train_start(trainer)
    start = trainer.model["model"]["input"].weight.detach().clone()
    trainer.step(anchor)
    checkpoint = {}
    anchor.on_save_checkpoint(trainer, checkpoint)

    resumed = L2SPAnchor(1.0)
    resumed.on_load_checkpoint(trainer, checkpoint)
    resumed.on_train_start(trainer)
    assert torch.equal(resumed.anchor["model.input.weight"], start)
