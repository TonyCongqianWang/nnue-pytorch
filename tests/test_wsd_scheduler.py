import math

import torch

from model.optimizers.lr_scheduler import (
    LRSchedulerConfig,
    WSDScheduler,
    setup_lr_scheduler,
)
from trainer.engine import is_one_cycle


def test_wsd_schedule_phases_and_clamping():
    p1 = torch.nn.Parameter(torch.zeros(4))
    p2 = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.AdamW(
        [{"params": [p1], "lr": 4e-4}, {"params": [p2], "lr": 1e-4}]
    )
    cfg = LRSchedulerConfig(
        lr_schedule="wsd",
        wsd_decay_pct=0.45,
        one_cycle_steps=100,
        one_cycle_warmup_pct=0.05,
        one_cycle_start_div=25,
        one_cycle_final_div=1e3,
    )
    res = setup_lr_scheduler(opt, cfg)
    assert isinstance(res, dict) and res["interval"] == "step"
    sched = res["scheduler"]
    assert isinstance(sched, WSDScheduler)
    assert is_one_cycle(sched)

    # Step 0 starts at lr / start_div
    assert math.isclose(opt.param_groups[0]["lr"], 4e-4 / 25, rel_tol=1e-6)
    assert math.isclose(opt.param_groups[1]["lr"], 1e-4 / 25, rel_tol=1e-6)

    lrs = [opt.param_groups[0]["lr"]]
    for _ in range(110):
        opt.step()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])

    # Stable plateau from step 5 through step 54
    for s in range(5, 55):
        assert math.isclose(lrs[s], 4e-4, rel_tol=1e-6), f"step {s}: {lrs[s]}"

    # Monotone cosine decay from step 55 to step 99
    for s in range(55, 100):
        assert lrs[s] <= lrs[s - 1] + 1e-12

    # Clamps cleanly at final lr past total_steps
    expected_min = 4e-4 / (25 * 1e3)
    for s in range(99, 111):
        assert math.isclose(lrs[s], expected_min, rel_tol=1e-6)


def test_wsd_checkpoint_resume_exact():
    def make():
        p = torch.nn.Parameter(torch.zeros(4))
        opt = torch.optim.AdamW([{"params": [p], "lr": 4e-4}])
        sched = WSDScheduler(
            opt,
            total_steps=200,
            warmup_pct=0.05,
            decay_pct=0.45,
            start_div=25,
            final_div=1e3,
        )
        return opt, sched

    opt_a, sched_a = make()
    opt_b, sched_b = make()
    for _ in range(150):
        opt_a.step()
        sched_a.step()
    sched_b.load_state_dict(sched_a.state_dict())

    for _ in range(55):
        opt_a.step()
        sched_a.step()
        opt_b.step()
        sched_b.step()
        assert math.isclose(
            opt_a.param_groups[0]["lr"], opt_b.param_groups[0]["lr"], rel_tol=1e-12
        )


def test_wsd_sqrt_and_linear_shapes_and_resume():
    for shape in ("sqrt", "linear"):
        p_a = torch.nn.Parameter(torch.zeros(4))
        p_b = torch.nn.Parameter(torch.zeros(4))
        opt_a = torch.optim.AdamW([{"params": [p_a], "lr": 4e-4}])
        opt_b = torch.optim.AdamW([{"params": [p_b], "lr": 4e-4}])
        cfg = LRSchedulerConfig(
            lr_schedule="wsd",
            wsd_decay_pct=0.45,
            wsd_shape=shape,
            one_cycle_steps=100,
            one_cycle_warmup_pct=0.05,
            one_cycle_start_div=25,
            one_cycle_final_div=1e3,
        )
        sched_a = setup_lr_scheduler(opt_a, cfg)["scheduler"]
        sched_b = setup_lr_scheduler(opt_b, cfg)["scheduler"]

        lrs = [opt_a.param_groups[0]["lr"]]
        for s in range(1, 105):
            opt_a.step()
            sched_a.step()
            lrs.append(opt_a.param_groups[0]["lr"])
            if s == 70:
                sched_b.load_state_dict(sched_a.state_dict())
            elif s > 70:
                opt_b.step()
                sched_b.step()
                assert math.isclose(
                    opt_a.param_groups[0]["lr"],
                    opt_b.param_groups[0]["lr"],
                    rel_tol=1e-12,
                )

        # Plateau at peak lr
        for s in range(5, 55):
            assert math.isclose(lrs[s], 4e-4, rel_tol=1e-6)
        # Monotone decay
        for s in range(55, 100):
            assert lrs[s] <= lrs[s - 1] + 1e-12
        # sqrt decays faster initially than linear (1 - sqrt(t) < 1 - t for 0 < t < 1)
        expected_min = 4e-4 / (25 * 1e3)
        mid_t = (77 - 55) / (99 - 55)
        expected_mid_s = 1.0 - math.sqrt(mid_t) if shape == "sqrt" else 1.0 - mid_t
        expected_mid = expected_min + (4e-4 - expected_min) * expected_mid_s
        assert math.isclose(lrs[77], expected_mid, rel_tol=1e-6)
        assert math.isclose(lrs[99], expected_min, rel_tol=1e-6)
        assert math.isclose(lrs[104], expected_min, rel_tol=1e-6)
