import csv

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_moe11 import make_batch, make_nnue

from trainer.engine import SimpleTrainer


def ddp_worker(rank, store, checkpoint, balance_jitter, distribution):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=2
    )
    try:

        def create_trainer(router_only=False):
            model = make_nnue(
                moe11_candidates=4,
                moe11_exploration=0.0,
                moe11_bias_decay=0.998,
                moe_eval_only_bias=True,
                moe_rank_interval=2,
                moe_rank_half_life=3,
                moe11_alpha=3.6,
                moe_balance_strength=0.55,
                moe_balance_jitter=balance_jitter,
                moe_balance_jitter_distribution=distribution,
                moe_compare_bias_multiplier=0.5,
                moe_validation_bias_multipliers="0,0.75,0.85",
            )
            optimizer, schedulers = model.configure_optimizers()
            if router_only:
                model.enable_router_only_training()
            if isinstance(optimizer, list):
                (optimizer,) = optimizer
            return SimpleTrainer(
                model=model,
                optimizer=optimizer,
                schedulers=schedulers,
                max_epochs=1,
                check_val_every_n_epoch=1,
                gradient_clip_val=None,
                log_every_n_steps=1,
                callbacks=[],
                logger=None,
                default_root_dir=str(checkpoint.parent / "run"),
                device="cpu",
                rank=rank,
                world_size=2,
                local_rank=rank,
            )

        torch.manual_seed(18)
        trainer = create_trainer()
        router = trainer.model.model.router
        initial = [p.detach().clone() for p in router.parameters()]
        torch.manual_seed(500 + rank)  # exercise rank-local lambda jitter replay

        def run(trainer, seed):
            trainer.model.train()
            batch = make_batch(23, 100 * rank + seed)
            trainer.optimizer.zero_grad(set_to_none=True)
            outputs = trainer._training_step(batch, record_router_gradients=True)
            outputs["loss"].backward()
            if balance_jitter:
                assert 0 <= outputs["routing"]["jitter_assignment_flip_rate"] <= 1
            gradients = outputs["routing_gradients"]
            dist.all_reduce(gradients)
            gradients /= 2
            actual = torch.cat(
                [p.grad.flatten() for p in trainer.model.model.router.parameters()]
            )
            torch.testing.assert_close(gradients.sum(0), actual, atol=1e-8, rtol=2e-5)
            trainer.optimizer.step()
            trainer.global_step += 1
            return outputs["loss"].detach()

        run(trainer, 1)
        run(trainer, 2)
        assert any(not torch.equal(p, q) for p, q in zip(router.parameters(), initial))
        assert router.probe_step == 2
        assert router.primary_counts.sum() == 2 * 2 * 23
        assert router.probe_counts.sum() == 3 * router.primary_counts.sum()
        for buffer in [
            router.bias,
            router.last_dispatch_bias,
            router.raw_traffic_ema,
            router.rank_target,
            router.primary_counts,
            router.probe_counts,
        ]:
            remote = buffer.clone()
            dist.broadcast(remote, src=0)
            torch.testing.assert_close(remote, buffer, rtol=0, atol=0)
        for p in router.parameters():
            remote = p.detach().clone()
            dist.broadcast(remote, src=0)
            torch.testing.assert_close(remote, p, rtol=0, atol=0)

        audit_batch = make_batch(23, 300 + rank)
        trainer.validate([audit_batch])
        trainer.save_checkpoint(str(checkpoint))
        dist.barrier()
        loss = run(trainer, 3)
        new = create_trainer()
        new.load_checkpoint(str(checkpoint))
        for restored, original in zip(new.model._routing_sample, audit_batch):
            torch.testing.assert_close(restored, original)
        torch.testing.assert_close(new.model._routing_sample_contexts, audit_batch[-1])
        torch.testing.assert_close(
            new.model._previous_frozen_ids, trainer.model._previous_frozen_ids
        )
        replay = run(new, 3)
        torch.testing.assert_close(replay, loss, rtol=0, atol=0)
        for a, b in zip(new.model.model.parameters(), trainer.model.model.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        resumed_router = new.model.model.router
        for name in (
            "bias",
            "primary_counts",
            "probe_counts",
            "traffic_ema",
            "raw_traffic_ema",
            "rank_target",
        ):
            torch.testing.assert_close(
                getattr(resumed_router, name), getattr(router, name)
            )
        assert resumed_router.probe_step == 3

        val = make_batch(23, 500 + rank)
        primary = resumed_router.inference_ids(val[-1])
        tree = (val[4].flatten() > 1).long()
        expected = (primary + 64 * tree).bincount(minlength=128).view(2, 64)
        dist.all_reduce(expected)
        exposure = resumed_router.primary_counts.clone()
        new.validate([val])
        _, scope, observed, regret = new.routing_diagnostics.latest
        assert scope == "scheduled"
        torch.testing.assert_close(observed[:2], expected)
        assert observed[2].sum() == 3 * expected.sum()
        assert len(observed) == 7
        assert (observed[3:].sum(1) == expected.sum()).all()
        assert expected.sum() == 46
        assert (regret[1] > 0).sum() == (expected.sum(dim=0) > 0).sum()
        torch.testing.assert_close(exposure, resumed_router.primary_counts)
        if rank == 0:
            with (checkpoint.parent / "run" / "routing-history.csv").open() as f:
                row = list(csv.DictReader(f))[-1]
            assert row["positions"] == "46"
            assert int(row["search_tree_positions"]) == expected[1].sum()
            assert float(row["val_best_of_four_gain"]) >= 0.0
            assert float(row["val_sample_rank_4_gap_p95"]) >= 0.0
            assert 0 <= int(row["val_min_expert"]) < 64
            for route in ("raw", "batch_solve", "export_bias"):
                assert 1 <= float(row[f"val_heldout_{route}_rank"]) <= 64
                assert float(row[f"val_heldout_{route}_regret"]) >= 0

        frozen = create_trainer(router_only=True)
        frozen.load_checkpoint(str(checkpoint))
        params = dict(frozen.model.model.named_parameters())
        before = {name: p.detach().clone() for name, p in params.items()}
        assert all(
            p.requires_grad == name.startswith("router.") for name, p in params.items()
        )
        for seed in (3, 4):
            run(frozen, seed)
        changed = [
            name for name, p in params.items() if not torch.equal(p, before[name])
        ]
        assert changed and all(name.startswith("router.") for name in changed)
        for name in changed:
            p = params[name]
            remote = p.detach().clone()
            dist.broadcast(remote, src=0)
            torch.testing.assert_close(remote, p, rtol=0, atol=0)
        frozen.validate([val])
        if rank == 0:
            with (checkpoint.parent / "run" / "routing-history.csv").open() as f:
                row = list(csv.DictReader(f))[-1]
            assert 0 <= float(row["val_temperature_same_context_share"]) <= 1
            assert row["val_temperature_agreement_1.00"]
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "balance_jitter, distribution",
    [(0.0, "uniform"), (0.02, "uniform"), (0.004, "gaussian")],
)
@pytest.mark.skipif(
    not dist.is_gloo_available(), reason="Requires two local Gloo CPU ranks"
)
def test_moe11_ddp_static_graph_and_resume(tmp_path, balance_jitter, distribution):
    mp.spawn(
        ddp_worker,
        args=(tmp_path / "store", tmp_path / "ddp.ckpt", balance_jitter, distribution),
        nprocs=2,
    )
