import csv
import json

import torch
from test_moe11 import make_batch, make_nnue

from trainer.moe11_diagnostics import RoutingDiagnostics


def test_validation_regret_and_final_summary(tmp_path, monkeypatch, capsys):
    nnue = make_nnue(moe11_balance=False).eval()
    router = nnue.model.router
    batch = make_batch(19)
    # Instrument the paths with distinct primary and challenger costs.
    with torch.no_grad():
        nnue.model.layer_stacks.output.linear.bias.copy_(torch.linspace(-0.3, 0.3, 64))
    diagnostics = RoutingDiagnostics(router, tmp_path, rank=0, world_size=1)
    diagnostics.train_metrics["router_grad_norm"] = 0.003
    diagnostics.write_settings({"dispatch": "batch"})
    assert json.loads((tmp_path / "routing-settings.json").read_text()) == {
        "dispatch": "batch"
    }

    diagnostic_lut = torch.tensor([0, 0, 1, 2, 2, 2], dtype=torch.uint8)
    monkeypatch.setattr(router, "lookup_table", lambda: diagnostic_lut)
    primary = router.inference_ids(batch[-1])
    expected = torch.stack(
        [
            primary[batch[4].flatten() <= 1].bincount(minlength=64),
            primary[batch[4].flatten() > 1].bincount(minlength=64),
        ]
    )
    outputs = nnue.val_step(batch, 1, 10)
    for step, increment in ((10, 2), (20, 7), (20, 0)):
        # A replacement validation of the same step retains the interval counts.
        if increment:
            router.primary_counts[3] += increment
        diagnostics.start_validation()
        diagnostics.observe_validation(outputs["routing_traffic"])
        diagnostics.end_validation(2, step, "scheduled", outputs["routing"])
    summary = capsys.readouterr().out
    assert "[MOE11 validation traffic] step=20 scope=scheduled n=19" in summary
    assert "[MOE11 validation signal]" in summary
    with (tmp_path / "routing-history.csv").open() as f:
        history = list(csv.DictReader(f))
    assert [row["step"] for row in history] == ["10", "20"]
    assert all(row["train_last_router_grad_norm"] == "0.003" for row in history)
    assert [int(row["train_window_positions"]) for row in history] == [2, 7]
    diagnostics.finish(2, 20)
    summary = capsys.readouterr().out
    assert "[MOE11 final routing] epoch=2 step=20 scope=scheduled n=19" in summary
    profile = (tmp_path / "routing-profile.txt").read_text()
    assert "Heavy % STM : OPP" in profile and "Wing % (0/1/2/3/4)" in profile
    assert len([line for line in profile.splitlines() if line.startswith("|")]) == 65
    assert profile in summary
    with (tmp_path / "final-routing.csv").open() as f:
        table = list(csv.DictReader(f))
    assert len(table) == 64
    assert table[3]["recent_train_primary_count"] == "7"
    assert table[3]["recent_train_primary_share"] == "1.0"
    assert [int(row["val_game_count"]) for row in table] == expected[0].tolist()
    assert [int(row["val_search_tree_count"]) for row in table] == expected[1].tolist()
    assert sum(int(row["val_challenger_count"]) for row in table) == 19
    assert [int(row["lut_context_count"]) for row in table[:3]] == [2, 1, 3]
    assert sum(float(row["lut_context_share"]) for row in table) == 1
    assert any(
        float(row["val_positive_regret"]) > 0
        for row in table
        if row["val_positive_regret"]
    )
    diagnostics.finish(3, 30)
    with (tmp_path / "final-routing.csv").open() as f:
        table = list(csv.DictReader(f))
    assert all(row["validation_scope"] == "unavailable" for row in table)
    assert all(row["val_primary_count"] == "" for row in table)
