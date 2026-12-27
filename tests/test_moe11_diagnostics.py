import base64
import csv
import json

import torch
from test_moe11 import make_batch, make_nnue

from model.modules.moe11_gap import gap_loss_histogram, temperature_gradient_agreement
from trainer.moe11_diagnostics import RoutingDiagnostics


def test_gap_loss_histogram_buckets_signed_gaps_and_weighted_wins():
    scores = torch.tensor([[0.0, 0.25, 0.0, -0.75], [0.0, -0.25, -0.80, -3.0]])
    gains = torch.tensor([[0.2, 0.0, -0.1], [0.3, 0.6, float("nan")]])
    weights = torch.tensor([[1.0], [2.0]])
    stats = gap_loss_histogram(scores, gains, weights)
    assert stats[0].tolist() == [0, 0, 1, 1, 1, 2, 0, 0]
    assert stats[1].tolist() == [0, 0, 1, 1, 2, 3, 0, 0]
    assert stats[2].tolist() == [0, 0, 1, 0, 2, 2, 0, 0]
    torch.testing.assert_close(stats[3, [2, 4, 5]], torch.tensor([0.2, 0.6, 1.1]))
    torch.testing.assert_close(stats[4, [2, 4, 5]], torch.tensor([0.2, 0.6, 1.2]))


def test_temperature_replay_matches_contexts_across_the_split():
    contexts = torch.tensor([12, 12, 45])
    candidates = torch.arange(4).expand(3, -1)
    scores = torch.tensor([[0.0, -3.0, -5.0, -6.0]]).expand(3, -1)
    loss = torch.tensor(
        [[1.0, 0.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0], [0.0, 100.0, 0.0, 0.0]]
    )
    weight = torch.ones(3, 1)
    stats = temperature_gradient_agreement(contexts, candidates, scores, loss, weight)
    torch.testing.assert_close(
        stats["temperature_same_context_share"], torch.tensor(2 / 3)
    )
    assert stats["temperature_agreement_1.00"] > stats["temperature_agreement_0.75"] > 0
    loss[1] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    assert (
        temperature_gradient_agreement(contexts, candidates, scores, loss, weight)[
            "temperature_agreement_1.00"
        ]
        < 0
    )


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
    monkeypatch.setattr(
        router, "lookup_table", lambda *, unbiased=False: diagnostic_lut + int(unbiased)
    )
    primary = router.inference_ids(batch[-1])
    expected = torch.stack(
        [
            primary[batch[4].flatten() <= 1].bincount(minlength=64),
            primary[batch[4].flatten() > 1].bincount(minlength=64),
        ]
    )
    outputs = nnue.val_step(batch, 1, 10)
    for step, increment, offset in ((10, 2, 1.0), (20, 7, 2.0), (20, 0, 3.0)):
        # A replacement validation of the same step retains the interval counts.
        if increment:
            router.primary_counts[3] += increment
        router.bias.fill_(0.25)
        router.bias[3] += offset
        diagnostics.start_validation()
        diagnostics.observe_validation(
            outputs["routing_traffic"], outputs["routing_gap_loss"]
        )
        diagnostics.end_validation(2, step, "scheduled", outputs["routing"])
    summary = capsys.readouterr().out
    assert "[MOE11 validation traffic] step=20 scope=scheduled n=19" in summary
    assert "[MOE11 validation signal]" in summary
    assert "[MOE11 gap vs loss] validation (raw scores) pairs=19" in summary
    with (tmp_path / "routing-history.csv").open() as f:
        history = list(csv.DictReader(f))
    assert [row["step"] for row in history] == ["10", "20"]
    assert all(row["train_last_router_grad_norm"] == "0.003" for row in history)
    assert [int(row["train_window_positions"]) for row in history] == [2, 7]
    settings_path = tmp_path / "routing-settings.json"
    settings = json.loads(settings_path.read_text())
    bias_history = settings["validation_bias_history"]
    assert [entry["step"] for entry in bias_history] == [10, 20]
    assert all(
        entry["epoch"] == 2 and entry["scope"] == "scheduled" for entry in bias_history
    )
    assert [entry["experts"][3]["persistent_bias"] for entry in bias_history] == [
        1.0 - 1.0 / 64,
        3.0 - 3.0 / 64,
    ]
    experts = bias_history[-1]["experts"]
    assert [row["expert_id"] for row in experts] == list(range(64))
    assert [row["val_primary_count"] for row in experts] == expected.sum(dim=0).tolist()
    assert experts[3]["recent_train_primary_count"] == 7
    diagnostics.write_settings({"dispatch": "batch"})
    assert json.loads(settings_path.read_text()) == settings
    diagnostics.finish(2, 20)
    alternate = json.loads(settings_path.read_text())["unbiased_lut"]
    assert alternate["changed_contexts"] == len(diagnostic_lut)
    assert base64.b64decode(alternate["expert_ids_uint8_base64"]) == bytes(
        (diagnostic_lut + 1).tolist()
    )
    summary = capsys.readouterr().out
    assert "[MOE11 final routing] epoch=2 step=20 scope=scheduled n=19" in summary
    profile = (tmp_path / "routing-profile.txt").read_text()
    assert "Heavy % STM : OPP" in profile and "Wing % (0/1/2/3/4)" in profile
    assert "Wing % (0/1/2/3/4)" in profile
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


@torch.no_grad()
def test_bias_comparison_uses_same_lambda_and_leaves_controller_unchanged(
    tmp_path, monkeypatch
):
    from model.modules import moe11
    from model.nnue import calculate_sf_loss

    torch.manual_seed(33)
    nnue = make_nnue(
        moe_compare_bias_multiplier=0.5,
        moe_rank_interval=1,
        moe_eval_only_bias=True,
        moe_validation_bias_multipliers="0,0.75,0.85",
        moe11_candidates=4,
        moe11_exploration=0.0,
    ).eval()
    router = nnue.model.router
    batch = make_batch()

    def logits(ids):
        x = torch.zeros(len(ids), 64)
        x[:, 0] = 0.75
        return x

    monkeypatch.setattr(router, "raw_logits", logits)
    router.bias[1] = 1
    original = router.bias.clone()
    assert router.candidates(batch[-1], True).comparison_id is None
    router.bias.copy_(original)
    diagnostics = RoutingDiagnostics(router, tmp_path, rank=0, world_size=1)
    diagnostics.start_validation()
    out = nnue.val_step(batch, 1, 10)
    metrics = out["routing"]
    counts = out["routing_traffic"][0]
    assert counts[:2, 1].sum() == counts[3, 0] == len(batch[-1])
    assert metrics["comparison_switch_rate"] == 1
    assert counts.shape == (7, 64)
    assert (counts[4:6, 0] == len(batch[-1])).all()
    assert counts[6, 1] == len(batch[-1])
    for key in ["bias_0.0_loss", "bias_0.75_loss"]:
        torch.testing.assert_close(metrics[key], metrics["comparison_loss"])
    torch.testing.assert_close(metrics["bias_0.85_loss"], metrics["main_loss"])
    flags = nnue.quantization_flags(10)
    ft = nnue.model.forward_ft(*batch[:4], *flags)
    alt = nnue.model.whole_stack(ft, torch.zeros_like(batch[-1]), *flags)
    expected = calculate_sf_loss(
        alt * nnue.model.quantization.nnue2score,
        batch[5],
        batch[4],
        nnue.config.loss_params,
        nnue.current_lambda,
    )
    torch.testing.assert_close(metrics["comparison_loss"], expected)
    diagnostics.observe_validation(out["routing_traffic"], out["routing_gap_loss"])
    diagnostics.end_validation(1, 10, "scheduled", metrics)
    monkeypatch.setattr(moe11, "CONTEXTS", 10)
    diagnostics.finish(1, 10)
    settings = json.loads(diagnostics.settings_path.read_text())
    entry = settings["validation_bias_history"][0]
    assert entry["last_rank_update_step"] == 1
    assert entry["experts"][0]["rank_target"] == router.rank_target[0].item()
    assert entry["experts"][0]["raw_traffic_ema"] == router.raw_traffic_ema[0].item()
    assert settings["validation_bias_history"][0]["experts"][0][
        "comparison_primary_count"
    ] == len(batch[-1])
    assert [
        entry["multiplier"]
        for entry in settings["validation_bias_history"][0]["bias_sweep"]
    ] == [0.5, 0, 0.75, 0.85]
    assert base64.b64decode(
        settings["full_bias_lut"]["expert_ids_uint8_base64"]
    ) == bytes([1] * 10)
    assert settings["bias_0.85_lut"]["changed_contexts"] == 0
    assert settings["bias_0.75_lut"]["changed_contexts"] == 10
    lut = settings["comparison_lut"]
    assert lut["changed_contexts"] == 10
    assert base64.b64decode(lut["expert_ids_uint8_base64"]) == bytes(10)
    torch.testing.assert_close(router.bias, original)
