"""Compact routing diagnostics that can be retrieved without a checkpoint."""

import base64
import csv
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.distributed as dist

from model.modules.moe11 import center
from model.modules.moe11_gap import (
    GAP_BINS,
    GAP_EDGES,
    GAP_STAT_COUNT,
    MARGIN_PROBABILITY_EDGES,
    REPLAY_TEMPERATURES,
)
from model.utils.moe11_profile import routing_profile


def traffic_health(values):
    total = sum(values)
    shares = [value / total for value in values] if total else []
    min_expert = min(range(len(shares)), key=shares.__getitem__) if shares else None
    return {
        "active": sum(value > 0 for value in values),
        "effective_experts": math.exp(-sum(p * math.log(p) for p in shares if p))
        if shares
        else 0.0,
        "max_share": max(shares, default=0.0),
        "min_share": shares[min_expert] if min_expert is not None else 0.0,
        "min_expert": min_expert,
        "below_10pct_uniform": sum(p * len(values) < 0.1 for p in shares),
    }


def write_csv(path, fields, rows):
    pending = path.with_suffix(".tmp")
    with pending.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def router_gradient_metrics(gradients, world_size):
    if world_size > 1:
        dist.all_reduce(gradients)
        gradients /= world_size
    routing, z, *correction = gradients.unbind()
    metrics = {}
    if correction:
        (margin,) = correction
        base_norm = routing.norm()
        margin_norm = margin.norm()
        metrics.update(
            base_routing_grad_norm=base_norm,
            margin_grad_norm=margin_norm,
            margin_to_base_grad_ratio=margin_norm / base_norm.clamp_min(1e-12),
        )
        routing = routing + margin
    routing_norm = routing.norm()
    z_norm = z.norm()
    metrics.update(
        routing_grad_norm=routing_norm,
        z_loss_grad_norm=z_norm,
        routing_to_z_grad_ratio=routing_norm / z_norm,
        routing_z_grad_cosine=torch.dot(routing, z) / (routing_norm * z_norm),
    )
    return metrics


def print_gap_loss_summary(label, stats):
    counts, weights, win_weights, signed_gains, positive_gains = stats.tolist()
    total = sum(counts)
    if not total:
        return
    lines = [
        (
            f"[MOE11 gap vs loss] {label} pairs={int(total):,} "
            "gap=primary_score-challenger_score gain=primary_loss-challenger_loss"
        ),
        (
            f"{'Score gap':>14} {'Pairs':>10} {'Share':>7} {'Win':>7} "
            f"{'Mean gain':>11} {'Mean |gain|':>12} {'Gain on win':>12} {'Win gain %':>10}"
        ),
    ]
    edges = (-math.inf, *GAP_EDGES, math.inf)
    total_positive = sum(positive_gains)
    for i, (n, w, win, signed, positive) in enumerate(
        zip(counts, weights, win_weights, signed_gains, positive_gains)
    ):
        if not w:
            continue
        interval = f"[{edges[i]:g},{edges[i + 1]:g})"
        win_gain = f"{positive / win:.3e}" if win else "-"
        fraction = positive / total_positive if total_positive else 0
        lines.append(
            f"{interval:>14} {int(n):>10,} {n / total:>7.1%} {win / w:>7.1%} "
            f"{signed / w:>+11.3e} {(2 * positive - signed) / w:>12.3e} "
            f"{win_gain:>12} {fraction:>10.1%}"
        )
    print("\n".join(lines), flush=True)


class RoutingDiagnostics:
    def __init__(self, router, directory, rank, world_size):
        self.router = router
        self.directory = Path(directory)
        self.rank = rank
        self.world_size = world_size
        self.latest = None
        self.train_metrics = {}
        self.reset_training_window(step=0)

    def reset_training_window(self, step):
        self.window_start = step
        self.window_primary_start = self.router.primary_counts.clone()
        self.train_gap_loss = self.new_gap_loss()

    def new_gap_loss(self):
        counts = self.router.primary_counts
        dtype = torch.float32 if counts.device.type == "mps" else torch.float64
        return counts.new_zeros((GAP_STAT_COUNT, GAP_BINS), dtype=dtype)

    @property
    def settings_path(self):
        return self.directory / "routing-settings.json"

    def _read_settings(self):
        if not self.settings_path.exists():
            return {}
        with self.settings_path.open() as f:
            return json.load(f)

    def _write_settings(self, settings):
        self.directory.mkdir(parents=True, exist_ok=True)
        pending = self.settings_path.with_suffix(".tmp")
        with pending.open("w") as f:
            json.dump(settings, f, indent=2, sort_keys=True)
        pending.replace(self.settings_path)

    def write_settings(self, settings):
        if self.rank == 0:
            history = self._read_settings().get("validation_bias_history")
            if history is not None:
                settings = {**settings, "validation_bias_history": history}
            self._write_settings(settings)

    def _record_validation_bias(self, epoch, step, scope, primary, recent):
        settings = self._read_settings()
        # As in the CSV history, a retried validation replaces the same step
        # and discards any entries beyond the retry point.
        history = [
            entry
            for entry in settings.get("validation_bias_history", ())
            if entry["step"] < step
        ]
        # Validation dispatch centers the persistent bias and applies it directly.
        biases = center(self.router.bias.detach()).tolist()
        history.append(
            {
                "epoch": epoch,
                "step": step,
                "scope": scope,
                "experts": [
                    {
                        "expert_id": expert,
                        "persistent_bias": bias,
                        "val_primary_count": val_count,
                        "recent_train_primary_count": train_count,
                    }
                    for expert, (bias, val_count, train_count) in enumerate(
                        zip(biases, primary, recent, strict=True)
                    )
                ],
            }
        )
        if self.router.rank_interval:
            history[-1]["last_rank_update_step"] = (
                self.router.probe_step
                // self.router.rank_interval
                * self.router.rank_interval
            )
            for expert, raw, target in zip(
                history[-1]["experts"],
                self.router.raw_traffic_ema.tolist(),
                self.router.rank_target.tolist(),
                strict=True,
            ):
                expert.update(raw_traffic_ema=raw, rank_target=target)
        if self.router.compare_bias_multiplier is not None:
            history[-1]["comparison_bias_multiplier"] = (
                self.router.compare_bias_multiplier
            )
            for expert, count in zip(
                history[-1]["experts"], self.counts[3].tolist(), strict=True
            ):
                expert["comparison_primary_count"] = count
        if self.router.extra_bias_multipliers:
            history[-1]["bias_sweep"] = [
                {"multiplier": v, "primary_counts": self.counts[k].tolist()}
                for k, (_, v) in enumerate(self.router.validation_biases, start=3)
            ]
        settings["validation_bias_history"] = history
        self._write_settings(settings)

    def start_validation(self):
        # Rows store game and search-tree primary counts, then probe counts.
        counts = self.router.primary_counts
        rows = 3 + len(self.router.validation_biases)
        self.counts = counts.new_zeros((rows, counts.numel()))
        dtype = torch.float32 if counts.device.type == "mps" else torch.float64
        self.regret = counts.new_zeros((2, counts.numel()), dtype=dtype)
        self.val_gap_loss = self.new_gap_loss()
        self.val_margin_histogram = None

    def observe_validation(self, traffic, gap_loss, margin_histogram=None):
        counts, regret = traffic
        self.counts += counts
        self.regret += regret
        self.val_gap_loss += gap_loss
        if margin_histogram is not None:
            if self.val_margin_histogram is None:
                self.val_margin_histogram = margin_histogram.to(self.val_gap_loss.dtype)
            else:
                self.val_margin_histogram += margin_histogram

    def end_validation(self, epoch, step, scope, metrics):
        train_gap_loss = self.train_gap_loss
        self.train_gap_loss = self.new_gap_loss()
        if self.world_size > 1:
            dist.all_reduce(self.counts)
            dist.all_reduce(self.regret)
            dist.all_reduce(train_gap_loss)
            dist.all_reduce(self.val_gap_loss)
            if self.val_margin_histogram is not None:
                dist.all_reduce(self.val_margin_histogram)
        repeated_step = self.latest is not None and self.latest[0] == step
        self.latest = (step, scope, self.counts, self.regret)
        if self.rank != 0:
            return

        game, tree, _ = self.counts[:3].cpu().tolist()
        primary = [a + b for a, b in zip(game, tree)]
        if not repeated_step:
            self.latest_train_window = (
                self.window_start,
                (self.router.primary_counts - self.window_primary_start).tolist(),
            )
            self.reset_training_window(step)
        window_start, recent = self.latest_train_window
        val_health = traffic_health(primary)
        recent_health = traffic_health(recent)
        ema_health = traffic_health(self.router.traffic_ema.tolist())
        sample_size = sum(primary)
        lowest = sorted(range(len(primary)), key=primary.__getitem__)[:5]
        low_summary = ", ".join(f"{i}={primary[i]}" for i in lowest)
        print(
            f"[MOE11 validation traffic] step={step} scope={scope} n={sample_size:,} "
            f"game={sum(game):,} search_tree={sum(tree):,} "
            f"active={val_health['active']}/{len(primary)} "
            f"effective={val_health['effective_experts']:.1f} "
            f"busiest={val_health['max_share']:.2%} "
            f"least_busy={val_health['min_share']:.4%}(E{val_health['min_expert']}) "
            f"below_10pct_uniform={val_health['below_10pct_uniform']} "
            f"recent_train_n={sum(recent):,} "
            f"recent_train_effective={recent_health['effective_experts']:.1f} "
            f"recent_train_busiest={recent_health['max_share']:.2%} "
            f"recent_train_least_busy={recent_health['min_share']:.4%}(E{recent_health['min_expert']}) "
            f"ema_least_busy={ema_health['min_share']:.4%}(E{ema_health['min_expert']}) "
            f"least_used=[{low_summary}]",
            flush=True,
        )
        for k, (name, multiplier) in enumerate(self.router.validation_biases, start=3):
            alternate = traffic_health(self.counts[k].tolist())
            print(
                f"[MoE bias comparison] multiplier=1 loss={metrics['main_loss']:.8f} "
                f"multiplier={multiplier:g} loss={metrics[name + '_loss']:.8f} "
                f"switches={metrics[name + '_switch_rate']:.2%} active={alternate['active']} "
                f"effective={alternate['effective_experts']:.1f}",
                flush=True,
            )
        signal = [
            f"{name}={metrics[name]:.5g}"
            for name in (
                "main_loss",
                "pair_saturation",
                "raw_logit_span",
                "router_z_loss",
                "challenger_win_rate",
                "positive_regret",
                "heldout_route_churn",
                "heldout_route_disagreement",
            )
            if name in metrics
        ]
        if "router_grad_norm" in self.train_metrics:
            signal.append(
                f"last_router_grad_norm={self.train_metrics['router_grad_norm']:.5g}"
            )
        if signal:
            print(f"[MOE11 validation signal] {', '.join(signal)}", flush=True)
        if "best_of_four_gain" in metrics:
            print(
                "[MOE11 Soft4] "
                + ", ".join(
                    f"{name}={metrics[name]:.5g}"
                    for name in (
                        "best_challenger_win_rate",
                        "best_of_four_gain",
                        "rank_3_score_gap",
                        "rank_4_score_gap",
                        "sample_rank_3_gap_p95",
                        "sample_rank_4_gap_p95",
                        "extra_probe_mass",
                        "extra_probe_win_rate",
                        "extra_probe_win_mass",
                    )
                    if name in metrics
                ),
                flush=True,
            )
        print_gap_loss_summary(
            "training log batches (raw + jitter)"
            if self.router.balance_jitter
            else "training log batches (raw scores)",
            train_gap_loss.cpu(),
        )
        print_gap_loss_summary("validation (raw scores)", self.val_gap_loss.cpu())
        if "kl_overlooked_win_rate" in metrics:
            print(
                f"[MoE KL] val_overlooked_win_rate={metrics['kl_overlooked_win_rate']:.2%} "
                f"val_gap_ge_1_5={metrics['kl_large_gap_share']:.2%}",
                flush=True,
            )
        if "routing_grad_norm" in self.train_metrics:
            print(
                "[MOE11 router gradients] "
                f"weighted_routing={self.train_metrics['routing_grad_norm']:.5g} "
                f"weighted_z={self.train_metrics['z_loss_grad_norm']:.5g} "
                f"ratio={self.train_metrics['routing_to_z_grad_ratio']:.4f} "
                f"cosine={self.train_metrics['routing_z_grad_cosine']:+.4f}",
                flush=True,
            )
        if "margin_clear_miss_rate" in metrics:
            print(
                f"[MoE margin] val_clear_miss_rate={metrics['margin_clear_miss_rate']:.2%} "
                f"val_clear_win_at_or_below_5pct_mass={metrics['margin_low_probability_win_rate']:.2%}",
                flush=True,
            )
        if self.val_margin_histogram is not None:
            wins, gains, gradients = self.val_margin_histogram.cpu().tolist()
            total_gain = sum(gains)
            total_gradient = sum(gradients)
            edges = (0.0, *MARGIN_PROBABILITY_EDGES, 1.0)
            print("[MoE margin] Validation by best challenger probability", flush=True)
            print(
                f"{'Probability':>14} {'Wins':>12} {'Gain share':>11} {'Score grad share':>18}"
            )
            for low, high, count, gain, gradient in zip(
                edges[:-1], edges[1:], wins, gains, gradients
            ):
                interval = f"{low:.1%}–{high:.1%}"
                gain_share = gain / total_gain if total_gain else 0
                grad_share = gradient / total_gradient if total_gradient else 0
                print(
                    f"{interval:>14} {int(count):>12,} {gain_share:>11.1%} {grad_share:>18.1%}"
                )
        if "margin_grad_norm" in self.train_metrics:
            print(
                f"[MoE margin gradients] weighted_base={self.train_metrics['base_routing_grad_norm']:.5g} "
                f"weighted_correction={self.train_metrics['margin_grad_norm']:.5g} "
                f"correction_to_base={self.train_metrics['margin_to_base_grad_ratio']:.4f}",
                flush=True,
            )
        if "jitter_assignment_flip_rate" in self.train_metrics:
            print(
                "[MoE balance jitter] "
                f"assignment_flips={self.train_metrics['jitter_assignment_flip_rate']:.3%} "
                f"bottom_quarter_gained={self.train_metrics['jitter_bottom_quarter_gained_rate']:.3%} "
                f"bottom_quarter_lost={self.train_metrics['jitter_bottom_quarter_lost_rate']:.3%}",
                flush=True,
            )
        if "uniform_challenger_win_rate" in self.train_metrics:
            print(
                "[MOE11 uniform challenger] "
                f"win={self.train_metrics['uniform_challenger_win_rate']:.2%} "
                f"mean_positive_gain="
                f"{self.train_metrics['uniform_challenger_positive_regret']:.5g} "
                f"score_gap={self.train_metrics['uniform_challenger_score_gap']:.4f}",
                flush=True,
            )
        if "temperature_same_context_share" in metrics:
            agreement = " ".join(
                f"T={temp:g}:{metrics[f'temperature_agreement_{temp:.2f}']:+.3e}"
                for temp in REPLAY_TEMPERATURES
            )
            print(
                "[MOE11 temperature replay] "
                f"same_context_share={metrics['temperature_same_context_share']:.1%} "
                f"heldout_gradient_agreement {agreement}",
                flush=True,
            )
        if "heldout_raw_rank" in metrics:
            routes = (
                ("raw", "raw"),
                ("batch", "batch_solve"),
                ("frozen", "export_bias"),
            )
            route_summary = " | ".join(
                f"{label} rank={metrics[f'heldout_{name}_rank']:.2f} "
                f"rank_fraction={metrics[f'heldout_{name}_rank_fraction']:.1%} "
                f"top16={metrics[f'heldout_{name}_top16']:.1%} "
                f"loss={metrics[f'heldout_{name}_loss']:.6g} "
                f"regret={metrics[f'heldout_{name}_regret']:.6g} "
                f"gain_vs_random={metrics[f'heldout_{name}_gain_vs_random']:.6g}"
                for label, name in routes
            )
            print(f"[MOE11 all-expert sample] {route_summary}", flush=True)
            print(
                f"[MOE11 expert scores] across_expert_std="
                f"{metrics['heldout_expert_score_std']:.2f} "
                f"p10_to_p90={metrics['heldout_expert_score_p10_p90']:.2f} NNUE units",
                flush=True,
            )
            print(
                "[MOE11 raw scores] "
                f"top_gap_p95={metrics['heldout_raw_top_gap_p95']:.4f} "
                f"bottom_gap_p95={metrics['heldout_raw_bottom_gap_p95']:.4f} "
                f"most_frequent_min=E{int(metrics['heldout_raw_min_expert'])} "
                f"share={metrics['heldout_raw_min_expert_share']:.2%}",
                flush=True,
            )
        solver_metrics = {}
        if self.router.balance and self.router.probe_step:
            target = self.router.last_requested_traffic
            before = (self.router.last_baseline_traffic - target).abs().sum()
            actual = (self.router.last_actual_traffic - target).abs().sum()
            span = self.router.bias.max() - self.router.bias.min()
            l1_before, l1_actual, bias_span = torch.stack(
                (before, actual, span)
            ).tolist()
            solver_metrics = {
                "balance_l1_baseline": l1_before,
                "balance_l1_actual": l1_actual,
                "persistent_bias_span": bias_span,
            }
            print(
                f"[MOE11 controller] target L1 baseline={l1_before:.4f} "
                f"actual={l1_actual:.4f} persistent_span={bias_span:.4f}",
                flush=True,
            )
            persistent = self.router.bias
            solved = self.router.last_solved_bias
            correction = solved - self.router.last_starting_bias
            names = (
                "persistent_bias_rms",
                "solved_bias_span",
                "solved_bias_rms",
                "bias_correction_rms",
            )
            values = torch.stack(
                (
                    persistent.square().mean().sqrt(),
                    solved.max() - solved.min(),
                    solved.square().mean().sqrt(),
                    correction.square().mean().sqrt(),
                )
            ).tolist()
            bias_metrics = dict(zip(names, values))
            if "promoted_primary_soft_mass" in self.train_metrics:
                promoted = self.train_metrics["controller_forced"]
                bias_metrics["train_last_promoted_primary_fraction"] = promoted
                if promoted:
                    bias_metrics["train_last_promoted_primary_soft_probability"] = (
                        self.train_metrics["promoted_primary_soft_mass"] / promoted
                    )
            solver_metrics.update(bias_metrics)
            print(
                "[MOE11 bias correction] "
                + " ".join(
                    f"{name}={value:.5g}" for name, value in bias_metrics.items()
                ),
                flush=True,
            )
        row = {
            "epoch": epoch,
            "step": step,
            "scope": scope,
            "positions": sample_size,
            "game_positions": sum(game),
            "search_tree_positions": sum(tree),
            "train_window_start_step": window_start,
            "train_window_positions": sum(recent),
            **solver_metrics,
            **{f"val_{k}": v for k, v in val_health.items()},
            **{f"recent_train_{k}": v for k, v in recent_health.items()},
            "train_ema_min_share": ema_health["min_share"],
            "train_ema_min_expert": ema_health["min_expert"],
            **{f"val_{k}": v for k, v in metrics.items()},
            **{f"train_last_{k}": v for k, v in self.train_metrics.items()},
        }
        self._record_history(row)
        self._record_validation_bias(epoch, step, scope, primary, recent)

    def _record_history(self, row):
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / "routing-history.csv"
        rows = []
        headers = ["epoch", "step", "scope"]
        if path.exists():
            with path.open(newline="") as f:
                reader = csv.DictReader(f)
                # A retry can resume before a previously published validation.
                rows = [r for r in reader if int(r["step"]) < row["step"]]
                headers = reader.fieldnames or headers
        headers = [*headers, *sorted(row.keys() - set(headers))]
        write_csv(path, headers, [*rows, row])

    @torch.no_grad()
    def finish(self, epoch, step):
        if self.rank != 0:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        primary = self.router.primary_counts.tolist()
        challenger = self.router.probe_counts.tolist()
        ema = self.router.traffic_ema.tolist()
        bias = self.router.bias.tolist()
        lut = self.router.lookup_table().cpu()
        # Ship the alternate LUT alongside existing diagnostics, without duplicating weights.
        raw_lut = self.router.lookup_table(unbiased=True).cpu()
        settings = self._read_settings()
        settings["unbiased_lut"] = {
            "epoch": epoch,
            "step": step,
            "contexts": raw_lut.numel(),
            "changed_contexts": int((raw_lut != lut).sum()),
            "expert_ids_uint8_base64": base64.b64encode(
                raw_lut.numpy().tobytes()
            ).decode("ascii"),
        }
        if self.router.extra_bias_multipliers:
            # The matches can use two reduced biases; keep the full LUT available too.
            settings["full_bias_lut"] = {
                "bias_multiplier": 1.0,
                "expert_ids_uint8_base64": base64.b64encode(
                    lut.numpy().tobytes()
                ).decode("ascii"),
            }
        for name, multiplier in self.router.validation_biases:
            if multiplier == 0 and name != "comparison":
                continue  # Already stored in unbiased_lut.
            alternate = self.router.lookup_table(multiplier=multiplier).cpu()
            settings[f"{name}_lut"] = {
                "bias_multiplier": multiplier,
                "primary_sha256": hashlib.sha256(lut.numpy().tobytes()).hexdigest(),
                "changed_contexts": int((alternate != lut).sum()),
                "expert_ids_uint8_base64": base64.b64encode(
                    alternate.numpy().tobytes()
                ).decode("ascii"),
            }
        self._write_settings(settings)
        # Count on the host once instead of contending on CUDA bins.
        lut_counts = lut.long().bincount(minlength=len(primary)).tolist()

        validation = self.latest is not None and self.latest[0] == step
        scope = self.latest[1] if validation else "unavailable"
        if validation:
            game, tree, val_probe = self.latest[2][:3].cpu().tolist()
            regret_sum, regret_weight = self.latest[3].cpu().tolist()
            val_total = sum(game) + sum(tree)
        else:
            val_total = 0

        recent = (
            self.latest_train_window[1]
            if validation
            else (self.router.primary_counts - self.window_primary_start).tolist()
        )
        recent_total = sum(recent)
        recent_share = [n / recent_total if recent_total else None for n in recent]
        path = self.directory / "final-routing.csv"
        print(
            f"[MOE11 final routing] epoch={epoch} step={step} scope={scope} n={val_total:,}"
        )
        rows = []
        for expert, count in enumerate(primary):
            row = {
                "epoch": epoch,
                "step": step,
                "validation_scope": scope,
                "expert_id": expert,
                "train_primary_count": count,
                "recent_train_primary_count": recent[expert],
                "recent_train_primary_share": recent_share[expert],
                "train_primary_ema": ema[expert],
                "train_challenger_count": challenger[expert],
                "val_primary_count": None,
                "val_primary_share": None,
                "val_game_count": None,
                "val_search_tree_count": None,
                "val_challenger_count": None,
                "val_positive_regret": None,
                "lut_context_count": lut_counts[expert],
                "lut_context_share": lut_counts[expert] / lut.numel(),
                "persistent_bias": bias[expert],
            }
            if validation:
                val_count = game[expert] + tree[expert]
                row.update(
                    val_primary_count=val_count,
                    val_primary_share=val_count / val_total if val_total else None,
                    val_game_count=game[expert],
                    val_search_tree_count=tree[expert],
                    val_challenger_count=val_probe[expert],
                    val_positive_regret=regret_sum[expert] / regret_weight[expert]
                    if regret_weight[expert]
                    else None,
                )
            rows.append(row)
        profile = routing_profile(
            lut.numpy(), [row["val_primary_count"] or 0 for row in rows], recent
        )
        pending = self.directory / "routing-profile.tmp"
        pending.write_text(profile + "\n")
        pending.replace(self.directory / "routing-profile.txt")
        print(profile, flush=True)
        write_csv(path, list(rows[0]), rows)
        print(f"[MOE11 final routing] {path}", flush=True)
