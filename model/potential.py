"""Training-only score baseline and validation of the two residual readouts."""

import torch
from torch import nn

# Nearest 32 score units. Pool sparse tails into the two outer buckets.
STEP = 32
LIMIT = 16
BINS = 2 * LIMIT + 1
THRESHOLDS = (64, 128)


class PotentialBaseline(nn.Module):
    """Two independent six-term fits. Input and output use trainer NNUE units."""

    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale
        self.weight = nn.Parameter(torch.zeros(2, 6))

    def forward(self, main):
        # Normalize the polynomial terms and bound extrapolation on extreme scores.
        x = (main.detach() * self.scale).clamp(-2048, 2048) / 1024
        a = x.abs()
        denom = a + 64 / 1024
        basis = torch.cat(
            (torch.ones_like(x), a, x, a / denom, x / denom, x.square()), dim=1
        )
        return nn.functional.linear(basis, self.weight)


def bucket_indices(score):
    return (score.flatten() / STEP).round().clamp(-LIMIT, LIMIT).long() + LIMIT


def conditional_penalty(score, residual):
    """Batch-frequency-weighted squared conditional means, in NNUE units."""
    values = torch.cat((torch.ones_like(score), residual), dim=1)
    totals = values.new_zeros(BINS, 3).index_add_(0, bucket_indices(score), values)
    return (totals[:, 1:].square() / totals[:, :1].clamp_min(1)).sum() / (
        2 * score.numel()
    )


class PotentialStats:
    """Accumulate sufficient statistics over validation positions, never batch correlations."""

    def __init__(self, device):
        # count, sums and squares of H+/H-/P+/P-, P and total cross-products,
        # squared total extensions, then three event counts per threshold.
        dtype = torch.float32 if device.type == "mps" else torch.float64
        self.totals = torch.zeros(
            BINS, 13 + 3 * len(THRESHOLDS), dtype=dtype, device=device
        )

    @torch.no_grad()
    def update(self, score, baseline, residual):
        # Preserve signed means in the table. Correlate outward extensions:
        # more negative lower predictions correspond to greater downside.
        hp, hm = baseline.to(self.totals).unbind(1)
        p, m = residual.to(self.totals).unbind(1)
        upper, lower = hp + p, hm + m
        values = [
            torch.ones_like(p),
            hp,
            hm,
            p,
            m,
            hp.square(),
            hm.square(),
            p.square(),
            m.square(),
            -p * m,
            -upper * lower,
            upper.square(),
            lower.square(),
        ]
        for t in THRESHOLDS:
            up, down = p >= t, -m >= t
            values.extend((up & ~down, down & ~up, up & down))
        self.totals.index_add_(0, bucket_indices(score), torch.stack(values, 1))

    def summarize(self):
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(self.totals)
        rows = self.totals.cpu()
        total = rows.sum(0)
        if not total[0]:
            return {}

        def moments(data):
            n = data[..., :1].clamp_min(1)
            mean = data[..., 1:5] / n
            var = (data[..., 5:9] / n - mean.square()).clamp_min(0)
            cov = data[..., 9] / n[..., 0] + mean[..., 2] * mean[..., 3]
            return mean, var, cov

        def corr(cov, variances):
            denom = variances.prod(-1).sqrt()
            return torch.where(denom > 0, (cov / denom).clamp(-1, 1), torch.nan)

        mean, var, cov = moments(total)
        means, variances, covs = moments(rows)
        counts = rows[:, 0]
        n = total[0]
        full_mean = mean[:2] + mean[2:]
        full_var = (total[11:13] / n - full_mean.square()).clamp_min(0)
        metrics = {
            "positions": int(n),
            "corr_total": float(corr(total[10] / n + full_mean.prod(), full_var)),
            "corr_P": float(corr(cov, var[2:])),
            "corr_P_within_eval": float(corr(counts @ covs, counts @ variances[:, 2:])),
        }
        for i, t in enumerate(THRESHOLDS):
            events = rows[:, 13 + 3 * i : 16 + 3 * i]
            for label, count in zip(
                ("up_only", "down_only", "both"), events.sum(0), strict=True
            ):
                metrics[f"{label}_{t}"] = int(count)
            up, down, both = events.unbind(1)
            metrics[f"expected_both_{t}"] = float(
                ((up + both) * (down + both) / counts.clamp_min(1)).sum()
            )
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            print(
                "Potential validation (outward correlation, thresholds in score units):",
                metrics,
            )
            print(
                "Eval (outer bins pooled) | N | H+ mean/std | H- mean/std | P+ mean/std | P- mean/std | corr(P+, -P-)"
            )
            correlations = corr(covs, variances[:, 2:])
            for i in counts.nonzero().flatten().tolist():
                cells = " | ".join(
                    f"{mu:.3f}/{sd:.3f}"
                    for mu, sd in zip(means[i], variances[i].sqrt(), strict=True)
                )
                print(
                    f"{(i - LIMIT) * STEP:+d} | {int(counts[i])} | {cells} | {correlations[i]:.4f}"
                )
        return {f"potential/{key}": value for key, value in metrics.items()}
