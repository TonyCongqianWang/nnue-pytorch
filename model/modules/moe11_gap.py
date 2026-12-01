"""Pair each challenger's training score with its measured loss gain."""

import torch

GAP_EDGES = (-1.0, -0.25, 0.0, 0.25, 0.75, 1.5, 3.0)
GAP_BINS = len(GAP_EDGES) + 1
GAP_STAT_COUNT = 5


@torch.no_grad()
def gap_loss_histogram(scores, gain, weights):
    gap = (scores[:, :1] - scores[:, 1:]).float()
    gain = gain.float()
    weights = weights.expand_as(gain).float()
    valid = torch.isfinite(gap) & torch.isfinite(gain) & torch.isfinite(weights)
    weights = torch.where(valid, weights, 0.0)
    gain = torch.where(valid, gain, 0.0)
    wins = gain > 0
    bins = torch.bucketize(gap.contiguous(), gap.new_tensor(GAP_EDGES), right=True)
    values = torch.stack(
        (valid, weights, weights * wins, weights * gain, weights * gain.clamp_min(0))
    )
    return values.new_zeros((GAP_STAT_COUNT, GAP_BINS)).scatter_add_(
        1,
        bins.reshape(1, -1).expand(GAP_STAT_COUNT, -1),
        values.reshape(GAP_STAT_COUNT, -1),
    )
