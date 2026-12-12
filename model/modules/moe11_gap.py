"""Pair each challenger's training score with its measured loss gain."""

import torch
import torch.distributed as dist

GAP_EDGES = (-1.0, -0.25, 0.0, 0.25, 0.75, 1.5, 3.0)
GAP_BINS = len(GAP_EDGES) + 1
GAP_STAT_COUNT = 5
MARGIN_PROBABILITY_EDGES = (0.001, 0.01, 0.05, 0.25)
REPLAY_TEMPERATURES = (0.75, 1.0, 1.25)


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


@torch.no_grad()
def margin_probability_histogram(probability, gain, gradient, weights):
    probability = probability.float().flatten()
    gain, gradient, weights = (
        value.float().flatten() for value in (gain, gradient, weights)
    )
    valid = (
        torch.isfinite(probability)
        & torch.isfinite(gain)
        & torch.isfinite(gradient)
        & torch.isfinite(weights)
    )
    bins = torch.bucketize(
        probability, probability.new_tensor(MARGIN_PROBABILITY_EDGES), right=True
    )
    values = torch.stack((gain > 0, gain * weights, gradient * weights))
    values = torch.where(valid, values, 0)
    return values.new_zeros(
        (values.shape[0], len(MARGIN_PROBABILITY_EDGES) + 1)
    ).scatter_add_(1, bins.expand_as(values), values)


@torch.no_grad()
def temperature_gradient_agreement(contexts, candidate_ids, scores, losses, weights):
    """Compare score gradients with losses on other positions sharing a context."""
    split = torch.arange(len(contexts), device=contexts.device) % 2
    peers = (contexts[:, None] == contexts[None, :]) & (
        split[:, None] != split[None, :]
    )
    peer_weights = peers.to(losses.dtype) * weights.T
    peer_mass = peer_weights.sum(1, keepdim=True)
    heldout_loss = (peer_weights @ losses) / peer_mass.clamp_min(1e-12)
    heldout_cost = heldout_loss.gather(1, candidate_ids)
    preference = heldout_cost - heldout_cost.mean(1, keepdim=True)
    fit_cost = losses.gather(1, candidate_ids)
    matched = peer_mass > 0
    matched_weights = weights * matched
    agreements = []
    for temperature in REPLAY_TEMPERATURES:
        p = (scores / temperature).softmax(dim=1)
        expected = (p * fit_cost).sum(dim=1, keepdim=True)
        gradient = p * (fit_cost - expected) / temperature
        agreement = (gradient * preference).sum(dim=1, keepdim=True)
        agreements.append((matched_weights * agreement).sum())
    stats = torch.stack(
        (
            matched.sum(),
            weights.new_tensor(len(contexts)),
            matched_weights.sum(),
            *agreements,
        )
    )
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(stats)
    metrics = {"temperature_same_context_share": stats[0] / stats[1].clamp_min(1)}
    for temp, total in zip(REPLAY_TEMPERATURES, stats[3:]):
        metrics[f"temperature_agreement_{temp:.2f}"] = total / stats[2].clamp_min(1e-12)
    return metrics
