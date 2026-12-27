import copy
import io

import pytest
import torch
import tyro
from torch.nn import functional as F

from config import TrainingConfig
from model.config import LambdaConfig, LossParams, ModelConfig, NNUEConfig
from model.model import NNUEModel
from model.modules.moe11 import CONTEXTS, EXPERTS, JointRouter
from model.nnue import (
    NNUE,
    calculate_moe11_losses,
    calculate_sf_loss,
    challenger_margin_loss,
    soft_route_loss,
)
from model.utils.serialize import NNUEReader, NNUEWriter, verify_moe11_lut


def make_nnue(**routing):
    return NNUE(
        NNUEConfig(
            features="K32H3^", model_config=ModelConfig(L1=16, moe11=True, **routing)
        )
    )


def make_batch(n=19, seed=7):
    rng = torch.Generator().manual_seed(seed)
    us = torch.randint(2, (n, 1), generator=rng).float()
    white = torch.randint(50000, (n, 5), generator=rng, dtype=torch.int32)
    black = torch.randint(50000, (n, 5), generator=rng, dtype=torch.int32)
    outcome = torch.randint(5, (n, 1), generator=rng).float() / 2
    outcome[-1] = 2
    score = torch.randint(-500, 500, (n, 1), generator=rng).float()
    context = torch.randint(CONTEXTS, (n,), generator=rng)
    return us, 1 - us, white, black, outcome, score, context


def test_unversioned_moe_cli_matches_legacy_flags():
    def parse(prefix):
        return tyro.cli(
            TrainingConfig,
            args=[
                "training.binpack",
                "--optimizer-name=adamw",
                f"--{prefix}",
                f"--{prefix}-candidates=4",
                f"--{prefix}-exploration=0",
                f"--no-{prefix}-balance",
                f"--{prefix}-router-only",
                "--resume-from-checkpoint=last.ckpt",
            ],
        )

    current = parse("moe")
    assert current == parse("moe11")
    assert current.moe11_router_only
    assert not current.nnue_config.model_config.moe11_balance


def test_balance_recovers_starved_experts_when_logits_fit_controller_range():
    from model.modules.moe11 import (
        BALANCE_MAX_STRENGTH,
        BALANCE_STRENGTH,
        limit_score_range,
    )
    from model.modules.moe11_balance import assignment_counts, solve_biases

    generator = torch.Generator().manual_seed(43)
    dead = torch.tensor([4, 16, 22, 25, 28, 30, 31, 39, 41])
    active = torch.tensor([i for i in range(EXPERTS) if i not in dead])
    scores = torch.randn(4096, EXPERTS, generator=generator)
    scores[:, dead] -= 12
    winner = active[torch.randint(len(active), (len(scores),), generator=generator)]
    scores.scatter_(1, winner[:, None], 10)
    router = JointRouter(0.05, True, 11, 0xAB005CEF)
    bounded = limit_score_range(scores, 2.0)
    assert torch.equal(bounded.argmax(1), scores.argmax(1))
    assert (bounded.amax(1) - bounded.amin(1)).max().item() <= 2.000001

    def replay(logits, target, strength, max_strength):
        bias = torch.zeros(EXPERTS)
        for _ in range(12):
            solved, _, _ = solve_biases(
                logits, bias, target, strength, max_strength, 4.0
            )
            counts = assignment_counts(logits, solved)
            bias.lerp_(solved, 0.1)
        return counts, logits + solved

    old, _ = replay(scores, router.uniform, 0.25, 0.75)
    new, dispatch = replay(
        bounded,
        router.rank_target,
        BALANCE_STRENGTH,
        BALANCE_MAX_STRENGTH,
    )
    assert not old[dead].any()
    assert (new > 0).all()
    assert (dispatch.topk(2).values.softmax(1).prod(1) >= 1e-3).all()


def test_centered_z_loss_penalizes_logit_growth_in_both_directions():
    from model.modules.moe11 import router_z_loss

    direction = torch.linspace(-1, 1, EXPERTS, dtype=torch.double)
    scale = torch.tensor(8.0, requires_grad=True, dtype=torch.double)
    logits = (scale * direction)[None, :]
    loss = router_z_loss(logits)
    torch.testing.assert_close(loss, router_z_loss(logits + 50))
    torch.testing.assert_close(loss, router_z_loss(-logits))
    assert router_z_loss(torch.zeros_like(logits)).abs() < 1e-12
    assert torch.autograd.grad(loss, scale)[0] > 0
    assert loss > router_z_loss(logits / 2)


def test_soft4_expected_cost_gradient_rewards_a_better_fourth_expert():
    scores = torch.tensor([[0.0, -0.5, -1.0, -1.5]], requires_grad=True)
    costs = torch.tensor([[0.004, 0.005, 0.006, 0.003]], requires_grad=True)
    temperature = 0.75
    route, probabilities = soft_route_loss(
        scores, costs[:, :1], costs[:, 1:], torch.ones((1, 1)), temperature
    )
    expected = (probabilities * costs).sum()
    torch.testing.assert_close(route, expected)
    gradient, cost_gradient = torch.autograd.grad(
        route, (scores, costs), allow_unused=True
    )
    torch.testing.assert_close(
        gradient, probabilities * (costs - expected) / temperature
    )
    assert gradient[0, 3] < 0
    assert cost_gradient is None


def test_challenger_margin_corrects_only_the_missed_winner():
    scores = torch.tensor(
        [
            [0.0, -1.0, -2.0, -3.0],
            [0.0, -8.0, -2.0, -3.0],
            [0.0, 0.4, -2.0, -3.0],
            [0.0, -1.0, -2.0, -3.0],
            [0.0, -1.0, -2.0, -3.0],
        ],
        requires_grad=True,
    )
    costs = torch.tensor(
        [
            [0.004, 0.001, 0.007, 0.005],
            [0.004, 0.001, 0.007, 0.005],
            [0.004, 0.001, 0.007, 0.005],
            [0.001, 0.004, 0.007, 0.005],
            [0.004, 0.0039, 0.007, 0.005],
        ],
        requires_grad=True,
    )
    loss, clear_miss, _, _ = challenger_margin_loss(
        scores,
        scores.softmax(1),
        costs[:, :1],
        costs[:, 1:],
        torch.ones(5, 1),
        0.35,
        0.002,
    )
    gradient, cost_gradient = torch.autograd.grad(
        loss, (scores, costs), allow_unused=True
    )
    expected = torch.tensor([[0.2, -0.2, 0, 0]]).repeat(5, 1)
    expected[2:4].zero_()
    expected[4] *= 0.05
    torch.testing.assert_close(gradient, expected)
    torch.testing.assert_close(clear_miss, torch.tensor(0.4))
    assert cost_gradient is None


def test_challenger_margin_amplifies_only_the_low_probability_winner():
    winner_mass = torch.tensor([0.25, 0.05, 0.01, 0.0009])
    excluded_mass = torch.full((4,), 0.03)
    probabilities = torch.stack(
        (
            1 - winner_mass - 2 * excluded_mass,
            excluded_mass,
            winner_mass,
            excluded_mass,
        ),
        dim=1,
    )
    scores = (0.75 * probabilities.log()).requires_grad_()
    costs = torch.tensor([[0.004, 0.007, 0.001, 0.005]]).expand(4, -1)

    loss, _, _, histogram = challenger_margin_loss(
        scores,
        (scores / 0.75).softmax(1),
        costs[:, :1],
        costs[:, 1:],
        torch.ones(4, 1),
        0.35,
        0.002,
        max_amplification=100.0,
        probability_scale=0.014,
        record_probability_histogram=True,
    )
    (gradient,) = torch.autograd.grad(loss, scores)
    amplification = torch.tensor([1.31, 8.20, 66.55, 99.59])
    expected = amplification[:, None] * torch.tensor([[0.25, 0, -0.25, 0]])
    torch.testing.assert_close(gradient, expected, atol=0.004, rtol=0)
    torch.testing.assert_close(histogram[0].sum(), torch.tensor(4.0))
    torch.testing.assert_close(histogram[0, 0], torch.tensor(1.0))
    torch.testing.assert_close(histogram[1, 0], torch.tensor(0.003))
    torch.testing.assert_close(histogram[2, 0], 4 * gradient[3, 0])


def test_forward_kl_corrects_an_overlooked_winner():
    scores = torch.tensor([[0.94, 0.01, 0.03, 0.02]]).log().mul(0.9).requires_grad_()
    costs = torch.tensor([[0.0040, 0.0010, 0.0050, 0.0060]], requires_grad=True)
    kl, probabilities = soft_route_loss(
        scores,
        costs[:, :1],
        costs[:, 1:],
        torch.ones(1, 1),
        0.9,
        kl_tau=0.002,
        kl_smoothing=0.05,
    )
    gradients, cost_gradients = torch.autograd.grad(
        kl, (scores, costs), allow_unused=True
    )
    target = 0.95 * (-costs.detach() / 0.002).softmax(dim=1) + 0.05 / 4
    torch.testing.assert_close(gradients, (probabilities - target) / 0.9)
    assert cost_gradients is None
    assert gradients[0, 0] > 0 and gradients[0, 1] < 0


def test_batch_targets_use_fixed_expert_ids_and_linear_recovery():
    from model.modules.moe11 import BALANCE_MAX_STRENGTH, BALANCE_STRENGTH
    from model.modules.moe11_balance import routing_targets

    baseline = torch.tensor([0.15, 0.85, 0.0])
    rank_target = torch.tensor([0.60, 0.30, 0.10])
    # This batch ranks expert 1 first. The largest power target still belongs to
    # expert 0, whose traffic is a quarter of its target. Expert 2 is idle.
    requested = torch.tensor([0.54375, 0.575, 0.10])
    actual = routing_targets(
        baseline, rank_target, BALANCE_STRENGTH, BALANCE_MAX_STRENGTH
    )
    torch.testing.assert_close(actual, requested / requested.sum())


def test_batch_controller_decays_before_solve_and_scores_candidates_raw(monkeypatch):
    from model.modules import moe11

    router = JointRouter(
        0.0,
        True,
        11,
        0xAB005CEF,
        num_candidates=4,
        bias_decay=0.998,
    )
    prior = torch.linspace(0.6, -0.6, EXPERTS)
    router.bias.copy_(prior)
    starting_bias = moe11.center(prior) * 0.998
    logits = torch.linspace(1.0, -1.0, EXPERTS).repeat(3, 1).requires_grad_()
    solved = torch.zeros(EXPERTS)
    solved[7] = 3.0
    solved = moe11.center(solved)

    def solve(scores, bias, target, strength, maximum, span):
        assert (strength, maximum, span) == (0.5, 1.0, 0.0)
        assert not scores.requires_grad
        torch.testing.assert_close(bias, starting_bias)
        return solved, target, target

    monkeypatch.setattr(moe11, "gather_and_solve", solve)
    monkeypatch.setattr(router, "raw_logits", lambda _: logits)
    context = torch.arange(len(logits))
    route = router.candidates(context, training=True)
    ids = torch.cat((route.primary[:, None], route.challengers), dim=1)
    assert route.disagreement.all() and (route.primary == 7).all()
    torch.testing.assert_close(ids, (logits + solved).argsort(descending=True)[:, :4])
    torch.testing.assert_close(route.scores, logits.gather(1, ids))
    assert route.scores.requires_grad
    torch.testing.assert_close(
        router.bias, moe11.center(starting_bias.lerp(solved, 0.1))
    )
    torch.testing.assert_close(router.last_starting_bias, starting_bias)
    torch.testing.assert_close(router.last_solved_bias, solved)

    validation = router.candidates(context, training=False)
    ids = torch.cat((validation.primary[:, None], validation.challengers), dim=1)
    torch.testing.assert_close(validation.primary, router.inference_ids(context))
    torch.testing.assert_close(validation.scores, logits.gather(1, ids))


@pytest.mark.parametrize(
    "distribution, scale", [("uniform", 0.02), ("gaussian", 0.004)]
)
def test_balance_jitter_shares_noise_with_routing_loss_only(
    monkeypatch,
    distribution,
    scale,
):
    from model.modules import moe11

    router = JointRouter(
        0.0,
        True,
        11,
        0xAB005CEF,
        num_candidates=4,
        bias_decay=0.95,
        balance_strength=0.55,
        balance_jitter=scale,
        balance_jitter_distribution=distribution,
    )
    prior = torch.linspace(-0.002, 0.002, EXPERTS)
    router.bias.copy_(prior)
    starting = moe11.center(prior) * 0.95
    logits = torch.linspace(0.006, -0.006, EXPERTS).repeat(64, 1).requires_grad_()
    solved = torch.zeros(EXPERTS)
    solved[7] = 0.004
    solved = moe11.center(solved)
    inputs = []

    def solve(scores, bias, target, strength, maximum, span):
        assert (strength, maximum, span) == (0.55, 1.0, 0.0)
        torch.testing.assert_close(bias, starting)
        assert not scores.requires_grad
        inputs.append(scores.clone())
        return solved, target, target

    monkeypatch.setattr(moe11, "gather_and_solve", solve)
    monkeypatch.setattr(router, "raw_logits", lambda _: logits)
    contexts = torch.zeros(len(logits), dtype=torch.long)
    route = router.candidates(contexts, training=True)
    (perturbed,) = inputs
    noise = perturbed - logits
    if distribution == "uniform":
        assert noise.abs().max() <= scale
    else:
        torch.testing.assert_close(
            noise.std(), noise.new_tensor(scale), rtol=0.05, atol=0
        )
        assert noise.abs().max() > 3 * scale
    assert perturbed.unique(dim=0).shape[0] == len(logits)
    expected_ids = (perturbed + solved).topk(4, dim=1).indices
    ids = torch.cat((route.primary[:, None], route.challengers), dim=1)
    torch.testing.assert_close(ids, expected_ids)
    torch.testing.assert_close(route.scores, perturbed.gather(1, ids))
    torch.testing.assert_close(route.z_loss, moe11.router_z_loss(logits))
    route.scores.sum().backward()
    torch.testing.assert_close(
        logits.grad, torch.zeros_like(logits).scatter_(1, ids, 1.0)
    )
    validation = router.candidates(contexts, training=False)
    val_ids = torch.cat((validation.primary[:, None], validation.challengers), dim=1)
    torch.testing.assert_close(validation.scores, logits.gather(1, val_ids))

    metrics = router.jitter_assignment_metrics(contexts, route.primary)
    assert len(inputs) == 2
    torch.testing.assert_close(inputs[1], logits)
    torch.testing.assert_close(
        metrics["jitter_assignment_flip_rate"],
        (route.primary != (logits + solved).argmax(dim=1)).float().mean(),
    )
    assert metrics["jitter_assignment_flip_rate"] > 0
    torch.testing.assert_close(
        router.candidates(contexts, training=False).primary,
        router.inference_ids(contexts),
    )
    assert len(inputs) == 2

    restored = JointRouter(0.0, True, 0, router.feature_hash)
    restored.load_state_dict(router.state_dict())
    assert restored.balance_strength == 0.55 and restored.balance_jitter == scale
    assert restored.balance_jitter_distribution == distribution


def test_soft2_with_z_loss_learns_to_overcome_a_bias_gap_above_two():
    torch.manual_seed(11)
    router = JointRouter(0.0, False, 11, 0xAB005CEF)
    context = torch.zeros(1, dtype=torch.long)
    with torch.no_grad():
        # Start with zero logits while keeping a gradient through the projection.
        for field in router.fields:
            field.weight.zero_()
        router.bias.fill_(-4.0)
        router.bias[:2] = torch.tensor([1.4, -1.4])
    assert not router.score_range and not router.bias_span
    assert router.inference_ids(context).item() == 0
    optimizer = torch.optim.SGD(router.parameters(), lr=16)
    # This advantage is on the scale of the measured validation pair regret.
    costs = torch.full((EXPERTS, 1), 0.005)
    costs[1] = 0.0044
    for _ in range(1200):
        pair = router.candidates(context, training=False)
        loss, _ = soft_route_loss(
            pair.scores,
            costs[pair.primary],
            costs[pair.challengers.flatten()],
            torch.ones(1, 1),
            1.0,
        )
        optimizer.zero_grad()
        (loss + router.z_loss_weight * pair.z_loss).backward()
        optimizer.step()
    assert router.inference_ids(context).item() == 1


def test_uncapped_bias_recovers_large_score_offsets_without_drift():
    from model.modules.moe11_balance import assignment_counts, solve_biases

    router = JointRouter(0.0, True, 11, 0xAB005CEF)
    generator = torch.Generator().manual_seed(1)
    # Repeated rows stress ties and a global expert offset larger than the former cap.
    logits = torch.randn(1024, EXPERTS, generator=generator).repeat_interleave(4, dim=0)
    logits += torch.linspace(-12, 12, EXPERTS)
    args = (router.rank_target, 0.30, 0.95)
    clipped = solve_biases(logits, router.bias, *args, 4.0)[0]
    assert (clipped.max() - clipped.min()).item() <= 4.000001
    for _ in range(30):
        solved = solve_biases(logits, router.bias, *args, router.bias_span)[0]
        router.bias.lerp_(solved, 0.1)
    assert torch.isfinite(solved).all()
    assert 20 < (solver_span := solved.max() - solved.min()) < 30, solver_span
    assert (assignment_counts(logits, solved) > 0).all()


def test_legacy_checkpoint_retains_unbounded_inference_scoring():
    router = JointRouter(0.05, True, 11, 0xAB005CEF, score_range=0)
    checkpoint = router.state_dict()
    for key in ("score_range", "bias_span", "z_loss_weight"):
        checkpoint["_extra_state"].pop(key)
    restored = JointRouter(0.05, True, 11, 0xAB005CEF)
    restored.load_state_dict(checkpoint)
    contexts = torch.arange(111)
    assert (restored.score_range, restored.bias_span, restored.z_loss_weight) == (
        0,
        4,
        0,
    )
    torch.testing.assert_close(restored(contexts), router(contexts), atol=0, rtol=0)


def test_pair_gradient_finite_difference_order_gauge_temperature_and_alpha():
    costs_a = torch.tensor([[16.0], [2.0]], dtype=torch.double, requires_grad=True)
    costs_b = torch.tensor([[1.0], [2.0]], dtype=torch.double, requires_grad=True)
    weights = torch.tensor([[2.0], [3.0]], dtype=torch.double)
    for temperature in (0.3, 1.0, 2.0):
        logits = torch.tensor(
            [[0.3, -0.2], [0.7, 0.4]], dtype=torch.double, requires_grad=True
        )
        bias = torch.tensor([0.9, 0.7], dtype=torch.double, requires_grad=True)
        pair = logits + bias.detach()
        loss, p = soft_route_loss(pair, costs_a, costs_b, weights, temperature)
        swapped, _ = soft_route_loss(
            pair.flip(1) + 64, costs_b, costs_a, weights, temperature
        )
        torch.testing.assert_close(loss, swapped)
        for alpha in (0.0, 1.0, 3.0):
            grad, a_grad, b_grad, bias_grad = torch.autograd.grad(
                alpha * loss,
                (logits, costs_a, costs_b, bias),
                allow_unused=True,
                retain_graph=True,
            )
            expected = (
                alpha
                * weights[:, 0]
                / weights.sum()
                * p.prod(1)
                * (costs_b.detach() - costs_a.detach())[:, 0]
                / temperature
            )
            torch.testing.assert_close(grad[:, 1], expected)
            torch.testing.assert_close(grad[:, 0], -expected)
            assert grad[1].count_nonzero() == 0
            assert a_grad is b_grad is bias_grad is None
            delta = torch.zeros_like(pair)
            delta[0, 1] = 1e-5
            plus, _ = soft_route_loss(
                pair + delta, costs_a, costs_b, weights, temperature
            )
            minus, _ = soft_route_loss(
                pair - delta, costs_a, costs_b, weights, temperature
            )
            torch.testing.assert_close(grad[0, 1], alpha * (plus - minus) / 2e-5)
        updated = logits.detach() - grad
        assert updated[0].diff() > logits[0].diff()


def test_complete_stack_wins_where_a_single_layer_swap_loses():
    model = make_nnue(moe11_balance=False).model
    l1, l2, out = (
        model.layer_stacks.l1,
        model.layer_stacks.l2,
        model.layer_stacks.output,
    )
    with torch.no_grad():
        for layer in (l1, l2, out):
            layer.linear.weight.zero_()
            layer.linear.bias.zero_()
        # FC0 activations 0.5 and 0.1, readout factors 2 and 5.
        # Both FC1's linear and squared channels exist, but use its linear one here.
        l1.linear.weight[0, 0] = 0.5
        l1.linear.weight[l1.out_features, 0] = 0.1
        l2.linear.weight[0, l1.out_features] = 1
        l2.linear.weight[l2.out_features, l1.out_features] = 1
        out.linear.weight[0, 2 * l1.out_features + l2.out_features] = 2
        out.linear.weight[1, 2 * l1.out_features + l2.out_features] = 5
    ft = torch.ones(1, model.L1)
    a, b = torch.tensor([0]), torch.tensor([1])
    y_a = model.whole_stack(ft, a, False, False)
    y_b = model.whole_stack(ft, b, False, False)
    weights = list(model.layer_stacks.prepare(False))
    w0, b0 = weights[0]
    weights[0] = (w0.roll(l1.out_features, 0), b0.roll(l1.out_features, 0))
    mixed = model.whole_stack(ft, b, False, False, weights)
    torch.testing.assert_close(
        torch.cat([y_a, y_b, mixed]), torch.tensor([[1.0], [0.5], [2.5]])
    )
    scores = torch.tensor([[0.2, 0.1]], requires_grad=True)
    good, _ = soft_route_loss(
        scores, y_a.square(), y_b.square(), torch.ones_like(y_a), 1
    )
    wrong, _ = soft_route_loss(
        scores, y_a.square(), mixed.square(), torch.ones_like(y_a), 1
    )
    assert torch.autograd.grad(good, scores)[0][0, 1] < 0
    assert torch.autograd.grad(wrong, scores)[0][0, 1] > 0


def reference_stack(stacks, x, expert, qat):
    q = stacks.quantization
    with torch.no_grad():
        layers = [
            layer.at_index(expert) for layer in (stacks.l1, stacks.l2, stacks.output)
        ]

    def fc(x, layer, key):
        w, b = layer.weight, layer.bias
        if qat:
            w = q.fake_quantize_weights(w, f"{key}_weight")
            b = q.fake_quantize_weights(b, f"{key}_bias")
        return F.linear(x, w, b)

    def activate(x):
        sq = x.square()
        if qat:
            sq, x = q.fake_quantize_ls_act(sq), q.fake_quantize_ls_act(x)
        return q.clip_ls_act(torch.cat((sq * q.sqr_crelu_correction_factor, x), dim=1))

    a = fc(x, layers[0], "ls_l1")
    skip = a[:, -2:-1] - a[:, -1:]
    a = activate(a)
    b = activate(fc(a, layers[1], "ls_l2"))
    output = fc(torch.cat((a, b), dim=1), layers[2], "ls_output")
    if qat:
        return q.fake_quantize_output(output + q.fake_quantize_skip_act(skip))
    return output + skip


@pytest.mark.parametrize("qat", [False, True])
@pytest.mark.parametrize("candidates", [2, 4])
def test_full_probe_reference_coverage_and_gradient_isolation(qat, candidates):
    torch.manual_seed(8)
    nnue = make_nnue(
        moe11_candidates=candidates,
        moe11_exploration=1.0 if candidates == 2 else 0.0,
        moe11_probe_chunk=7,
    )
    model = nnue.model
    stacks = model.layer_stacks
    with torch.no_grad():
        model.input.bias.fill_(0.38)
        for layer in (stacks.l1, stacks.l2, stacks.output):
            layer.linear.bias.add_(torch.randn_like(layer.linear.bias) * 0.03)
            layer.linear.weight.add_(torch.randn_like(layer.linear.weight) * 0.01)
    batch = make_batch()
    ft_calls = []
    hook = model.input.register_forward_hook(
        lambda _, args, value: ft_calls.append((args[-2:], value))
    )
    trace = []
    hooks = [
        layer.register_forward_pre_hook(
            lambda _, args, name=name: trace.append((name, args[1].clone(), args[2]))
        )
        for name, layer in (
            ("fc0", stacks.l1),
            ("fc1", stacks.l2),
            ("readout", stacks.output),
        )
    ]
    args = (*batch[:4], batch[-1], qat, qat)
    prediction = model(*args, probe=True, update_routes=True)
    hook.remove()
    for hook in hooks:
        hook.remove()
    [(ft_flags, ft)] = ft_calls
    assert ft_flags == (qat, qat)
    primary, challenger = prediction.route[:2]
    assert (primary[:, None] != challenger).all()
    assert challenger.shape == (len(primary), candidates - 1)
    for offset, ids in zip(
        range(0, len(trace), 3), (primary, *challenger.flatten().split(7))
    ):
        assert [entry[0] for entry in trace[offset : offset + 3]] == [
            "fc0",
            "fc1",
            "readout",
        ]
        for _, observed, flag in trace[offset : offset + 3]:
            assert torch.equal(observed, ids)
            assert flag == qat
    torch.testing.assert_close(
        model.router.primary_counts, primary.bincount(minlength=EXPERTS)
    )
    torch.testing.assert_close(
        model.router.probe_counts, challenger.flatten().bincount(minlength=EXPERTS)
    )
    assert model.router.probe_step == 1

    for original, choices in (
        (prediction.primary, primary),
        (prediction.challengers, challenger),
    ):
        ref = torch.cat(
            [
                reference_stack(stacks, x[None], int(expert), qat)
                for x, expert in zip(
                    ft.detach().repeat_interleave(choices.numel() // len(ft), dim=0),
                    choices.flatten(),
                )
            ]
        )
        torch.testing.assert_close(
            original, ref.reshape_as(original), atol=2e-6, rtol=1e-5
        )

    # Another challenger cannot change the hard prediction.
    before = model(*args, probe=True)
    original_select = model.router.select

    def alternate(logits, training):
        ids, *rest = original_select(logits, training)
        ids[:, 1] = (ids[:, 0] + 1) % EXPERTS
        return ids, *rest

    model.router.select = alternate
    after = model(*args, probe=True)
    torch.testing.assert_close(before.primary, after.primary, rtol=0, atol=0)
    assert (before.challengers != after.challengers).any()
    assert not prediction.challengers.requires_grad
    assert model.router.probe_step == 1
    assert model.router.primary_counts.sum() == len(primary)
    assert model.router.probe_counts.sum() == len(primary) * (candidates - 1)

    main, total, _ = nnue.compute_losses(prediction, batch, 0)
    router = tuple(model.router.parameters())
    dense_ft = tuple(model.input.parameters()) + tuple(stacks.parameters())
    main_grads = torch.autograd.grad(
        main, (*router, *dense_ft), retain_graph=True, allow_unused=True
    )
    assert all(g is None for g in main_grads[: len(router)])
    used = dict(
        zip(
            [f"input.{n}" for n, _ in model.input.named_parameters()]
            + [n for n, _ in stacks.named_parameters()],
            main_grads[len(router) :],
        )
    )
    for name, gradient in used.items():
        assert gradient is not None and gradient.count_nonzero(), name
    for layer_name, layer in zip(
        ("l1", "l2", "output"), (stacks.l1, stacks.l2, stacks.output)
    ):
        grads = used[f"{layer_name}.linear.weight"].view(
            EXPERTS, layer.out_features, -1
        )
        untouched = primary.bincount(minlength=EXPERTS) == 0
        assert grads[untouched].count_nonzero() == 0
    aux = total - main
    # Isolate a new route objective to exclude a cancelling main-loss graph.
    _, route, _ = calculate_moe11_losses(
        prediction.primary * model.quantization.nnue2score,
        prediction.challengers * model.quantization.nnue2score,
        prediction.route.scores,
        batch[5],
        batch[4],
        nnue.config.loss_params,
        nnue.current_lambda,
        1,
    )
    route_grads = torch.autograd.grad(
        route, (*router, *dense_ft), retain_graph=True, allow_unused=True
    )
    assert any(g is not None and g.count_nonzero() for g in route_grads[: len(router)])
    assert all(g is None for g in route_grads[len(router) :])
    z_loss = prediction.route.z_loss
    z_grads = torch.autograd.grad(z_loss, (*router, *dense_ft), allow_unused=True)
    assert any(g is not None and g.count_nonzero() for g in z_grads[: len(router)])
    assert all(g is None for g in z_grads[len(router) :])
    torch.testing.assert_close(aux, route + model.router.z_loss_weight * z_loss)


# Reference from the pinned trainer default.
def master_remap(
    score: torch.Tensor, base: float, scale: float, decay: float
) -> torch.Tensor:
    mate_score = 32000
    max_mate_ply = 245
    tb_mate_threshold = mate_score - max_mate_ply

    abs_score = score.abs()
    is_mate = abs_score >= tb_mate_threshold

    plies = (mate_score - abs_score).clamp(min=0)
    remapped_abs = base + (decay**plies) * scale
    remapped_score = torch.where(score < 0, -remapped_abs, remapped_abs)

    return torch.where(is_mate, remapped_score, score)


def master_loss(scorenet, score, outcome, loss_params, actual_lambda):
    score = master_remap(
        score,
        base=loss_params.tb_remap_base,
        scale=loss_params.tb_remap_scale,
        decay=loss_params.tb_remap_decay,
    )

    # convert the network and search scores to an estimate match result
    # based on the win_rate_model, with scalings and offsets optimized
    q = (scorenet - loss_params.in_offset) / loss_params.in_scaling
    qm = (-scorenet - loss_params.in_offset) / loss_params.in_scaling
    qf = 0.5 * (1.0 + q.sigmoid() - qm.sigmoid())

    s = (score - loss_params.out_offset) / loss_params.out_scaling
    sm = (-score - loss_params.out_offset) / loss_params.out_scaling
    pf = 0.5 * (1.0 + s.sigmoid() - sm.sigmoid())

    # blend that eval based score with the actual game outcome
    # (search-tree samples, outcome > 1, have none and use the score alone)
    t = torch.where(outcome > 1.0, pf, outcome)

    pt = pf * actual_lambda + t * (1.0 - actual_lambda)

    # use a MSE-like loss function
    loss = torch.pow(torch.abs(pt - qf), loss_params.pow_exp)
    if loss_params.qp_asymmetry != 0.0:
        loss = loss * ((qf > pt) * loss_params.qp_asymmetry + 1)

    weights = 1 + (2.0**loss_params.w1 - 1) * torch.pow(
        (pf - 0.5) ** 2 * pf * (1 - pf), loss_params.w2
    )
    loss = (loss * weights).sum() / weights.sum()

    return loss


def test_master_reduction_and_jitter_once():
    rng = torch.Generator().manual_seed(3)
    a = (torch.randn(32, 1, generator=rng) * 250).requires_grad_()
    b = torch.randn(32, 1, generator=rng) * 250
    score = torch.linspace(-32000, 32000, 32).reshape(32, 1)
    outcome = torch.arange(32).reshape(32, 1) % 5 * 0.5
    params = LossParams(w1=3.7, lambda_config=LambdaConfig(lambda_=0.7))
    lam = torch.rand(32, 1, generator=rng)
    expected = master_loss(a, score, outcome, params, lam)
    actual, _, _ = calculate_moe11_losses(
        a, b, torch.zeros(32, 2), score, outcome, params, lam, 1
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, a)[0],
        torch.autograd.grad(expected, a)[0],
        rtol=0,
        atol=0,
    )

    nnue = make_nnue()
    batch = make_batch()
    pred = nnue.predict_batch(batch, 0, update_routes=True)
    state = torch.get_rng_state()
    jitter = nnue.lambda_scheduler.jitter_buffer.clone()
    main, _, _ = nnue.compute_losses(pred, batch, 0)
    after = torch.get_rng_state()
    torch.set_rng_state(state)
    nnue.lambda_scheduler.jitter_buffer.copy_(jitter)
    same_main = nnue.compute_loss_with_scorenet(pred.primary, batch, 0)
    torch.testing.assert_close(same_main, main, rtol=0, atol=0)
    torch.testing.assert_close(torch.get_rng_state(), after, rtol=0, atol=0)
    torch.testing.assert_close(
        calculate_sf_loss(a, score, outcome, params, lam), expected, rtol=0, atol=0
    )


@pytest.mark.parametrize("candidates", [2, 4])
def test_candidates_use_batch_solve_snapshot_and_eval_uses_persistent_bias(
    monkeypatch, candidates
):
    torch.manual_seed(46)
    nnue = make_nnue(moe11_candidates=candidates, moe11_exploration=0.0)
    router = nnue.model.router
    ids = make_batch()[-1]
    logits = router(ids).detach()
    bias = torch.linspace(-1, 1, EXPERTS)
    solves = []

    def solve(scores, *, record=False):
        solves.append(scores)
        assert not scores.requires_grad
        return bias

    monkeypatch.setattr(router, "batch_bias", solve)
    train = router.candidates(ids, True)
    order = (logits + bias).argsort(dim=1, descending=True, stable=True)
    assert len(solves) == 1
    assert torch.equal(train.primary, order[:, 0])
    assert torch.equal(train.challengers, order[:, 1:candidates])
    torch.testing.assert_close(train.scores, logits.gather(1, order[:, :candidates]))
    assert train.scores.requires_grad
    torch.testing.assert_close(router.bias, bias * 0.1)
    state = copy.deepcopy(router.state_dict())
    validation = router.candidates(ids, False)
    assert len(solves) == 1
    assert torch.equal(validation.primary, router.inference_ids(ids))
    assert torch.equal(validation.disagreement, validation.primary != train.primary)
    for k, value in router.state_dict().items():
        if torch.is_tensor(value):
            torch.testing.assert_close(value, state[k], atol=0, rtol=0)
        else:
            assert value == state[k]


def test_persistent_dispatch_applies_solve_to_next_batch(monkeypatch):
    torch.manual_seed(46)
    router = make_nnue(moe11_dispatch="persistent", moe11_exploration=0.0).model.router
    ids = make_batch()[-1]
    logits = router(ids).detach()
    start_bias = router.bias.clone()
    solved = torch.linspace(-1, 1, EXPERTS)
    monkeypatch.setattr(router, "batch_bias", lambda _, **kwargs: solved)
    route = router.candidates(ids, True)
    expected = (logits + start_bias).argsort(dim=1, descending=True, stable=True)[:, :2]
    assert torch.equal(
        torch.cat((route.primary[:, None], route.challengers), dim=1), expected
    )
    torch.testing.assert_close(route.scores, logits.gather(1, expected))
    assert not route.disagreement.any()
    torch.testing.assert_close(router.last_dispatch_bias, start_bias)
    torch.testing.assert_close(router.bias, solved * 0.1)
    torch.testing.assert_close(
        router.primary_counts, route.primary.bincount(minlength=EXPERTS)
    )
    after = router.candidates(ids, True)
    assert torch.equal(after.primary, (logits + solved * 0.1).argmax(1))


def test_restore_probe_rng_and_center_disabled_controller():
    torch.manual_seed(2)
    router = JointRouter(1.0, False, 10, 0xAB005CEF)
    ids = torch.arange(256) * 187
    router.bias.copy_(torch.linspace(-1, 1, EXPERTS) + 7)
    router.candidates(ids, True)
    state = copy.deepcopy(router.state_dict())
    future = router.candidates(ids, True)
    state["bias"].add_(3)
    state["last_dispatch_bias"].sub_(4)
    resumed = JointRouter(1.0, False, 0, 0xAB005CEF)
    resumed.load_state_dict(state)
    got = resumed.candidates(ids, True)
    assert torch.equal(got.primary, future.primary)
    assert torch.equal(got.challengers, future.challengers)
    torch.testing.assert_close(got.scores, future.scores)
    assert resumed.bias.mean().abs() < 1e-7
    assert resumed.last_dispatch_bias.mean().abs() < 1e-7
    assert torch.equal(resumed.probe_counts, router.probe_counts)
    with pytest.raises(ValueError, match="schema mismatch"):
        JointRouter(1.0, True, 0, 0x32B5E387).load_state_dict(state)


def test_router_only_uniform_probe_excludes_ranked_four_and_replays():
    router = JointRouter(0.0, False, 10, 0xAB005CEF, num_candidates=4)
    logits = torch.arange(EXPERTS).float().repeat(256, 1)
    ranked, *_ = router.select(logits, training=False)
    router.probe_outside_top_four = True
    state = copy.deepcopy(router.state_dict())
    explored, *_ = router.select(logits, training=True)
    assert torch.equal(explored[:, :3], ranked[:, :3])
    assert not (explored[:, -1:] == ranked).any()
    assert explored[:, -1].unique().numel() > 1
    assert torch.equal(router.select(logits, training=False)[0], ranked)
    router.load_state_dict(state)
    assert torch.equal(router.select(logits, training=True)[0], explored)


def test_flat_targets_and_eval_only_bias():
    router = make_nnue(
        moe_eval_only_bias=True,
        moe11_bias_update_rate=0.1,
        moe_balance_strength=0.8,
        moe_balance_max_strength=0.8,
    ).model.router
    logits = torch.randn(256, EXPERTS)
    router.bias.copy_(torch.linspace(-1, 1, EXPERTS))
    for _ in range(2):
        prior = router.bias.clone()
        ids, solved, *_ = router.select(logits, training=True)
        assert not router.last_starting_bias.any()
        baseline = logits.argmax(1).bincount(minlength=EXPERTS) / len(logits)
        torch.testing.assert_close(
            router.last_requested_traffic, 0.2 * baseline + 0.8 * router.rank_target
        )
        torch.testing.assert_close(ids[:, 0], (logits + solved).argmax(1))
        torch.testing.assert_close(router.bias, 0.9 * prior + 0.1 * solved)

    resumed = make_nnue().model.router
    resumed.load_state_dict(router.state_dict())
    assert resumed.eval_only_bias and resumed.balance_max_strength == 0.8
    eval_ids, *_ = resumed.select(logits, training=False)
    torch.testing.assert_close(eval_ids[:, 0], (logits + router.bias).argmax(1))
    torch.testing.assert_close(resumed.bias, router.bias)


def test_persistent_bias_update_rate_is_applied_and_restored(monkeypatch):
    nnue = make_nnue(moe11_bias_decay=0.98, moe11_bias_update_rate=0.05)
    router = nnue.model.router
    with torch.no_grad():
        router.bias.copy_(torch.linspace(-1, 1, EXPERTS))
    starting = router.starting_bias()
    solved = torch.linspace(2, -2, EXPERTS)
    monkeypatch.setattr(router, "batch_bias", lambda logits, record: solved)
    router.select(torch.zeros(8, EXPERTS), training=True)
    torch.testing.assert_close(router.bias, starting.lerp(solved, 0.05))

    resumed = make_nnue().model.router
    resumed.load_state_dict(router.state_dict())
    assert resumed.bias_decay == 0.98
    assert resumed.bias_update_rate == 0.05
    legacy = router.state_dict()
    legacy["_extra_state"].pop("bias_update_rate")
    resumed.load_state_dict(legacy)
    assert resumed.bias_update_rate == 0.1


def test_unbiased_lut_ignores_eval_bias(monkeypatch):
    from model.modules import moe11

    monkeypatch.setattr(moe11, "CONTEXTS", 17)
    router = JointRouter(0.0, True, 11, 0xAB005CEF)
    router.bias[7] = 100
    router.bias[0] = -100
    monkeypatch.setattr(
        router, "raw_logits", lambda ids: torch.zeros(len(ids), EXPERTS)
    )
    assert router.lookup_table(5, unbiased=True).eq(0).all()
    assert router.lookup_table(5).eq(7).all()


@pytest.mark.parametrize("jitter", [0.0, 0.0004])
def test_compile_parity_and_static_tensor_payload(jitter):
    torch.manual_seed(14)
    eager = make_nnue(
        moe11_candidates=4,
        moe11_exploration=0.0,
        moe11_probe_chunk=11,
        moe_balance_jitter=jitter,
        moe_balance_jitter_distribution="gaussian",
    )
    compiled = copy.deepcopy(eager)
    compiled.model = torch.compile(compiled.model, backend="aot_eager")
    compiled.enable_compiled_loss()
    for seed in (3, 4):
        batch = make_batch(seed=seed)
        checkpoint = torch.get_rng_state()
        left = eager.train_step(batch, 0, seed)
        torch.set_rng_state(checkpoint)
        right = compiled.train_step(batch, 0, seed)
        left["loss"].backward()
        right["loss"].backward()
        torch.testing.assert_close(left["loss"], right["loss"])
        for a, b in zip(eager.model.parameters(), compiled.model.parameters()):
            torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=3e-5)
        torch.testing.assert_close(
            eager.model.router.primary_counts, compiled.model.router.primary_counts
        )


def test_aggregate_export_histogram_preserves_network_bytes(capsys):
    model = make_nnue().model.eval()
    model.route_lut = torch.zeros(CONTEXTS, dtype=torch.uint8)
    with torch.no_grad():
        model.layer_stacks.l2.linear.weight[0, 0] = (
            model.quantization.max_hidden_weight[1]
        )
        quiet = NNUEWriter(model)
        assert capsys.readouterr().out == ""
        aggregate = NNUEWriter(model, histogram_mode="aggregate")
    assert aggregate.buf == quiet.buf
    report = capsys.readouterr().out
    assert "bucket 0" not in report
    for name in ("ls_l1", "ls_l2", "ls_output"):
        assert report.count(f"all experts {name}_weight:") == 1
        assert report.count(f"all experts {name}_bias:") == 1
    assert "At quantization bounds: 1 (" in report


def test_128_expert_training_and_validation():
    from model.modules.stack_table import use_checkpoint_stack_table

    nnue = make_nnue(
        moe_experts=128,
        moe11_candidates=4,
        moe11_exploration=0.0,
        ls_shared_factorizer=False,
    )
    router = nnue.model.router
    batch = make_batch(37)
    assert router.rank_target.shape == (128,)
    nnue.train()
    with torch.no_grad():
        router.bias[-1] = 2
    prediction = nnue.predict_batch(batch, 1, update_routes=True)
    assert prediction.route.primary.shape == (37,)
    assert prediction.route.challengers.shape == (37, 3)
    assert router.primary_counts.sum().item() == 37

    nnue.eval()
    with torch.no_grad():
        router.bias[-1] = 2
    outputs = nnue.val_step(batch, 0, 1)
    counts, regret = outputs["routing_traffic"]
    assert counts.shape == (3, 128)
    assert counts[:2, -1].sum().item() == 37
    assert regret.shape == (2, 128)
    assert 0 <= outputs["routing"]["heldout_export_bias_rank_fraction"] <= 1

    rd = NNUEConfig()
    checkpoint = {"state_dict": nnue.state_dict()}
    use_checkpoint_stack_table(rd, checkpoint)
    assert rd.model_config.moe11 and rd.model_config.moe_experts == 128


def test_unfactorized_moe_preserves_initialization_and_non_stack_rates():
    def setup(extra_args):
        config = tyro.cli(
            TrainingConfig,
            args=[
                "training.binpack",
                "--features=Full_Threats+PP_3Wide+K32H3^",
                "--moe",
                "--l1=16",
                "--one-cycle-steps=100",
                *extra_args,
            ],
        ).nnue_config
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            nnue = NNUE(config)
        (optimizer,), _ = nnue.configure_optimizers()
        rates = {
            id(param): tuple(group[key] for key in ("initial_lr", "max_lr", "min_lr"))
            for group in optimizer.param_groups
            for param in group["params"]
        }
        return nnue.model, rates

    control, control_rates = setup(["--lr=0.0004"])
    variant, variant_rates = setup(
        [
            "--lr=0.0008",
            "--no-ls-shared-factorizer",
            "--ft-lr-mult=0.5",
            "--router-lr-mult=0.5",
        ]
    )
    assert control.layer_stacks.l1.factorized_linear is not None
    assert variant.layer_stacks.l1.factorized_linear is None
    control_params = dict(control.named_parameters())
    for name, param in variant.named_parameters():
        old_param = control_params.pop(name)
        torch.testing.assert_close(param, old_param, rtol=0, atol=0)
        multiplier = 2 if name.startswith("layer_stacks.") else 1
        assert variant_rates[id(param)] == tuple(
            rate * multiplier for rate in control_rates[id(old_param)]
        )
    assert set(control_params) == {
        "layer_stacks.l1.factorized_linear.weight",
        "layer_stacks.l1.factorized_linear.bias",
    }
    with torch.no_grad():
        variant.layer_stacks.l1.linear.weight.fill_(100)
        variant.clip_weights(include_input=False)
        torch.testing.assert_close(
            variant.layer_stacks.l1.linear.weight.max(),
            torch.tensor(variant.quantization.max_hidden_weight[0]),
        )


@pytest.mark.parametrize("shared_factorizer", [True, False])
def test_exhaustive_lut_serialization_and_expert_permutation(shared_factorizer):
    torch.manual_seed(99)
    cfg = ModelConfig(L1=16, moe11=True, ls_shared_factorizer=shared_factorizer)
    model = NNUEModel("K32H3^", cfg)
    with torch.no_grad():
        model.router.bias.copy_(torch.linspace(-0.1, 0.1, EXPERTS))
        model.layer_stacks.output.linear.bias.copy_(torch.linspace(-0.1, 0.1, EXPERTS))
        if shared_factorizer:
            model.layer_stacks.l1.factorized_linear.weight.fill_(0.003)
    writer = NNUEWriter(model, description="MOE11")
    restored = NNUEReader(io.BytesIO(writer.buf), "K32H3^", ModelConfig(L1=16)).model
    assert restored.router is None
    verify_moe11_lut(model, restored)
    # A different chunk size and an intentionally modified valid expert ID.
    with torch.no_grad():
        torch.testing.assert_close(restored.route_lut, model.router.lookup_table(4093))
        context = 98765
        saved_id = restored.route_lut[context].clone()
        restored.route_lut[context] = (saved_id + 1) % EXPERTS
        with pytest.raises(ValueError, match="LUT mismatch on 1 .*first context 98765"):
            verify_moe11_lut(model, restored)
        restored.route_lut[context] = saved_id
    assert writer.buf == NNUEWriter(restored, description="MOE11").buf

    batch = make_batch(128)
    args = (*batch[:4], batch[-1], True, True)
    torch.testing.assert_close(restored(*args), model(*args), atol=2e-6, rtol=0)
    order = torch.randperm(EXPERTS)
    for layer in (
        restored.layer_stacks.l1,
        restored.layer_stacks.l2,
        restored.layer_stacks.output,
    ):
        with torch.no_grad():
            for p in (layer.linear.weight, layer.linear.bias):
                view = p.view(EXPERTS, layer.out_features, -1)
                view.copy_(view[order])
    restored.route_lut.copy_(order.argsort()[restored.route_lut.long()].byte())
    shuffled = NNUEReader(io.BytesIO(NNUEWriter(restored).buf), "K32H3^", cfg).model
    torch.testing.assert_close(restored(*args), shuffled(*args), rtol=0, atol=0)
    torch.testing.assert_close(shuffled(*args), model(*args), atol=2e-6, rtol=0)
    old_h3 = bytearray(writer.buf)
    # K32H3-only fixture: substitute the old H3 identity in the header.
    header_hash = int.from_bytes(old_h3[4:8], "little") ^ 0xAB005CEF ^ 0x32B5E387
    old_h3[4:8] = header_hash.to_bytes(4, "little")
    with pytest.raises(ValueError, match="Expected"):
        NNUEReader(io.BytesIO(old_h3), "K32H3^", cfg)


def test_dynamic_ranks_follow_raw_traffic_across_checkpoint_and_validation():
    router = make_nnue(
        moe_experts=128,
        moe_eval_only_bias=True,
        moe_rank_interval=2,
        moe_rank_half_life=1,
        moe11_bias_decay=0.8,
        moe11_bias_update_rate=0.1,
        moe_balance_power=-0.7,
    ).model.router
    initial = router.rank_target.clone()
    logits = torch.zeros(16, 128)
    logits[:, 73] = 1
    router.bias.copy_(torch.linspace(-1, 1, 128))
    bias = router.bias.clone()
    _, solved, *_ = router.select(logits, training=True)
    assert not router.last_starting_bias.any()
    torch.testing.assert_close(router.bias, 0.72 * bias + 0.1 * solved)
    assert torch.equal(router.rank_target, initial)
    baseline = torch.zeros_like(initial)
    baseline[73] = 1
    torch.testing.assert_close(router.raw_traffic_ema, (router.uniform + baseline) / 2)
    state = copy.deepcopy(router.state_dict())
    router.select(logits, training=False)
    assert state["_extra_state"] == router.get_extra_state()
    restored = make_nnue(moe_experts=128).model.router
    restored.load_state_dict(state)
    for r in (router, restored):
        r.select(logits, training=True)
        assert r.rank_target.argmax() == 73
        assert torch.equal(r.rank_target.sort(descending=True).values, initial)
        torch.testing.assert_close(r.raw_traffic_ema, 0.25 * r.uniform + 0.75 * baseline)
    restored.load_state_dict(router.state_dict())
    assert torch.equal(restored.rank_target, router.rank_target)
    logits[:, 4] = 2
    restored.select(logits, training=True)
    assert restored.rank_target.argmax() == 73
    restored.select(logits, training=True)
    assert restored.rank_target.argmax() == 4
