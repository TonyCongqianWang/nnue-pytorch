"""The ensemble of layer stacks (--ls-ensemble) and the data that each member sees."""

import copy
import io

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

import model as M
from model.config import LambdaConfig, LossParams, ModelConfig, NNUEConfig
from model.modules.stack_table import table_from_state_dict
from model.nnue import NNUE, bagging_mask, calculate_sf_loss

MEMBERS = 4


NO_JITTER = LambdaConfig(
    start_lambda=0.7, end_lambda=0.7, jitter_lambda_batch=0.0, jitter_lambda_sample=0.0
)


def _config(members=MEMBERS, lambda_config=NO_JITTER, **loss) -> NNUEConfig:
    return NNUEConfig(
        features="Full_Threats+PP_3Wide+K32H3^",
        model_config=ModelConfig(
            L1=64,
            L2=16,
            ls_ensemble=members,
            ls_keys="piececount:queen:pawnhalf:manyoffi",
            ls_factors="piececount+queen:pawnhalf:manyoffi",
            ls_remap_table="3:2,191:190",
        ),
        loss_params=LossParams(lambda_config=lambda_config, **loss),
    )


def _batch(nnue, size=64, seed=0):
    gen = torch.Generator().manual_seed(seed)

    def indices():
        x = torch.randint(0, nnue.model.input.NUM_INPUTS, (size, 32), generator=gen)
        x[:, 28:] = -1
        return x.int()

    us = torch.randint(0, 2, (size, 1), generator=gen).float()
    outcome = torch.randint(0, 3, (size, 1), generator=gen).float() / 2
    score = torch.randn(size, 1, generator=gen) * 300
    stacks = torch.randint(0, 192, (size,), generator=gen)
    return us, 1 - us, indices(), indices(), outcome, score, stacks


def _alone(nnue: NNUE, member: int) -> NNUE:
    """A model without an ensemble that has the weights of one member."""
    single = NNUE(_config(1))
    single.model.input.load_state_dict(nnue.model.input.state_dict())
    single.model.layer_stacks.load_state_dict(
        nnue.model.layer_stacks.members[member].state_dict()
    )
    return single


def test_members_are_initialized_differently():
    members = NNUE(_config()).model.layer_stacks.members
    for name in ("l1", "l2", "output"):
        weights = [getattr(m, name).linear.weight for m in members]
        for i in range(MEMBERS):
            stacks = weights[i].view(members[i].count, -1)
            assert (stacks == stacks[0]).all(), "stacks of a member start equal"
            for j in range(i):
                assert not torch.isclose(weights[i], weights[j]).all(dim=1).any()


@pytest.mark.parametrize("quantize", [False, True])
def test_every_member_trains_as_if_alone(quantize):
    torch.manual_seed(0)
    nnue = NNUE(_config())
    nnue.config.use_fake_act_quantization = quantize
    nnue.config.use_fake_weight_quantization = quantize
    batch = _batch(nnue)
    loss = nnue.compute_loss(batch, 0)
    loss.backward()

    losses, ft_grads = [], []
    for i, member in enumerate(nnue.model.layer_stacks.members):
        single = _alone(nnue, i)
        single.config.use_fake_act_quantization = quantize
        single.config.use_fake_weight_quantization = quantize
        single_loss = single.compute_loss(batch, 0)
        single_loss.backward()
        losses.append(single_loss.detach())
        ft_grads.append(single.model.input.bias.grad)
        for (name, p), (_, q) in zip(
            member.named_parameters(), single.model.layer_stacks.named_parameters()
        ):
            assert torch.allclose(p.grad, q.grad, rtol=1e-4, atol=1e-9), name
    assert torch.allclose(loss, torch.stack(losses).mean())
    assert torch.allclose(
        nnue.model.input.bias.grad,
        torch.stack(ft_grads).mean(dim=0),
        rtol=1e-4,
        atol=1e-9,
    )


def test_net_file_round_trip():
    torch.manual_seed(0)
    nnue = NNUE(_config())
    nnue.model.clip_weights(include_input=True)
    buf = bytes(M.NNUEWriter(nnue.model).buf)

    # The reader finds the size of the ensemble in the file
    config = _config(1).model_config
    config.ls_remap_table = ""
    loaded = M.NNUEReader(io.BytesIO(buf), nnue.config.features, config).model
    assert len(loaded.layer_stacks.members) == MEMBERS
    assert loaded.layer_stacks.raw_count == 192 * MEMBERS
    assert loaded.layer_stacks.count == 190 * MEMBERS
    fallback = loaded.layer_stacks.stack_fallback.tolist()
    assert fallback[3] == 2 and fallback[192 + 3] == 192 + 2
    assert bytes(M.NNUEWriter(loaded).buf) == buf

    batch = _batch(nnue)
    args = (*batch[:4], batch[6])
    with torch.no_grad():
        assert torch.allclose(nnue.model(*args), loaded(*args), atol=1e-6)


def test_single_member_net_is_a_plain_net():
    nnue = NNUE(_config(1))
    assert any(k.startswith("model.layer_stacks.l1.") for k in nnue.state_dict())


def test_checkpoint_tells_ensemble_and_table():
    nnue = NNUE(_config())
    checkpoint = {"state_dict": nnue.state_dict()}
    assert table_from_state_dict(checkpoint["state_dict"]) == "3:2,191:190"
    config = _config(1)
    config.model_config.ls_remap_table = ""
    M.use_checkpoint_stack_table(config, checkpoint)
    assert config.model_config.ls_ensemble == MEMBERS
    NNUE(config).load_state_dict(checkpoint["state_dict"])


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def test_bagging_mask(device):
    nnue = NNUE(_config())
    us, _, white, *_ = _batch(nnue, size=50_000)
    mask = bagging_mask(us, white, MEMBERS, 0.8)
    assert torch.equal(
        bagging_mask(us.to(device), white.to(device), MEMBERS, 0.8).cpu(), mask
    )
    assert mask.shape == (len(us), MEMBERS)
    assert torch.allclose(mask.mean(dim=0), torch.full((MEMBERS,), 0.8), atol=0.01)
    # The members choose independently
    for i in range(MEMBERS):
        for j in range(i):
            assert abs((mask[:, i] * mask[:, j]).mean() - 0.64) < 0.01

    # A position gets the same mask in another batch, in another order and with other padding
    rows = torch.randperm(len(us))[:1000]
    columns = torch.randperm(white.shape[1])
    other = torch.nn.functional.pad(white[rows][:, columns], (0, 7), value=-1)
    assert torch.equal(bagging_mask(us[rows], other, MEMBERS, 0.8), mask[rows])
    # The side to move is part of the position
    flipped = bagging_mask(1 - us, white, MEMBERS, 0.8)
    assert abs((flipped * mask).mean() - 0.64) < 0.01


def test_bagging_mask_is_int32():
    """Triton rejects constants out of the range of the int32 that inductor narrows int64 to."""
    nnue = NNUE(_config())
    us, _, white, *_ = _batch(nnue)
    graph = make_fx(lambda u, w: bagging_mask(u, w, MEMBERS, 0.8), tracing_mode="fake")(
        us, white
    ).graph
    for node in graph.nodes:
        value = node.meta.get("val")
        if isinstance(value, torch.Tensor):
            assert value.dtype != torch.int64, node.format_node()
        for arg in node.args:
            if isinstance(arg, int):
                assert -(2**31) <= arg < 2**31, node.format_node()


def test_compiled_bagging_mask_matches_eager():
    nnue = NNUE(_config())
    us, _, white, *_ = _batch(nnue, size=1000)
    compiled = torch.compile(bagging_mask)(us, white, MEMBERS, 0.8)
    assert torch.equal(compiled, bagging_mask(us, white, MEMBERS, 0.8))


def test_members_learn_only_from_their_positions():
    nnue = NNUE(_config(ls_bagging_fraction=0.8))
    batch = _batch(nnue)
    us, _, white, _, outcome, score, _ = batch
    scorenet = (torch.randn(len(us), MEMBERS) * 300).requires_grad_()
    params = nnue.config.loss_params
    mask = bagging_mask(us, white, MEMBERS, 0.8)
    loss = calculate_sf_loss(scorenet, score, outcome, params, torch.tensor(0.7), mask)
    loss.backward()
    assert torch.equal(scorenet.grad != 0, mask != 0)

    expected = [
        calculate_sf_loss(
            scorenet[seen, i : i + 1],
            score[seen],
            outcome[seen],
            params,
            torch.tensor(0.7),
        )
        for i in range(MEMBERS)
        for seen in [mask[:, i] > 0]
    ]
    assert torch.allclose(loss, torch.stack(expected).mean())

    # Only the training is restricted
    nnue.train()
    train_loss = nnue.compute_loss(batch, 0)
    nnue.eval()
    assert not torch.isclose(train_loss, nnue.compute_loss(batch, 0))
    nnue.config.loss_params.ls_bagging_fraction = 1.0
    nnue.train()
    full_loss = nnue.compute_loss(batch, 0)
    nnue.eval()
    assert torch.equal(full_loss, nnue.compute_loss(batch, 0))


def test_members_have_their_own_lambda_jitter():
    lambdas = LambdaConfig(
        start_lambda=0.7,
        end_lambda=0.7,
        jitter_lambda_batch=0.01,
        jitter_lambda_sample=0.01,
    )
    nnue = NNUE(_config(lambda_config=lambdas))
    nnue.compute_loss(_batch(nnue), 0)
    assert nnue.current_lambda.shape == (64, MEMBERS)
    assert len(nnue.lambda_scheduler.jitter_buffer.unique()) == MEMBERS
    for i in range(MEMBERS):
        for j in range(i):
            assert not (nnue.current_lambda[:, i] == nnue.current_lambda[:, j]).any()

    # The state survives a checkpoint
    other = NNUE(copy.deepcopy(nnue.config))
    other.load_state_dict(nnue.state_dict())
    assert torch.equal(
        other.lambda_scheduler.jitter_buffer, nnue.lambda_scheduler.jitter_buffer
    )


def test_targets_and_weights_depend_on_the_source():
    score = torch.full((6, 1), 150.0)
    result = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 2.0]).view(-1, 1)
    source = torch.tensor([0, 1, 2, 3, 5, 1]).view(-1, 1)
    params = LossParams(
        target_mode="dual_pf",
        out_offset=280.0,
        out_scaling=370.0,
        bt4_out_offset=290.0,
        bt4_out_scaling=380.0,
        ltc_out_offset=0.0,
        ltc_out_scaling=170.0,
        leela96_loss_weight=3.0,
        bt6_game_loss_weight=0.3,
    )
    pf, outcome, weight = M.nnue.compute_target(score, result + 10 * source, params)
    assert torch.equal(outcome, result)
    assert weight.flatten().tolist() == pytest.approx([1.0, 0.3, 1.0, 1.0, 3.0, 1.0])

    def curve(offset, scaling):
        x = torch.tensor(150.0)
        win, loss = ((v - offset) / scaling for v in (x, -x))
        return 0.5 * (1 + win.sigmoid() - loss.sigmoid())

    bt4, bt6, ltc = curve(290.0, 380.0), curve(280.0, 370.0), curve(0.0, 170.0)
    assert torch.allclose(pf.flatten(), torch.stack([bt4, bt6, ltc, bt6, bt4, bt6]))
