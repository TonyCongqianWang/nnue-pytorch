"""K14M9: the data loader and the export order against a reference written from the definition of the
engine's feature indices (src/nnue/features/k14m9.h)."""

import chess
import pytest
import torch

import data_loader
from cross_check_eval import init_random_weights
from ftperm import ft_permute_impl
from model.config import ModelConfig, NNUEConfig
from model.model import NNUEModel
from model.modules.features import K14M9
from model.modules.features.k14m9 import KING_BUCKETS
from model.nnue import NNUE
from model.optimizers.config import OptimizerConfig
from model.quantize import QuantizationConfig, QuantizationManager

FENS = [
    chess.STARTING_FEN,
    # all heavy states, with and without pawns, kings on all wings and ranks
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "2kr3r/ppp2ppp/2n1bn2/8/8/2N1BN2/PPP2PPP/2KR3R b - - 0 1",
    "4k3/8/2n1b3/8/8/2N1B3/8/4K3 w - - 0 1",
    "4k3/pp6/2n1b3/8/8/2N1B3/8/4K3 b - - 0 1",
    "4k3/8/2n1b3/8/8/2N1B3/PP6/6K1 w - - 0 1",
    "8/5k2/2n5/8/3R4/1K6/8/2B5 w - - 0 1",
    "8/5k2/2n5/8/3R4/1K4P1/8/2B5 b - - 0 1",
    "8/2r2k2/2n5/8/8/1K4P1/8/2B5 w - - 0 1",
    "8/2r2k1p/2n5/8/3R4/1K6/8/2B5 w - - 0 1",
    "8/2r2k2/2n5/8/3R4/1K5P/8/2B5 b - - 0 1",
    "8/2r2k2/2n5/8/3R4/1K6/8/2B5 w - - 0 1",
    "8/2q2k2/2n5/8/3R4/1K6/8/2B5 w - - 0 1",
    "8/2q2k2/2n5/8/8/6KP/8/2B5 w - - 0 1",
    "8/3Q1k2/2n5/8/K7/8/7p/2B5 b - - 0 1",
    "8/3Q4/2n4k/8/2r5/K7/8/2B5 b - - 0 1",
    "8/3Q4/2n4k/8/2q5/K7/8/2B5 b - - 0 1",
    "8/8/5K2/8/8/2k5/8/8 w - - 0 1",
    "7K/P7/8/8/8/8/p7/7k w - - 0 1",
]


def _engine_rows(board: chess.Board, us: chess.Color) -> set[int]:
    them = not us
    ksq = board.king(us)
    flip = (0 if us == chess.WHITE else 56) ^ (0 if chess.square_file(ksq) >= 4 else 7)

    def heavy(color):
        if board.pieces(chess.QUEEN, color):
            return 2
        return 1 if board.pieces(chess.ROOK, color) else 0

    def state_names(a, b):
        """Heavy states of both sides, and which of them have pawns if there is no queen. A side with
        less material than the other only counts the pawns of the stronger side."""
        ha, hb = heavy(a), heavy(b)
        if 2 in (ha, hb):
            return ha, hb
        no_pawns = [not board.pieces(chess.PAWN, c) for c in (a, b)]
        if ha == hb:
            return ha, hb, *no_pawns
        return ha, hb, no_pawns[ha < hb]

    F, T = False, True
    pawns = [(F, F), (F, T), (T, F), (T, T)]
    minor = [(2, 0), (2, 1), (2, 2), (0, 2), (1, 2)]
    minor += [(0, 0, *p) for p in pawns] + [(1, 1, *p) for p in pawns]
    minor += [(1, 0, F), (1, 0, T), (0, 1, F), (0, 1, T)]
    rook = [(2, 0), (2, 1), (2, 2), (1, 2)]
    rook += [(1, 1, *p) for p in pawns] + [(1, 0, F), (1, 0, T)]
    pawn_state = 2 * (heavy(us) > 0) + (heavy(them) > 0)

    k = (ksq ^ flip) // 8 * 4 + (ksq ^ flip) % 8 - 4
    bucket = KING_BUCKETS[k]
    in_bucket = k - KING_BUCKETS.index(bucket)
    bucket_start = bucket * 6528 + 576 * KING_BUCKETS.index(bucket)

    rows = set()
    for sq, piece in board.piece_map().items():
        own = piece.color == us
        a, b = (us, them) if own else (them, us)
        match piece.piece_type:
            case chess.KNIGHT:
                plane = (0 if own else 17) + minor.index(state_names(us, them))
            case chess.BISHOP:
                plane = (34 if own else 51) + minor.index(state_names(us, them))
            case chess.ROOK:
                plane = (68 if own else 78) + rook.index(state_names(a, b))
            case chess.QUEEN:
                plane = (88 if own else 91) + heavy(b)
            case chess.PAWN:
                plane = (94 if own else 98) + pawn_state
            case chess.KING:
                if own:
                    continue
                plane = 102 + 9 * in_bucket + 3 * heavy(us) + heavy(them)
        rows.add(bucket_start + 64 * plane + (sq ^ flip))
    return rows


def test_loader_matches_engine_rows():
    # Load the number of each engine row as its weight, which gives the engine row of every input
    feature = K14M9(1)
    feature.load_export_weights(torch.arange(K14M9.NUM_REAL_FEATURES).float()[:, None])
    engine_row = feature.merged_weight()[:, 0].long()

    fens = FENS + [chess.Board(fen).mirror().fen() for fen in FENS]
    n = len(fens)
    batch = data_loader.get_sparse_batch_from_fens(
        K14M9.INPUT_FEATURE_NAME, fens, [0] * n, [1] * n, [0] * n
    )
    try:
        _, _, white, black, *_ = batch.contents.get_tensors("cpu")
        for i, fen in enumerate(fens):
            board = chess.Board(fen)
            for color, indices in ((chess.WHITE, white[i]), (chess.BLACK, black[i])):
                active = indices[indices >= 0]
                assert len(active) == len(board.piece_map()) - 1
                got = set(engine_row[active].tolist())
                assert got == _engine_rows(board, color), (fen, color)
    finally:
        data_loader.destroy_sparse_batch(batch)


def _random_feature() -> K14M9:
    torch.manual_seed(1)
    feature = K14M9(8)
    with torch.no_grad():
        for p in feature.parameters():
            p.uniform_(-0.6, 0.6)
    return feature


def test_virtual_weights_are_shared():
    """The rows of a piece on a square share a virtual row in all king buckets and material states,
    and another one for each material state. King rows have both for each king."""
    feature = _random_feature()
    virtual = feature.virtual_weight.detach().clone()
    pieces_by_state, enemy_king, own_king = (
        feature.virtual_state_weight.detach()
        .clone()
        .split([K14M9.PIECE_ROWS, 9 * 64, 9 * 32])
    )
    with torch.no_grad():
        feature.weight.zero_()
        feature.king_weight.zero_()
    merged = feature.merged_weight()

    pieces = merged[: K14M9.NUM_PIECE_INPUTS].view(14, 102, 64, 8)
    plane = 0
    for virtual_plane, num_states in K14M9.PIECE_PLANES:
        for _ in range(num_states):
            want = (
                virtual[64 * virtual_plane :][:64] + pieces_by_state[64 * plane :][:64]
            )
            assert torch.equal(pieces[:, plane], want.expand(14, -1, -1))
            plane += 1
    assert plane == 102

    kings = merged[K14M9.NUM_PIECE_INPUTS :].view(32, 9, 64, 8)
    for k in range(32):
        for state in range(9):
            own = virtual[10 * 64 + k // 4 * 8 + k % 4 + 4] + own_king[32 * state + k]
            enemy = virtual[11 * 64 :] + enemy_king[64 * state :][:64]
            torch.testing.assert_close(kings[k, state], own + enemy)


def test_clip_coalesce_and_export():
    feature = _random_feature()
    quantization = QuantizationManager(QuantizationConfig())
    low, high = quantization.get_ft_weight_bounds(torch.int8)

    want = feature.merged_weight().detach().clamp(low, high)
    assert not torch.equal(want, feature.merged_weight())
    feature.clip_weights(quantization)
    torch.testing.assert_close(feature.merged_weight(), want, rtol=0, atol=1e-6)

    merged = feature.merged_weight().detach().clone()
    export = feature.get_export_weights()
    feature.coalesce()
    assert not feature.virtual_weight.any()
    assert not feature.virtual_state_weight.any()
    assert torch.equal(feature.merged_weight(), merged)

    loaded = K14M9(8)
    loaded.load_export_weights(export)
    assert torch.equal(loaded.merged_weight(), merged)


def test_ft_permutation_keeps_the_evaluation():
    config = ModelConfig(L1=64)
    torch.manual_seed(3)
    model = NNUEModel("K14M9^", config)
    init_random_weights(model)
    model.input.coalesce()
    model.layer_stacks.coalesce_layer_stacks_inplace()

    n = len(FENS)
    batch = data_loader.get_sparse_batch_from_fens(
        K14M9.INPUT_FEATURE_NAME, FENS, [0] * n, [1] * n, [0] * n, model.ls_keys
    )
    try:
        us, them, white, black, _, _, stacks = batch.contents.get_tensors("cpu")
        with torch.no_grad():
            want = model(us, them, white, black, stacks)
            ft_permute_impl(model, torch.randperm(32).numpy())
            got = model(us, them, white, black, stacks)
        assert want.unique().numel() > 1
        torch.testing.assert_close(got, want)
    finally:
        data_loader.destroy_sparse_batch(batch)


@pytest.mark.parametrize("state_share", [0.0, 0.3, 0.5, 1.0])
def test_learning_rate_does_not_depend_on_the_state_share(state_share):
    """The levels of the factorizer share the FT rate, so an optimizer step changes the merged weight
    by the same amount for all shares."""
    config = NNUEConfig(
        features="K14M9^",
        model_config=ModelConfig(L1=64),
        optimizer_config=OptimizerConfig(
            ft_state_lr_share=state_share,
            ft_weight_decay=0.0,
            virtual_ft_weight_decay=0.0,
        ),
    )
    nnue = NNUE(config=config)
    optimizer = nnue.configure_optimizers()[0][0]
    k14m9 = nnue.model.input.features[-1]
    lr = {id(p): g["lr"] for g in optimizer.param_groups for p in g["params"]}
    ft_lr = lr[id(k14m9.weight)] / config.optimizer_config.ft_bucket_lr_mult
    assert lr[id(k14m9.weight)] == lr[id(k14m9.king_weight)]
    assert lr[id(k14m9.virtual_state_weight)] == pytest.approx(ft_lr * state_share)

    before = k14m9.merged_weight().detach().clone()
    for p in k14m9.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()
    step = (before - k14m9.merged_weight().detach()) / ft_lr

    # Bucketed row, and shared rows of the piece or of both kings
    pieces, kings = step.split([K14M9.NUM_PIECE_INPUTS, K14M9.NUM_KING_INPUTS])
    torch.testing.assert_close(pieces, torch.full_like(pieces, 1.25), rtol=0, atol=2e-3)
    torch.testing.assert_close(kings, torch.full_like(kings, 2.25), rtol=0, atol=2e-3)


def test_state_share_is_checked():
    with pytest.raises(ValueError, match="ft_state_lr_share"):
        OptimizerConfig(ft_state_lr_share=1.5)
