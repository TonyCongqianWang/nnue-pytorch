import os
import random
import struct
import subprocess

import chess
import pytest
import torch

import data_loader
from model.config import ModelConfig
from model.model import NNUEModel
from model.modules.features import DEFAULT_FEATURES
from model.modules.moe11 import (
    MATERIAL,
    MATERIAL_STATES,
    WING_STATES,
    relative_pawns,
)
from model.utils.serialize import MATCHED_CONTROL_KEYS, NNUEReader, NNUEWriter

FIXTURES = [
    ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", ""),
    ("4k3/8/8/8/8/Q7/8/4K3 w - - 0 1", ""),
    ("4k3/8/8/8/8/Q7/8/4K3 b - - 0 1", ""),
    ("4k3/8/7q/8/8/8/8/4K3 w - - 0 1", ""),
    ("4k3/8/8/8/8/R7/8/4K3 w - - 0 1", ""),
    ("4k3/8/8/8/8/R7/8/4K3 b - - 0 1", ""),
    ("4k3/8/7r/8/8/8/8/4K3 w - - 0 1", ""),
    ("8/8/8/8/8/3k4/4R3/K7 b - - 0 1", "d3e2"),
    *[("7k/2P5/8/8/8/8/8/K7 w - - 0 1", "c7c8" + piece) for piece in "qrbn"],
    ("4k3/5p2/5r1r/8/P7/2Q4Q/BB5P/4K3 w - - 0 1", ""),
    ("4k3/5p2/5r1r/8/P7/2Q4Q/BB5P/4K3 b - - 0 1", ""),
]


def batch_from_fens(feature, fens, key="moe11"):
    n = len(fens)
    ptr = data_loader.get_sparse_batch_from_fens(
        feature, fens, [0] * n, [30] * n, [0] * n, key
    )
    try:
        return ptr.contents.get_tensors("cpu")
    finally:
        data_loader.destroy_sparse_batch(ptr)


def expected_block(board, color):
    if board.pieces(chess.QUEEN, not color):
        return 2
    return bool(board.queens or board.rooks)


def reference_context(board):
    def classify(color):
        counts = [
            len(board.pieces(piece, color)) for piece in range(chess.PAWN, chess.KING)
        ]
        total = min(sum(counts), 15)
        p, n, b, r, q = counts
        bishops = board.pieces(chess.BISHOP, color)
        bishop_pair = len({sum(divmod(sq, 8)) % 2 for sq in bishops}) == 2
        heavy = 2 * (0 if q else 1 if r else 2) + (n + b + bishop_pair > r + 2 * q)
        wing = 0
        for sq in board.pieces(chess.PAWN, color):
            wing |= 1 << (sq % 8 >= 4)
        return MATERIAL.index((total, relative_pawns(total, p), heavy)), wing

    own, ow = classify(board.turn)
    enemy, ew = classify(not board.turn)
    if ow == ew == 3:
        wing = 0
    elif ow == 3:
        wing = 1
    elif ew == 3:
        wing = 2
    elif ow and ew and ow != ew:
        wing = 3
    else:
        wing = 4
    return (own * MATERIAL_STATES + enemy) * WING_STATES + wing


def king_fixtures():
    for ranks in ((1, 1), (2, 1), (1, 2), (2, 2), (3, 2), (2, 3)):
        for color in (chess.WHITE, chess.BLACK):
            for opposite in (False, True):
                board = chess.Board.empty()
                board.turn = color
                white_rank, black_rank = ranks if color == chess.WHITE else ranks[::-1]
                board.set_piece_at(
                    chess.square(0, white_rank), chess.Piece(chess.KING, True)
                )
                board.set_piece_at(
                    chess.square(7 if opposite else 2, 7 - black_rank),
                    chess.Piece(chess.KING, False),
                )
                yield board.fen()


def corpus():
    cases = [*FIXTURES, *((fen, "") for fen in king_fixtures())]
    rng = random.Random(11)
    for _ in range(10):
        board = chess.Board()
        start = board.fen()
        moves = []
        for _ in range(25):
            legal = list(board.legal_moves)
            if not legal:
                break
            move = rng.choice(legal)
            moves.append(move.uci())
            board.push(move)
        cases.append((start, " ".join(moves)))
    return cases


def test_native_context_and_h3_both_perspectives():
    fens = [f for f, _ in FIXTURES]
    for start, moves in FIXTURES:
        board = chess.Board(start)
        for move in moves.split():
            board.push_uci(move)
            fens.append(board.fen())
    _, _, white, black, _, _, contexts = batch_from_fens("K32H3", fens)
    for fen, w, b, context in zip(fens, white, black, contexts):
        board = chess.Board(fen)
        assert context == reference_context(board)
        for ids, color in ((w, chess.WHITE), (b, chess.BLACK)):
            assert set((ids[ids >= 0] // (32 * 768)).tolist()) == {
                expected_block(board, color)
            }


def test_native_routing_ignores_king_squares_for_both_sides():
    fens = list(king_fixtures())
    ids = batch_from_fens("K32H3", fens)[-1]
    assert ids.unique().tolist() == [reference_context(chess.Board(fens[0]))]


def test_native_routing_retains_pawn_wing():
    fens = [
        "4k3/p7/8/8/8/8/P7/4K3 w - - 0 1",
        "4k3/7p/8/8/8/8/P7/4K3 w - - 0 1",
    ]
    ids = batch_from_fens("K32H3", fens)[-1]
    assert ids.tolist() == [reference_context(chess.Board(fen)) for fen in fens]
    assert (ids // WING_STATES).unique().numel() == 1
    assert (ids % WING_STATES).tolist() == [4, 3]


@pytest.mark.parametrize("num_experts", [64, 128])
@pytest.mark.skipif(
    not os.getenv("MOE11_ENGINE_PROBE"),
    reason="Set MOE11_ENGINE_PROBE to a linked fixture",
)
@torch.no_grad()
def test_engine_h3_incremental_qat_shared_id_and_roundtrip(tmp_path, num_experts):
    probe = os.environ["MOE11_ENGINE_PROBE"]
    torch.manual_seed(11)
    config = ModelConfig(moe11=True, moe_experts=num_experts)
    model = NNUEModel(DEFAULT_FEATURES, config).eval()
    stacks = model.layer_stacks
    # Distinct expert biases and readout rows make both a wrong expert and a
    # split route observable. Set one shared FC0 factor before the export.
    for layer in (stacks.l1, stacks.l2, stacks.output):
        layer.linear.bias.add_(0.03 * torch.randn_like(layer.linear.bias))
        layer.linear.weight.add_(0.003 * torch.randn_like(layer.linear.weight))
    stacks.l1.factorized_linear.weight.normal_(0, 0.002)
    if num_experts == 128:
        # Exercise high expert IDs even in a small fixture.
        model.router.bias[-1] = 2
    model.clip_weights(include_input=True)
    net = tmp_path / "moe11.nnue"
    original = NNUEWriter(model, description="MOE11 parity fixture").buf
    net.write_bytes(original)
    saved = tmp_path / "engine-roundtrip.nnue"
    proc = subprocess.run(
        [probe, str(net), str(saved)],
        input="".join(f"{f}\n{m}\n" for f, m in corpus()),
        text=True,
        capture_output=True,
        check=True,
    )
    assert saved.read_bytes() == original
    positions = []
    observed = []
    for line in proc.stdout.splitlines():
        if line.startswith("POS "):
            head, white, black, fen = line.split(" | ")
            positions.append(fen)
            observed.append(
                (
                    list(map(int, head.split()[1:])),
                    list(map(int, white.split())),
                    list(map(int, black.split())),
                )
            )

    k32 = batch_from_fens("K32H3", positions)
    batch = batch_from_fens(model.input_feature_name, positions)
    ids = batch[-1]
    for ((context, _, _), w, b), fen, wi, bi, cid in zip(
        observed, positions, k32[2], k32[3], ids
    ):
        assert context == int(cid) == reference_context(chess.Board(fen))
        for engine, native, color in ((w, wi, chess.WHITE), (b, bi, chess.BLACK)):
            assert engine[0] == expected_block(chess.Board(fen), color)
            # The engine coalesces own/opponent king planes at export.
            index = sorted(
                (idx // 768) * 704 + min(idx % 768 // 64, 10) * 64 + idx % 64
                for idx in native.tolist()
                if idx >= 0
            )
            assert index == sorted(engine[1:]), fen
    with net.open("rb") as f:
        reader = NNUEReader(f, DEFAULT_FEATURES, ModelConfig()).model
    assert reader.layer_stacks.count == num_experts
    expected_ids = reader.route_lut[ids].long()
    if num_experts == 128:
        assert expected_ids.max().item() == 127
    assert expected_ids.tolist() == [route[1] for route, _, _ in observed]
    assert torch.equal(expected_ids, model.router.inference_ids(ids))
    scale = model.quantization.nnue2score
    model_output = (model(*batch[:4], ids) * scale).round().to(torch.int32).flatten()
    reader_output = (reader(*batch[:4], ids) * scale).round().to(torch.int32).flatten()
    torch.testing.assert_close(model_output, reader_output, rtol=0, atol=0)
    engine_output = torch.tensor(
        [route[2] for route, _, _ in observed], dtype=torch.int32
    )
    torch.testing.assert_close(model_output, engine_output, rtol=0, atol=1)

    if num_experts == 64:
        control = tmp_path / "control.nnue"
        model.ls_keys = MATCHED_CONTROL_KEYS
        model.router = None
        control.write_bytes(NNUEWriter(model).buf)
        sample = [start for start, _ in FIXTURES]
        control_batch = batch_from_fens(
            model.input_feature_name, sample, MATCHED_CONTROL_KEYS
        )
        proc = subprocess.run(
            [probe, str(control)],
            input="".join(f"{fen}\n\n" for fen in sample),
            text=True,
            capture_output=True,
            check=True,
        )
        output = [
            list(map(int, line.split(" | ")[0].split()[1:]))
            for line in proc.stdout.splitlines()
        ]
        assert [bucket for _, bucket, _ in output] == control_batch[-1].tolist()
        torch.testing.assert_close(
            (model(*control_batch[:4], control_batch[-1]) * scale)
            .round()
            .int()
            .flatten(),
            torch.tensor([value for _, _, value in output], dtype=torch.int32),
            atol=1,
            rtol=0,
        )

    # Check the engine rejects the old H3 identity even with an otherwise
    # current-format payload, and refuses out-of-range LUT entries.
    header_hash = struct.unpack_from("<I", original, 4)[0]
    struct.pack_into("<I", original, 4, header_hash ^ 0xAB005CEF ^ 0x32B5E387)
    net.write_bytes(original)
    assert (
        subprocess.run([probe, str(net)], capture_output=True, check=False).returncode
        == 3
    )
    struct.pack_into("<I", original, 4, header_hash)
    lut_offset = 24 + struct.unpack_from("<I", original, 8)[0]
    original[lut_offset] = num_experts
    net.write_bytes(original)
    assert (
        subprocess.run([probe, str(net)], capture_output=True, check=False).returncode
        == 3
    )
