"""K32H3P training indices, packing, and compatibility with ordinary H3 rows."""

import pytest
import torch

import data_loader
from model.modules.features import K32H3P


def positions():
    for top, bottom in [("4k3", "4K3"), ("4k3", "4K2R"), ("4k2q", "4K3")]:
        for white, black in [("8", "8"), ("1N6", "8"), ("8", "2b5"), ("1N6", "2b5")]:
            ranks = [top, "p7", black, "8", "8", white, "P7", bottom]
            sides = int(white != "8") + int(black != "8")
            yield "/".join(ranks) + " w - - 0 1", sides
            yield "/".join(ranks[::-1]).swapcase() + " b - - 0 1", sides


def indices(name, fens):
    n = len(fens)
    batch = data_loader.get_sparse_batch_from_fens(
        name, fens, [0] * n, [1] * n, [0] * n
    )
    try:
        tensors = batch.contents.get_tensors("cpu")
        return torch.stack(tensors[2:4]).clone()
    finally:
        data_loader.destroy_sparse_batch(batch)


def test_pawn_indices():
    fens, counts = zip(*positions(), strict=True)
    original = indices("K32H3", fens)
    split = indices("K32H3P", fens)
    for i, sides in enumerate(counts):
        for before, after in zip(original[:, i], split[:, i], strict=True):
            expected = []
            for row in before[before >= 0].tolist():
                bucket, offset = divmod(row, 768)
                plane, square = divmod(offset, 64)
                block = bucket // 32
                if plane == 1:
                    plane = ((12, 12, 1), (13, 12, 1), (1, 1, 1))[block][sides]
                expected.append(bucket * 896 + plane * 64 + square)
            assert sorted(expected) == sorted(after[after >= 0].tolist())


@pytest.mark.parametrize("hier", [True, False])
def test_export(hier):
    feature = K32H3P(4, hier_factors=hier)
    with torch.no_grad():
        for param in feature.parameters():
            param.uniform_(-0.2, 0.2)
    export = feature.get_export_weights()
    packed = export.view(3, 32, 11, 64, 4)
    rows = feature.merged_weight().view(3, 32, 14, 64, 4)
    for block, plane, slot in [(0, 12, 6), (1, 12, 7), (1, 13, 8)]:
        torch.testing.assert_close(packed[0, :, slot], rows[block, :, plane])
    feature.load_export_weights(export)
    torch.testing.assert_close(feature.get_export_weights(), export)
