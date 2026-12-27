import data_loader


def test_relative_counts_and_saturation():
    fens = [
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/ppp5/2n5/8/8/2B5/P4RR1/4K2Q b - - 0 1",
    ]
    batch = data_loader.get_sparse_batch_from_fens(
        "PieceCounts", fens, [0, 0], [1, 1], [0, 0]
    )
    try:
        _, _, white, black, *_ = batch.contents.get_tensors("cpu")
        for rows, counts in [
            (white, [1, 2, 0, 1, 1, 0, 2, 0, 1, 0]),
            (black, [2, 1, 1, 0, 0, 1, 0, 2, 0, 1]),
        ]:
            assert rows[0][rows[0] >= 0].tolist() == list(range(0, 30, 3))
            assert rows[1][rows[1] >= 0].tolist() == [
                3 * i + n for i, n in enumerate(counts)
            ]
    finally:
        data_loader.destroy_sparse_batch(batch)
