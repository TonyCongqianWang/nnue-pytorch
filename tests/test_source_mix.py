from pathlib import Path

import pytest
import torch

from data_loader import SparseBatchProvider
from data_loader.config import DataloaderIOConfig, DataloaderSkipConfig
from data_loader.sources import SourceMix

FILE = Path(__file__).resolve().parents[1] / ".pgo" / "small.binpack"


def test_nodes_group_files_and_budget():
    mix = SourceMix(
        ["a.binpack", "tree::b.binpack", "c.binpack"],
        {
            "default": {"weights": 3, "filter": {"decided_score": 165}},
            "tree": {"weights": "0.25:0,0.5:3,0.75:1", "has_outcome": False},
        },
        9,
        DataloaderSkipConfig(),
    )
    assert mix.paths == ["a.binpack", "c.binpack", "b.binpack"]
    assert mix.weights(0) == (1, 0)
    assert mix.weights(3) == pytest.approx((2 / 3, 1 / 3))
    assert mix.weights(4) == (0.5, 0.5)
    assert mix.weights(9) == (0.75, 0.25)
    game, tree = mix.native(64, 32768, DataloaderIOConfig(), mix.weights(0))
    assert game.workers + tree.workers == 32
    assert game.window + tree.window == 1 << 20
    assert game.file_count == 2 and game.skip.decided_score == 165
    assert not tree.has_outcome and not tree.skip.wld_filtered
    assert tree.random_reject == 0.25


@pytest.mark.parametrize(
    "settings",
    [
        {"weights": "0:1,0.5:0,1:1"},
        {"weights": "0:1,0:2"},
        {"weights": -1},
        {"weights": 1, "random_reject": 1},
        {"weights": 1, "has_outcome": False, "filter": {"wld_filtered": True}},
    ],
)
def test_bad_sources(settings):
    with pytest.raises(ValueError):
        SourceMix(["a.binpack"], {"default": settings}, 3, DataloaderSkipConfig())


def provider(spec):
    cfg = DataloaderSkipConfig()
    mix = SourceMix([f"{tag}::{FILE}" for tag in spec], spec, 3, cfg)
    return SparseBatchProvider(
        "K32H3",
        mix.paths,
        512,
        num_workers=4,
        config=cfg,
        mix=mix,
        io_config=DataloaderIOConfig(shuffle_buffer_entries=4096),
    )


def test_change_mix_after_filtering():
    dataset = provider(
        {
            "game": {"weights": "0:1,1:0"},
            "tree": {"weights": "0:0,1:1", "has_outcome": False},
        }
    )
    assert not next(dataset)[7].any()
    assert dataset.get_io_stats()[1]["chunks_read"] == 0
    for step in (1, 2):
        dataset.set_step(step)
        for _ in range(20):  # Drain in-flight batches.
            next(dataset)
        batches = [next(dataset) for _ in range(20)]
        ids = torch.cat([b[7] for b in batches])
        outcomes = torch.cat([b[4].flatten() for b in batches])
        assert torch.equal(outcomes == 2, ids == 1)
        if step == 1:
            assert ids.float().mean().item() == pytest.approx(0.5, abs=0.03)
        else:
            assert (ids == 1).all()


def test_restore_step_before_first_read_and_measure_tree_thinning():
    dataset = provider(
        {
            "game": {"weights": "0:1,1:0"},
            "tree": {
                "weights": "0:0,1:1",
                "has_outcome": False,
                "piece_count_filter": False,
            },
        }
    )
    dataset.set_step(2)
    for _ in range(100):
        assert (next(dataset)[7] == 1).all()
    assert dataset.get_io_stats()[0]["chunks_read"] == 0
    _, eligible, random_drop, pc_drop = dataset.source_stats()[1]
    assert eligible >= 40960
    assert random_drop / eligible == pytest.approx(0.25, abs=0.015)
    assert pc_drop == 0
