# Network training

For reproducible training and engine testing, follow the upstream guides:

- [Run a training workflow locally](https://github.com/vondele/nettest#local-execution).
- [Configure training stages and restarts](https://github.com/vondele/nettest#recipe-description).
- [Select trainer revisions, engines, and datasets](https://github.com/vondele/nettest#external-tools-and-data).
- [Run a workflow in CI](https://github.com/vondele/nettest#execution-in-the-ci-environment).

## Hardware and datasets

GPU training requires at least 16 GB of system RAM and 8 GB of GPU VRAM.
8 GB of VRAM is tight; more gives room for larger batches and networks.

The complete dataset set in the
[threats training recipe](https://github.com/vondele/nettest/blob/master/threats.yaml)
requires 800+ GB of storage, plus space for checkpoints, caches, and outputs.
Training can also use a single small binpack, which requires much less storage
but produces weaker networks. Use fast storage for data loading and allow
additional CPU and memory resources for engine testing.

## Local trainer development

Use `run_docker.sh` to develop and test this checkout. See
[Developing and testing with Docker](development.md) for checks, the training
pipeline test, evaluation cross-checks, and logging.

## Tagged binpacks

Pass a JSON object with one entry per training tag. A path without a prefix
belongs to `default`. Omitting both tags and `--sources` keeps the standard
loader and its ply-based handling of tree rows.

```sh
python train.py game::games.binpack tree::search.binpack \
  --sources='{"game":{"weights":"0.8:94,1:92"},"tree":{"weights":"0.8:6,1:8","has_outcome":false,"random_reject":0.25}}' \
  --source-steps=100000
```

Weights describe **accepted training rows**. Use a constant number or
comma-separated `fraction:weight` nodes with strictly increasing fractions.
Weights are held outside the nodes, linearly interpolated between nodes and
normalized together. Progress is the restored optimizer step divided by
`source_steps - 1`. The default horizon is the number of updates through
`max_epochs`. Set the same explicit horizon in both jobs when splitting
training at a checkpoint.

Each batch draws multinomial counts before filtering. Every tag has its own
size-balanced file reader, shuffle windows and piece-count history. A tag
opens on first use. Decoder threads and shuffle capacity are apportioned by
peak weight with floors of one decoder and 1024 entries per tag. Set
`decoder_weight` to adjust the relative decoder budget for a costly source.

- Game tags inherit the training filters. Override individual settings with
  `"filter":{"decided_score":165}` using the Python dataclass field names.
- `"has_outcome":false` selects score-only training regardless of ply. It
  disables game-specific filters by default. Tree rows undergo 25% random
  rejection, followed by piece-count correction for overrepresented bins.
- `random_reject` is a probability in [0, 1) and overrides random FEN skipping.
  Set `piece_count_filter` to false to bypass material balancing for a tag.

The epoch log compares actual training counts across ranks with the scheduled
mean. Queued batches can delay a change. Validation rows are excluded.
Rank 0 reports cumulative builder time spent fetching each source during
the epoch, summed across threads. Its random and piece-count drop rates
use the same denominator of rows reaching the random filter. These counters
include read-ahead and are published every 4096 eligible rows per decoder.
