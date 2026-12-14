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

## Potential heads on a frozen model

Use `--potential-heads` with a trained base model, fake quantization from the first
step and SWA disabled. For each of the upper and lower predictions, the trainer
fits a score-only baseline H to the target using the asymmetric loss. It fits
the stack-specific linear readout P using the same loss on main + detached H + P.
The upper and lower asymmetry weights are 0.9 and 0.1. Both components start at
zero. Only the two P readouts are appended to the base net by
`export_potential.py MODEL.pt BASE.nnue OUTPUT.nnue`.

H uses six coefficients per direction. For x equal to the main score clamped
to ±2048 and divided by 1024, the basis is 1, |x|, x, |x|/d, x/d and x²,
where d = |x| + 64/1024. The default `--potential-baseline-lr-mult` is 10.
The default `--potential-mean-penalty` is 0.01. It multiplies the squared
bucket means of P in trainer units, averaged over both directions and weighted
by the number of positions in each local training batch. Scores round to the
nearest 32 internal units with the end buckets pooled at ±512.

Each validation epoch prints signed means and population standard deviations
in internal score units by bucket. Summary metrics under `potential/` combine
all workers. Larger downside means a more negative lower output.

- `corr_total` measures Pearson correlation of H+ + P+ with −(H− + P−).
- `corr_P` measures P+ versus −P−. `corr_P_within_eval` first subtracts each
  bucket's mean from each readout, then correlates all centered positions.
  Correlation is undefined (NaN) if either side has zero variance.
- At thresholds 64 and 128, `up_only`, `down_only` and `both` count positions
  where only P+, only −P− or both reach the threshold. `expected_both` sums
  (up count × down count) / bucket size across populated buckets, including
  joint events in both marginal counts. More overlap than this conditional
  independence estimate suggests shared volatility in the predictions.
  These counts describe the model's predictions. Establishing actual tail risk
  requires comparing them with subsequent search outcomes.
