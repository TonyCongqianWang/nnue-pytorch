# MOE11

| Repository | Fetched default | Base commit |
| --- | --- | --- |
| nnue-pytorch | `master` | `3f95157e4f2009dcb49facdbcc9e5945142f685e` |
| Stockfish | `master` | `7a41728ab05c68e2d3028813ed0d5e2c027fa9d6` |
| nettest | `main` | `3d0c03966d196f14765a2086899f076ff74d250b` |

The trainer default advanced to `3f95157` after the brief was written. The new
base changes training defaults. The architecture, data transport, loss and
serialization were audited on the fetched versions. Each repository uses a
dedicated `codex/moe11` worktree. The nettest recipe pins the trainer and engine
commits from the TonyCongqianWang forks.

## Architecture and gradient contract

`--moe11` allocates 64 independent parameter slots for the master FC0, FC1,
and readout plus FC0 skip. It uses master's global FC0 factorizer, layer widths
1024/32/32, identical-stack initialization, and clipping and quantization
semantics. Cartesian group factors and remapping are disabled. The loader
returns one side-to-move-relative context ID in the existing dispatch input.
The ID packs two 240-state material tuples, one five-state pawn-wing field, and
one eight-state king field. The material tuples use capped non-king counts,
relative pawn bands and six heavy-material categories. The FP32 router combines
learned field embeddings into a linear term and a ReLU interaction for each
expert. Its parameters use the base AdamW learning rate with zero weight decay.

The feature transformer runs once. The primary and each challenger execute
their own complete stack with the same QAT flags and prepared weight values.
The primary prediction is hard. Challengers run under `no_grad` on detached
FT activations and detached weights. Probe chunks cap transient allocations.
the default is 8,192 rows per chunk and every row is evaluated. CPU fallback
calculates the stacked affine rows and gathers the chosen rows at each layer.
The grouped CUDA kernel is selected by the existing dispatcher when applicable.

All selected experts share one draw of lambda and one set of targets and
sample weights. Each prediction gets its own QP asymmetry
calculation. The master reduction gives `L_main = sum(w * ell_a) / sum(w)`.
The routing loss is the weighted mean of the expected detached task cost under
`softmax((logits + detached_dispatch_bias)[candidates] / T)`. In each example
the derivative on the score of candidate `i` is

```
(w / sum(w)) * p_i * (ell_i - sum_j(p_j * ell_j)) / T
```

`alpha` scales the routing surrogate. A separate z-loss acts on the full row of
raw router logits. For
each position, subtract the mean logit, compute the log-sum-exp, square it,
and subtract the constant `log(64)^2` so a uniform row has zero z-loss.
Centering makes the penalty sensitive to growth in relative logits even when
the router can shift the whole row. The mean z-loss has weight `0.0001` in the
training objective. Setting `alpha=0` switches off the preference
gradient while keeping the z-loss at its configured weight.

`L_main` trains the FT, shared FC0 factorizer and primary expert. The routing
surrogate and z-loss train the router. DDP receives the predictions, live
candidate scores and the z-loss from its wrapped forward. Loss
normalization follows master's per-rank reduction and DDP gradient averaging.

## Dispatch and export

Four detached quantile sweeps solve one bias per training batch, using rank-zero
gather and broadcast for DDP. The EMA-ranked power target uses exponent 0.55.
With smoothed EMA share `e` and power target `q`, the fraction of the gap
from the current batch share to the target is
`0.40 + 0.60 * clamp(1 - (e / q)^2, 0, 1)`. EMA smoothing mixes in 0.01 uniform
traffic. Fresh runs disable both hard span caps with
`--moe11-score-range 0` and `--moe11-bias-span 0`. Hard dispatch and the
candidate probabilities use the same raw logits plus the solved bias. The
persistent inference bias moves 10% toward the solved bias. The bias-corrected
traffic EMA uses decay 0.90 and the global actual primary share. Both biases
are centered, including at restore. Older checkpoints restore the score
transform they were saved with, the historical 4.0 bias span cap, and zero
z-loss when those newer settings are absent.
Real primary and probe counts are kept separately. The optional
`--moe11-dispatch=persistent` ablation uses the pre-update persistent bias
for the primary and candidate probabilities. It still solves the batch and updates
the persistent bias for the next batch.

The controller diagnostic recipe uses `--moe11-balance-source batch`,
`--moe11-bias-decay 0.998`, and `--moe11-soft-bias persistent`. Each solve starts
from 0.998 times the centered persistent bias. It ranks experts by unsmoothed
traffic under that starting bias and uses the same power exponent of 0.55.
The fraction of the gap from batch share `a` to power target `q` is
`0.40 + 0.60 * clamp(1 - a / q, 0, 1)`. The hard primary and challengers use
the solved bias. The routing loss evaluates those candidates with the decayed
pre-solve bias. The stored bias moves 10% from the decayed starting bias toward
the solution. Validation and export use the stored bias, and EMA traffic is
logged as telemetry. The diagnostic recipe uses z-loss weight `0.0002`.

The nettest recipe uses `--moe11-candidates 4`, `--moe11-exploration 0`,
`alpha=1.4` and `T=0.75`. Soft4 probes the next three experts in biased score
order. The trainer's default Soft2 uses one challenger with an optional
uniform probe rate, `alpha=1` and `T=1`. The checkpoint saves the candidate
count, probe seed and step counter,
the routing and feature identities, controller buffers and traffic, and the
optimizer. The trainer saves rank-local torch RNG and lambda jitter for
same-world-size replay.

Validation selects its hard primary using the frozen persistent bias and
runs deterministic challengers for diagnostics. A fixed sample from the
first validation batch is also evaluated under a read-only batch solve and
the frozen bias. This logs the dispatch gap and churn on the same positions.
Model selection uses hard-primary task loss.

Export regenerates all 2,304,000 top-1 IDs from the current router and frozen
bias. Serialization writes the routing schema hash `0x4D4F453B` and one byte
per context, followed by the master FT and 64 dense payloads in expert order.
The global factorizer is coalesced into every expert. Stockfish looks up one
ID and propagates one complete stack. The usual version still encodes the
master dense and FT layout. Stockfish reads the original 192-key payload and
the separately identified 64-key `piececount:queen:manyoffi` control.

Nettest's `threats.yaml` opts into the same logical CUDA device mapping and
`high` matmul policy for training, conversion, FT optimization and checkpoint
crosscheck. LUT export runs on logical `cuda:0` under that policy. The crosscheck
compares every serialized expert ID against the frozen checkpoint router and
fails on any difference. Router scoring itself uses elementwise FP32. Local
end-to-end CPU export and crosscheck matched all 2,304,000 entries.

MOE11 export logs a histogram for each FT segment and one histogram per
dense weight or bias tensor aggregated over all experts. Each histogram
reports the integer range and number of values at the quantization bounds.
Use `--histogram-mode all` for per-expert histograms or `--histogram-mode none`
for quiet export.

K32H3 retains hash `0xAB005CEF` and the native/engine per-perspective rule.
An enemy queen selects block 2. Any rook or queen with no enemy queen selects
block 1. A board without rooks or queens selects block 0. The six-state material
fields are confined to the router.

## Local evidence

- The CPU suite covered the adversarial complete-stack preference, the finite
  difference and autograd derivative, alpha/temperature scaling, isolated FT,
  factorizer and router gradients, full probe coverage, frozen validation
  dispatch, master loss/jitter parity, eager/compiled parity, and serialization.
- The two-rank Gloo fixture checked static-graph DDP, globally replicated
  traffic, optimizer and rank-local jitter replay, and continuation into the
  same next step. The existing two-rank trainer tests also passed.
- The AVX2 Stockfish fixture compared both perspectives' active H3 indices and
  blocks, last-major capture, all promotion piece types, promoted material,
  incremental versus fresh accumulators, exported context and expert IDs, and
  QAT predictions within one engine internal unit. It tested byte-identical
  engine serialization, rejection of the old H3 identity and malformed LUT
  entries, and the 64-stack control. The standard crosscheck processed 1,024
  positions, with mean absolute QAT error 0.40 and maximum 0.94 internal units.
  The Python check compared the LUT against the live router on every context and
  verified output parity under a shared expert permutation.
- CPU PyTorch 2.8 and CPU Inductor were available locally. CUDA kernels,
  single-GPU and NCCL multi-GPU runs, and playing-strength measurements remain
  unverified.

Four 16-step pilots used native local binpacks, full feature/width defaults,
256 positions per batch, two 2,048-position epochs, four unquantized warmup
steps, and 512 validation positions per epoch. They used the same initialization
seed, warmup, AdamW setup, sampling options and validation stream. The local
binpacks were a truncated relabeled Fishpack and one relabeled search-tree
pack. The eight logged alpha-1 batches averaged 75.7% search-tree positions
(range 72.3%–78.9%) for this local input mix. All four runs used
`tree-sample-accept=0.12`, `decided-score=1000` and `decided-accept=0.3`.

| Pilot | Epoch 2 hard train loss | Epoch 2 hard validation loss | Last logged router grad norm |
| --- | ---: | ---: | ---: |
| MOE11, alpha 1 | 0.08033 | 0.03746 | 0.000738 |
| MOE11, alpha 0 with full probes | 0.08050 | 0.03750 | 0 |
| MOE11, persistent-dispatch ablation | 0.08029 | 0.03732 | 0.000775 |
| Handcrafted 64, group factors off | 0.08123 | 0.03781 | — |

The alpha-1 run gave all 64 experts primary traffic by step 4. Over 4,096
positions, the per-expert totals ranged from 15 to 493 primary positions and
27 to 289 challenger positions. At step 16 the mean pair signal was 0.2484
with zero sampled saturation or nonfinite values, the challenger won 45.3%
of comparisons, and mean positive regret was 0.00138. The read-only batch
solve and export bias disagreed on 15.2% of the fixed validation sample at
the end. The weighted losses were 0.030572 under the batch solve and
0.030536 under the frozen bias. Export route churn between validations was
10.2%. The pilot establishes a measurable task-preference signal and broadly
distributed exposure, with substantial traffic skew and a visible dispatch gap.
The persistent-dispatch pilot matched export assignments at the same bias
snapshot throughout training. It exposed 63 experts through step 16 and sent
610 positions to its busiest expert. The difference in exposure supports
retaining the batch-solved default for the planned experiment.

The 1,024-row QAT dense benchmark measured 119.0 ms for the primary and
167.5 ms with the full challenger pass on two CPU threads. Both saved
14,737,408 bytes of unique autograd storage. The challenger retained a 4,096-byte
output tensor in addition to transient forward workspace. This benchmark
isolates dense execution and includes one shared weight preparation in each
measurement.

Nettest's base commit `3d0c039` contains the default-recipe baseline.
The MOE11 branch updates `threats.yaml` and preserves its binpack list,
training schedule and sampling filters.
The local pilot losses support the correctness diagnostics above. A playing
test against the default net is still needed for an Elo comparison.

## Routing logs and artifacts

Each validation prints the actual frozen-route utilization across all ranks,
including separate counts for game and search-tree positions and the lowest
share and expert ID for validation, recent training, and the EMA. Recent primary
exposure is the change in real training counts since the previous validation
or checkpoint restore. The controller's EMA is retained as a separate column
in the final table.

The stage run directory contains four small files. `routing-history.csv`
records one row per validation step with traffic health, pair and regret
signals, and the latest training router gradient, learning rate, and lambda
when available. Soft4 adds best-of-four versus best-of-two regret improvement,
softmax mass on the extra probes, and their score gaps. The sample gap
percentiles come from the first 512 positions of the first validation batch
per rank and are averaged across ranks. `routing-settings.json` records the training configuration
and effective runtime. `final-routing.csv` gives one row per expert with
training primary and probe counts, recent exposure, validation traffic and
weighted positive regret conditional on primary dispatch, persistent bias,
and frozen LUT coverage. `routing-profile.txt` is the MoE10-style table in
validation order, with LUT, validation and recent training shares and the
LUT-weighted material and wing profile. The expert ID is the ID in the
engine network. The trainer prints this profile once. It reuses
validation at the final step, or evaluates up to eight validation batches
per rank for a final sample if needed. Unavailable validation cells are
left blank.

The controller diagnostic also logs the latest training solve's bias span,
RMS, and correction RMS, together with the soft probability of primaries
promoted by that solve. During validation it compares raw, batch-solved, and
frozen routes on a fixed subset of up to 512 positions per rank. It evaluates
all 64 expert losses for each position and reports average rank, regret,
and routed loss, plus the raw score gaps. The sampled positions and their
full batch of routing contexts are saved across same-world-size checkpoint
resumes.

The original nettest branch `codex/moe11` runs a fresh 50-epoch stage, then
resumes its checkpoint with a cumulative limit of 200 epochs. Each stage
has one repetition and uses the full recipe's schedule. It publishes the four small files alongside the net
and appends the step SHA to their published filenames, for example
`routing-history-<step-sha>.csv`. It prints their download links. Attempts that return control to nettest
can publish reports already written even if training is incomplete.

The original 50-epoch diagnostic had nine experts with zero recent training
traffic, zero validation traffic, and zero LUT coverage. Its persistent bias
span was 4.0 by epoch 50. The validation mean pair margin grew from 5.02 at
epoch 10 to 10.65 at epoch 50, and pair saturation grew from 16.3% to 82.1%.
A local stress replay used the downloaded assignments and biases, plus
constructed logits because checkpoint router scores were unavailable. It
reproduced all nine starved experts with the old controller and recovered all
nine with the restored controller and temporary score cap. The subsequent
Soft2 run used z-loss and disabled both hard caps. Validation logs the raw
logit span, persistent bias span, pair saturation, and raw and weighted
z-loss. The Soft4 recipe retains z-loss and both disabled caps.

## Reproduce the checks

Build the loader in the trainer worktree and Stockfish in its own worktree.
Use the same Stockfish SIMD flags when linking the C++ fixture as when
building the engine. For an AVX2 Stockfish build, run from the trainer root.

```sh
cmake -S data_loader/cpp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4

make -C "$STOCKFISH_SRC" -j4 build ARCH=x86-64-avx2
c++ -std=c++17 -O2 -DNDEBUG -DIS_64BIT -DUSE_POPCNT -DUSE_AVX2 \
    -DUSE_SSE41 -DUSE_SSSE3 -DUSE_SSE2 -mavx2 -mbmi -mpopcnt \
    -I "$STOCKFISH_SRC" -c tests/moe11_engine_probe.cpp -o /tmp/moe11-fixture.o
(cd "$STOCKFISH_SRC" && find . -maxdepth 1 -name '*.o' ! -name main.o -print0 | \
    xargs -0 c++ -flto -pthread /tmp/moe11-fixture.o -o /tmp/moe11-engine-probe)
MOE11_ENGINE_PROBE=/tmp/moe11-engine-probe python -m pytest -q tests/test_moe11*.py

python -m scripts.benchmark_moe11 --batch-size 1024 --threads 2
```

The local pilot command used the following options, with paths to the local
game and search-tree binpacks supplied by the caller.

```sh
python -u train.py "$GAME_BINPACK" "$TREE_BINPACK" \
    --validation-datasets .pgo/small.binpack --accelerator cpu --threads 2 \
    --batch-size 256 --epoch-size 2048 --validation-size 512 --max-epochs 2 \
    --shuffle-buffer-entries 16384 --data-loader-threads 1 --data-loader-queue-size 1 \
    --no-pin-memory --init-seed 1 --fake-quant-warmup-steps 4 \
    --tree-sample-accept 0.12 --decided-score 1000 --decided-accept 0.3 \
    --network-save-period 0 --save-last-network False --async-checkpoint-save False \
    --default-root-dir "$MOE11_PILOT_DIR" --moe11
```

Set `--moe11-alpha 0` or `--moe11-dispatch persistent` for the routing ablations.
For the capacity control, substitute `--ls-keys piececount:queen:manyoffi
--ls-factors ''` for `--moe11`.

The nettest plan expands locally. Its GitHub-fetch stages require the pinned
implementation commits to be accessible to the runner.
