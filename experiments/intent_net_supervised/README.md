# IntentNet supervised baseline: results

Run date: December 10, 2026 (America/New_York). Branch: `intent_net_experiment`.
Base: `intent` at `c129909c72c80477c948699ae637a6628149cb62`.
Training implementation: `bb523050855e1fcd9283e9394900ae0865aa39b5`.

## Main finding

The existing human recordings contain learnable signals for the next successful
subtask, but performance is uneven across tasks and the model overfits after a
small number of epochs. These results measure agreement with heuristic targets;
they do not establish human-intent annotation accuracy or improved cooperation.

Across three training seeds on one fixed held-out test split, task accuracy is
**45.91% +/- 1.70 percentage points** and macro-F1 is
**0.503 +/- 0.026**. The training-majority baseline
(always `fill_pot_0`) reaches **15.11%** accuracy and
**0.016** macro-F1.

## Data and evaluation protocol

There are 10 distinct games, each with 900 joint steps and two players: 18,000
player time steps in total. All games use `kitchen` / `menu1`. The task heuristic
labels 17,846 frames; the 154 unresolved tail frames are excluded from task loss
and scoring. There are no verified `wait` examples.

| Partition | Games | Player time steps | Scored task frames | Unknown task frames |
|---|---:|---:|---:|---:|
| train | 6 | 10,800 | 10,726 | 74 |
| validation | 2 | 3,600 | 3,560 | 40 |
| test | 2 | 3,600 | 3,560 | 40 |

The split uses seed 42 and groups entire source files, both players, and any files
sharing a layout/menu/environment seed. It does not randomly split adjacent
frames. Exact membership and SHA-256 hashes are in [splits.json](splits.json).
The two test games are `gameplay-20261202-202222.json` and
`gameplay-20261203-213154.json`. No participant identifiers are available, so this
is a held-out-game evaluation, not an unseen-participant evaluation.

The model uses one 254-feature observation, two 128-unit ReLU layers, a 17-class
task head, and five four-direction motion heads. The objective is task
cross-entropy with training-only inverse-frequency weights (capped at 10 before
normalization), plus motion cross-entropy with coefficient 1. Adam uses learning
rate 0.001 and batch size 256. CPU execution uses one thread and deterministic
PyTorch operations. Training seeds are 0, 1 and 2. Maximum epochs are 100 and
early-stopping patience is 15; validation macro-F1 selects each checkpoint.
Test results do not select a checkpoint, seed or hyperparameter setting.

Primary macro-F1 averages classes present in the evaluated partition: 16 classes
in training/test and 14 in validation. Validation has no `fill_pot_3` or
`get_soup_pot_3` targets, so those classes cannot inform checkpoint selection.
All-17-class macro-F1 is also stored in each run's metrics. The retained `wait`
output is unassessed because its target support is zero.

## Results

All entries below evaluate the selected checkpoint, not the final training epoch.

| Training seed | Selected epoch | Epochs run | Train accuracy | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5 | 20 | 60.50% | 51.38% | 0.566 | 47.08% | 0.517 |
| 1 | 8 | 23 | 68.91% | 53.60% | 0.573 | 46.69% | 0.519 |
| 2 | 10 | 25 | 71.80% | 51.63% | 0.556 | 43.96% | 0.474 |

Test balanced accuracy is **53.44% +/- 1.79 percentage points**. Direction accuracy is
**57.83% +/- 2.19 percentage points**, measured only where a cardinal direction is
executed at offsets 0 through 4. It is not full action-prediction accuracy.
Mean all-17-class test macro-F1 is
**0.474**.

The reported variation is sample standard deviation across three training seeds
on the same two test games, not a confidence interval or variability across data
splits. Frames within a game are correlated. No ensemble or best-test-seed result
is reported.

![Training and validation learning curves](figures/learning_curves.png)

Training scores continue increasing while validation scores plateau or fall.
The selected epochs are 5, 8 and 10, which supports using early stopping and shows
that simply extending this training run is unlikely to resolve generalization.

## Task-level performance

Support counts are player time steps, not distinct task executions. F1 values
are means across training seeds. Full precision/recall/F1 and standard deviations
are in [per_class_results.csv](per_class_results.csv).

| Task | Train support | Validation support | Test support | Mean test F1 |
|---|---:|---:|---:|---:|
| `get_onion` | 1309 | 357 | 346 | 0.311 |
| `get_tomato` | 1219 | 422 | 432 | 0.376 |
| `get_broccoli` | 988 | 464 | 353 | 0.389 |
| `get_mushroom` | 1256 | 253 | 312 | 0.276 |
| `get_plate` | 636 | 240 | 245 | 0.435 |
| `fill_pot_0` | 1402 | 397 | 538 | 0.635 |
| `fill_pot_1` | 1076 | 521 | 328 | 0.336 |
| `fill_pot_2` | 878 | 324 | 251 | 0.514 |
| `fill_pot_3` | 254 | 0 | 46 | 0.303 |
| `get_soup_pot_0` | 326 | 76 | 145 | 0.845 |
| `get_soup_pot_1` | 248 | 118 | 79 | 0.854 |
| `get_soup_pot_2` | 148 | 62 | 63 | 0.852 |
| `get_soup_pot_3` | 33 | 0 | 6 | 0.867 |
| `deliver` | 538 | 174 | 171 | 0.988 |
| `put_on_counter` | 280 | 98 | 136 | 0.010 |
| `get_from_counter` | 135 | 54 | 109 | 0.061 |
| `wait` | 0 | 0 | 0 | Unassessed |

`deliver` is learned well and soup-pickup tasks have high F1. Ingredient choices
and pot choices are frequently confused. Counter interactions are especially
weak. These observations alone cannot distinguish label ambiguity from missing
history, class imbalance or insufficient data. `get_soup_pot_3` has only six
test frames from one successful interaction, so its high mean F1 is fragile.

![Per-class test F1](figures/test_per_class_f1.png)

Error bars are the full mean +/- sample SD across training seeds; they can extend
outside [0, 1]. Individual F1 values remain in [0, 1].

![Test confusion matrix](figures/test_confusion_matrix.png)

The confusion matrix pools the three runs and normalizes each target row.
The empty `wait` row indicates absent targets, not successful wait prediction.

## Prediction lead time

This descriptive breakdown uses saved test predictions and the heuristic's next
successful event. It did not affect training or checkpoint selection. A zero
lead time is the observation immediately before that interaction.

| Steps until target event | Test frames | Mean accuracy | Sample SD (percentage points) |
|---|---:|---:|---:|
| 0 | 276 | 53.99% | 1.31 |
| 1-5 | 1326 | 51.66% | 1.02 |
| 6-10 | 1026 | 43.83% | 1.67 |
| 11+ | 932 | 37.63% | 3.39 |

The label heuristic backfills each successful task to the preceding event.
Across all data, the median target-event lead time is 6 steps, the 95th percentile
is 19 steps and the maximum is 49. Changing plans and unsuccessful interactions
can therefore make some backfilled labels ambiguous.

## Fixes and verification

- Added the missing training CLI options and configurable, reproducible multi-seed runs.
- Separated grouped training, validation and test sets, with hash-checked manifests.
- Kept Joe's successful-interaction rules; masked unresolved tails as unknown
  instead of treating every tail frame as `wait`.
- Aligned motion targets to environment time instead of skipping non-movement actions.
- Made data/manifest text hashes portable across Git CRLF/LF conversion.
- Added training-only class weights, validation-based early stopping, per-class
  metrics, a majority baseline, predictions and checkpoint metadata.
- Validated recording schemas, rejected duplicate episodes, replayed all 9,000
  joint steps and checked every recorded pre-action position. Original inventory
  and order snapshots were not recorded, so those reconstructions cannot be
  independently validated against the recording.
- Passed 12 focused unit tests, Ruff checks, `uv lock --check --offline`, and Git
  whitespace checks. The checks cover grouping/leakage, data changes, malformed
  traces, target boundaries, time alignment and metric calculations.
- Replayed the recordings again, reloaded all three checkpoints, checked metadata,
  and exactly reproduced every saved test metric using LF source files read from
  Git blobs (training read the Windows CRLF checkout). Both manifest line endings
  also pass hash validation. See [verification.json](verification.json).

The run's `config.json` records a dirty working tree because output manifests were
created before provenance was captured. Training source was committed at the hash
above; normalized source hashes are also saved. A portability fix normalizes CRLF/LF
text hashes, and the full experiment was rerun with identical settings. Every
model tensor and metric exactly matched the initial run. This rerun is a
reproducibility check, not another independent experiment or a tuned setting.

## Artifacts and reproduction

- [Aggregate results](summary.json) and [per-seed CSV](results.csv)
- [Data statistics](dataset_summary.json), [configuration](config.json), and
  [split manifest](splits.json)
- [Per-class CSV](per_class_results.csv) and [lead-time CSV](lead_time_results.csv)
- Selected checkpoints: [seed 0](seed_0/intent.pt), [seed 1](seed_1/intent.pt),
  [seed 2](seed_2/intent.pt)
- Each seed directory also contains `metrics.json`, `history.csv` and
  `test_predictions.csv`.
- [Label support figure](figures/label_support.png)
- [Training, evaluation and plotting commands](../../packages/intent_predictor/README.md)

The raw dataset is already tracked on the `intent` branch and totals about
1.88 MiB. These experiment artifacts, including all three checkpoints and figures,
add only about 2.2 MiB, so ordinary Git storage is sufficient for this snapshot.
Use a new output directory when reproducing a run; the trainer refuses to
replace existing results.

## Remaining supervised-learning work

This is a reproducible baseline using the existing data. The most useful next
steps are to review a small sample of counter/ingredient labels and compare a
short observation-history model using validation data. Those are future changes,
not results established here. Any later comparisons must acknowledge that these
test results have already been inspected; repeated use of this same small test
set must not be presented as a fresh final evaluation.
