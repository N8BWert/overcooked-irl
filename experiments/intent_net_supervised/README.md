# IntentNet supervised learning: fixed protocol and results

Run date: December 11, 2026 (America/New_York). Branch: `intent_net_experiment`.
Training source: `50c04e22c695cacb8d56eef04e68ced322f1d9dd`.

## Frozen definitions

IntentNet uses 17 item-priority labels: four ingredient pickups, plate pickup,
four pot-fill tasks, four pot-soup pickups, delivery, counter placement,
counter soup pickup and wait. Ingredients and plates keep their item-specific
labels when retrieved from counters. Only finished soup retrieved from a
counter is `get_from_counter`; this environment has no portable unfinished soup.

The Manager retains its original task definitions and input features, including
overlapping item-specific and generic counter targets. IntentNet labels and
Manager output semantics are intentionally allowed to differ. Their shared
class indices do not make their distributions interchangeable annotations.

- Label version: `next-successful-interaction-v4-item-priority`.
- Input version: `manager-v3-original-counter-targets-254`.
- Motion: one direction distribution for the immediate next action (`s_t -> a_t`).
- Task prediction: argmax over the 17 task probabilities.

Each segment is labeled by its next recognized successful interaction, including
that interaction's pre-action observation. Unresolved tails are unknown (`-1`),
excluded from task loss and metrics. Failed interactions do not create new
boundaries. The replay also contains 25 floor placements and 5 pickups of soup
from the floor outside the recognized-event rules; these existing cases remain
unchanged. Changing plans can affect the backfilled labels. These targets describe future successful actions, not
independently verified mental intentions. A single observation can also leave
multiple future ingredient or pot choices plausible.

## Data and protocol

The existing 10 human games contain 18,000 player frames: 17,846 labeled frames
and 154 unknown tails. All use `kitchen` / `menu1`. Full files and both players
stay together, with split seed 42. No new recordings were collected.

| Partition | Games | Player frames | Labeled task frames | Unknown |
|---|---:|---:|---:|---:|
| train | 6 | 10800 | 10726 | 74 |
| validation | 2 | 3600 | 3560 | 40 |
| test | 2 | 3600 | 3560 | 40 |

Inputs have 254 features. The network has two shared 128-unit ReLU layers, a
17-class task head and one four-direction motion head. Training uses Adam
(learning rate 0.001, batch size 256), training-only class weights, and task
cross-entropy plus motion cross-entropy with weight 1. Interact, toggle and
no-op actions are excluded from direction accuracy. CPU execution uses one
thread and deterministic PyTorch operations.

Seeds 0, 1 and 2 are independent initializations and batch orders on the same
split. Validation macro-F1 selects checkpoints; patience is 15 and the limit
is 100 epochs. Test metrics do not select epochs or seeds.

## Test results

Task accuracy is **49.32% +/- 0.33 percentage points**.
Supported-class macro-F1 is **0.5422 +/- 0.0091**.
One-step direction accuracy is **65.66% +/- 0.67 percentage points**.
The training-majority baseline reaches **15.11%** task accuracy.

| Seed | Selected epoch | Epochs run | Train accuracy | Validation accuracy | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 5 | 20 | 58.81% | 51.21% | 49.27% | 0.5406 |
| 1 | 8 | 23 | 67.00% | 53.68% | 49.02% | 0.5520 |
| 2 | 10 | 25 | 71.65% | 52.81% | 49.66% | 0.5340 |

Variation is sample SD across three training seeds, not a confidence interval
for new people or games. The fixed test set has two games and was inspected in
earlier experiments; this is not a fresh blind final test. Participant IDs are
unavailable, so the split does not establish unseen-player generalization.

![Learning curves](figures/learning_curves.png)

## Per-class results

Support counts are player frames. F1 is averaged across the three seeds.

| Task | Train support | Validation support | Test support | Mean test F1 |
|---|---:|---:|---:|---:|
| `get_onion` | 1320 | 361 | 349 | 0.336 |
| `get_tomato` | 1241 | 449 | 432 | 0.410 |
| `get_broccoli` | 1027 | 464 | 398 | 0.454 |
| `get_mushroom` | 1268 | 259 | 333 | 0.382 |
| `get_plate` | 687 | 257 | 285 | 0.556 |
| `fill_pot_0` | 1402 | 397 | 538 | 0.628 |
| `fill_pot_1` | 1076 | 521 | 328 | 0.319 |
| `fill_pot_2` | 878 | 324 | 251 | 0.476 |
| `fill_pot_3` | 254 | 0 | 46 | 0.256 |
| `get_soup_pot_0` | 326 | 76 | 145 | 0.848 |
| `get_soup_pot_1` | 248 | 118 | 79 | 0.842 |
| `get_soup_pot_2` | 148 | 62 | 63 | 0.891 |
| `get_soup_pot_3` | 33 | 0 | 6 | 0.744 |
| `deliver` | 538 | 174 | 171 | 0.988 |
| `put_on_counter` | 280 | 98 | 136 | 0.003 |
| `get_from_counter` | 0 | 0 | 0 | Unassessed |
| `wait` | 0 | 0 | 0 | Unassessed |

`get_from_counter` and `wait` have no positive examples. The outputs remain
17-dimensional, but these two classes are unassessed. Macro-F1 averages the
15 supported test classes; all-17-class metrics are also saved. Validation
additionally lacks the two pot-3 classes. `get_soup_pot_3` has only six test
frames, so its score is especially sensitive to the small support.

![Per-class test F1](figures/test_per_class_f1.png)

![Test confusion matrix](figures/test_confusion_matrix.png)

Empty target rows represent absent examples. The confusion matrix pools the
three runs and normalizes each target row.

## Prediction lead time

This descriptive breakdown does not select checkpoints. Zero means the
observation immediately before the successful interaction.

| Steps until event | Test frames | Mean accuracy | Sample SD (percentage points) |
|---|---:|---:|---:|
| 0 | 276 | 57.13% | 0.21 |
| 1-5 | 1326 | 55.38% | 1.17 |
| 6-10 | 1026 | 45.91% | 0.94 |
| 11+ | 932 | 42.13% | 1.02 |

## Verification and reproduction

- Replayed all 9,000 joint steps and validated every recorded pre-action position.
- Verified all inputs exactly match the original Manager replay and all labels
  exactly match the fixed item-priority replay; motion and boundaries are unchanged.
- Passed 29 regression tests and lint checks. Existing Manager/Worker weights
  load successfully under the original task rules.
- Reloaded all three IntentNet checkpoints through the production loader and
  exactly reproduced their test metrics and every saved test prediction.
- Repeated seed 0 training with identical settings: every weight tensor, metric,
  learning-curve row and test prediction matched exactly. This repeat is not
  counted as a fourth independent training seed.

The replay inventory/order states are reconstructed; the recordings do not
contain original snapshots to verify those fields independently. Detailed
inventory-event coverage and reproducibility checks are in
[verification.json](verification.json).

## Artifacts

- [Summary](summary.json), [per-seed scores](results.csv), [configuration](config.json).
- [Data statistics](dataset_summary.json) and [split manifest](splits.json).
- [Per-class scores](per_class_results.csv) and [lead-time scores](lead_time_results.csv).
- Checkpoints: [seed 0](seed_0/intent.pt), [seed 1](seed_1/intent.pt), [seed 2](seed_2/intent.pt).
- Each seed includes full metrics, epoch history and test predictions.
- [Label support figure](figures/label_support.png).
- [Training and evaluation commands](../../packages/intent_predictor/README.md).

This directory replaces the previous result record. Earlier exploratory
comparisons remain in Git history; they are not the current input/label protocol.
