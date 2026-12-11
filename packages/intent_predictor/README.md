# Supervised IntentNet

A [matched three-seed comparison](../../experiments/intent_rule_comparison/comparison.json)
now evaluates the original and item-priority rules with one-step motion in both.
Test task accuracy is **45.35% +/- 1.20 pp** for the original rules and
**49.86% +/- 0.20 pp** for item priority (mean and sample SD across seeds 0/1/2).
On the same 3,451 test frames whose labels did not change, accuracy is 46.58%
versus 49.69%. The fixed test set contains two games; these SDs describe training
variability, not population uncertainty. Each rule also uses its corresponding
Manager input features, so this comparison evaluates the complete rule change.

Both variants retain all three checkpoints, configurations, split manifests and
per-seed metrics under `experiments/intent_rule_comparison/{original,item_priority}`.
The original run uses source commit `cce7d16`; item priority uses `685f198`.
Both use the command settings below with split seed 42 and fresh output directories.
Full training logs and prediction exports remain in the local experiment run.
The older [experiment results](../../experiments/intent_net_supervised/README.md)
are historical and predate these one-step comparisons.

This package trains and evaluates Joe's single-frame intent predictor on the
existing two-human gameplay recordings. It does not train a cooperative RL agent
or test whether intent information improves cooperation.

## Targets and scope

The input is a 254-dimensional structured manager observation before the current
action. The default network has two 128-unit ReLU layers and separate task and
motion heads. Motion has one four-direction output; the combined intent vector
has 21 values (17 task probabilities and 4 direction probabilities). No observation
history is used. The class order remains the
17-task vocabulary of this project's CoGrid adaptation of HA2.

The task heuristic assigns the next recognized successful subtask, using
inventory changes and the interaction location. Pickup labels prioritize the
item: ingredients use `get_onion`, `get_tomato`, `get_broccoli` or `get_mushroom`,
and plates use `get_plate`, including pickups from counters. `get_from_counter`
only means picking up a finished soup from a counter. This environment has no
portable unfinished soup; partially filled pots are not counter objects.
These meanings also define the Manager's task targets, so a counter pickup
cannot satisfy both an item-specific task and `get_from_counter`. Each segment
includes the successful interaction's time step. These are weak supervision
targets, not independently verified human intentions. Changed plans, failed interactions and long gaps remain sources of
label ambiguity. Data from the future is used only to construct targets, never
as model input.

After the last recognized event, task labels are `-1` (unknown), excluded from
task loss and metrics. The old code called these tails `wait`, even when a player
was trying to complete an unfinished task. The output vocabulary still includes
`wait` for compatibility, but this dataset supplies no verified wait examples.
The current recordings also contain no counter-to-hand soup pickups, so the
item-priority rules leave `get_from_counter` without positive examples. Counts
before and after the change are in
[`intent_label_frequency.json`](../../experiments/intent_label_frequency.json).

The label version is `next-successful-interaction-v4-item-priority`. Recompute
observations as well as labels: Manager target distances and masks also changed.
Old split manifests, IntentNet weights and Manager checkpoints must not be used
as current-rule models just because their dimensions match; loading checks reject
incompatible task definitions. Use a new output directory for training.

Motion predicts the **next action from the current observation** (`s_t -> a_t`),
which is environment offset **0** in the recorded trace. It does not skip the
immediate action to predict `a_{t+1}`. Interact, toggle, no-op and out-of-episode targets
are masked with `-1`; they are not skipped to find later movements. Motion
accuracy is conditional on a direction being executed, not full action accuracy.
Only one-step models are supported. Checkpoints with a different horizon must
be retrained; their motion weights are not truncated or silently reinterpreted.

## Reproduce an experiment

From the repository root, using Python 3.12 and the locked workspace dependencies:

```powershell
uv sync --locked --all-packages
uv run --package intent-predictor python -m intent_predictor.train_intent --data trajectories --output experiments/intent_net_item_priority --seeds 0 1 2 --split-seed 42 --epochs 100 --patience 15
```

The output directory must be empty. Use a new directory for another run; existing
results are never overwritten. To reuse the exact split, pass
`--split-manifest experiments/intent_net_item_priority/splits.json` and a new output
directory. The manifest checks source hashes, label versions and membership.
Text hashes normalize CRLF to LF so Git line-ending conversion does not invalidate
the dataset or checkpoint manifest; substantive content changes still fail checks.

Files are session groups; both players and all episodes in one file stay
together. Files sharing an environment layout/menu/seed are also grouped. The
default 60/20/20 split gives six training, two validation and two test episodes
for the current ten-file dataset. The split seed is separate from training seeds.
It does not establish generalization to unseen people, since participant IDs are
unavailable, or to new layouts/menus.

Class weights are fitted on training labels only. The objective is weighted task
cross-entropy plus motion cross-entropy (`--motion-weight 1` by default). Adam
uses learning rate 0.001 and batch size 256. Model selection and early stopping
use validation macro-F1; test evaluation happens only after the best state is
restored. All requested seeds are reported; test scores do not select a seed.

Primary macro-F1 averages classes with positive target support in the evaluated
partition. The report also includes all-17-class macro-F1, per-class support,
precision, recall, F1, balanced accuracy and the full confusion matrix. This
prevents absent classes, including `wait` and `get_from_counter`, from being
presented as tested.
The majority-class baseline is fitted using training labels only.

## Saved artifacts

- `config.json`: all options, Python/dependency versions, source hashes and Git state.
- `splits.json`: data hashes and exact train/validation/test membership.
- `dataset_summary.json`: support, successful events, unknown tails and replay limitations.
- `summary.json`, `results.csv`: every seed and mean/sample SD on the fixed split.
- `seed_N/intent.pt`: selected model, class mapping, target versions and split hash.
- `seed_N/metrics.json`: aggregate and per-episode test metrics.
- `seed_N/history.csv`: training and validation curves for every epoch.
- `seed_N/test_predictions.csv`: source episode, player, step, target and prediction.

Across-seed standard deviation measures optimization variability on one split.
It is not a confidence interval for a new human population. Adjacent frames and
the two players in one episode are correlated; the number of independent games
is much smaller than the number of labeled frames.

Reload a saved checkpoint and evaluate without training:

```powershell
uv run --package intent-predictor python -m intent_predictor.evaluate --experiment experiments/intent_rule_comparison/item_priority --data trajectories --seed 0 --split test
```

Optional figures require Matplotlib (the plotting helper is separate from
training and adds no training dependency):

```powershell
python -m intent_predictor.plot_results experiments/intent_net_item_priority
```

## Checks

```powershell
uv run --package intent-predictor python -m unittest discover -s packages/intent_predictor/tests -v
```

Tests cover disjoint/repeatable session splits, repeated seeds, changed data,
malformed trajectories, event-boundary labels, unknown tails, time-aligned
motion targets and classification metrics. Real environment transitions verify
that ingredient/plate pickups and all 20 counter soups have one matching Manager
task and heuristic label. Dataset preparation additionally
replays every joint action and checks recorded positions before each step.
Inventory and order states are reconstructed; their original snapshots were
not saved and cannot be independently checked.
