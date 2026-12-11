# Supervised IntentNet

The [current result record](../../experiments/intent_net_supervised/README.md) uses
the fixed item-priority labels and the original Manager input features. Across
three training seeds, test task accuracy is **49.32% +/- 0.33 pp**;
one-step direction accuracy is **65.66% +/- 0.67 pp**.
All three checkpoints reproduce their saved test metrics. Repeating seed 0
training reproduces every model tensor, metric and epoch-history row exactly.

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
The Manager retains its original task meanings: item-specific tasks can target
counters, and its `get_from_counter` can also retrieve ingredients and plates.
Only the IntentNet labels are canonicalized by item. Identical class indices do
not make Manager output probabilities and IntentNet probabilities interchangeable
annotations; the configured intent source determines their meaning.

Each labeled segment includes the successful interaction's time step. These are
weak supervision targets, not independently verified human intentions. Changed
plans, unrecognized floor placements or pickups of soup from the floor, failed
interactions and long gaps remain sources of label ambiguity. Data from the future
is used only to construct targets, never as model input.

After the last recognized event, task labels are `-1` (unknown), excluded from
task loss and metrics. The old code called these tails `wait`, even when a player
was trying to complete an unfinished task. The output vocabulary still includes
`wait` for compatibility, but this dataset supplies no verified wait examples.
The current recordings also contain no counter-to-hand soup pickups, so the
item-priority rules leave `get_from_counter` without positive examples. Counts
for the final run are in
[`dataset_summary.json`](../../experiments/intent_net_supervised/dataset_summary.json).

The label version is `next-successful-interaction-v4-item-priority`. Inputs use
`manager-v3-original-counter-targets-254`: the original Manager's 254 features,
including its original counter targets and masks. Inputs, labels and motion
semantics are versioned separately in manifests and IntentNet checkpoints.
Earlier models trained with soup-only Manager counter targets need retraining;
the existing Manager checkpoints remain compatible with their original rules.
Use a new output directory for training.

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
uv run --package intent-predictor python -m intent_predictor.train_intent --data trajectories --output experiments/intent_net_reproduction --seeds 0 1 2 --split-seed 42 --epochs 100 --patience 15
```

The output directory must be empty. Use a new directory for another run; existing
results are never overwritten. To reuse the exact split, pass
`--split-manifest experiments/intent_net_supervised/splits.json` and a new output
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
uv run --package intent-predictor python -m intent_predictor.evaluate --experiment experiments/intent_net_supervised --data trajectories --seed 0 --split test
```

Optional figures require Matplotlib (the plotting helper is separate from
training and adds no training dependency):

```powershell
python -m intent_predictor.plot_results experiments/intent_net_reproduction
```

## Checks

```powershell
uv run --package intent-predictor python -m unittest discover -s packages/intent_predictor/tests -v
```

Tests cover disjoint/repeatable session splits, repeated seeds, changed data,
malformed trajectories, event-boundary labels, unknown tails, time-aligned
motion targets and classification metrics. Real environment transitions verify
canonical ingredient/plate labels, all 20 counter soup labels and the intentionally
retained Manager counter overlap. Dataset preparation additionally
replays every joint action and checks recorded positions before each step.
Inventory and order states are reconstructed; their original snapshots were
not saved and cannot be independently checked.
