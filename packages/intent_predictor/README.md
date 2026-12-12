# Supervised IntentNet

Frozen course-project result: **49.32% +/- 0.33 pp subtask accuracy** and
**65.66% +/- 0.67 pp next-direction accuracy** across training seeds 0, 1, 2.
Training-majority baselines score 15.11% and 32.11%; uniform random expectations
are 5.88% (17 tasks) and 25% (4 directions). Test macro-F1 is **0.542 +/- 0.009**
over the 15 classes with positive support. See the
[result record](../../experiments/intent_net_supervised/results.json) for every
seed, per-class support/precision/recall/F1, and verification results.

## Fixed model and labels

- Input: the original Manager's current 254-dimensional observation, no history.
- Model: two shared 128-unit ReLU layers, 17 task logits and 4 direction logits.
  Inference returns probabilities; the combined partner-intent vector has 21 values.
- Tasks: four ingredient pickups, plate pickup, four pot-filling tasks, four soup
  pickups, delivery, counter placement, counter retrieval, and waiting.
- The heuristic labels each segment with its next recognized successful interaction,
  including that interaction's frame. Ingredient/plate pickups use the item-specific
  label even from counters; `get_from_counter` means soup retrieved from a counter.
- The Manager keeps its original overlapping pickup definitions and input features.
  Matching class indices do not make Manager and IntentNet probabilities equivalent.
- Unknown tails are masked (`-1`). `wait` and `get_from_counter` remain output classes
  but have no positive examples in this dataset.
- Motion predicts the immediate action from the current state (`s_t -> a_t`, offset 0).
  Non-cardinal actions are masked, so direction accuracy is conditional on moving.
  Only one-step checkpoints are supported.

## Training and evaluation

The existing ten 900-step games yield 18,000 player-state samples, 17,846 with task
labels. Whole recordings and repeated layout/menu/seed groups stay together; both
players share a partition. Split seed 42 gives 6/2/2 train/validation/test games.
The test set has 3,560 task labels and 2,850 movement labels.

Training uses Adam, learning rate 0.001, batch size 256, and inverse-frequency
task weights fitted on training data (capped before normalization). The loss adds
weighted task cross-entropy and unweighted movement cross-entropy. Early stopping
uses validation macro-F1 with patience 15 and a maximum of 100 epochs. Each seed
restores its best validation epoch before test evaluation.

The committed bundle contains only `config.json`, `splits.json`, `results.json`,
and `seed_0/intent.pt` (207 KiB). Seed 0 is the fixed default, not a test-selected
winner: its task/direction scores are 49.27%/65.02%. Other seeds' scores remain in
the result record; full logs, predictions and extra checkpoints are local outputs.

From the repository root with Python 3.12 and the locked dependencies:

```powershell
uv sync --locked --all-packages
uv run --package intent-predictor python -m intent_predictor.evaluate --experiment experiments/intent_net_supervised --data trajectories --seed 0 --split test
uv run --package intent-predictor python -m intent_predictor.train_intent --data trajectories --output outputs/intent_net_reproduction --split-manifest experiments/intent_net_supervised/splits.json --seeds 0 1 2 --epochs 100 --patience 15
uv run --package intent-predictor python -m unittest discover -s packages/intent_predictor/tests -v
```

Use an empty output directory. Training writes full diagnostic artifacts locally;
the compact committed result was extracted from the verified final run. Hashes
normalize Git CRLF/LF differences while rejecting substantive data changes.
All three final checkpoints reproduced their saved test metrics and predictions;
repeating seed 0 on the same CPU setup reproduced every trained tensor exactly.
The checkpoint/config preserve the original training commit and source hashes.

## Interpretation

The model learns predictive signals above simple baselines, but agreement with
heuristic labels is not verified human-intent accuracy or evidence of better
cooperation. Floor placements and soup pickups from the floor create no heuristic
boundary; changed plans can also make the next-event target ambiguous.
Delivery is strong (mean F1 0.988), while counter placement is weak (0.003).
The two zero-support classes are untested. Only two games form the test set,
which was inspected during label development. Across-seed SD measures optimization
variability, not generalization to new players; participant IDs are unavailable.
Manager/FCP training and human co-play evaluation are separate experiments.
