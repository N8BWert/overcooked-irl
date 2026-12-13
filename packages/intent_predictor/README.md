# Five-step IntentNet

IntentNet predicts a partner's task and movement from the current 254-value
Manager observation. Two shared 128-unit ReLU layers feed a 17-class task head
and a 20-logit motion head, reshaped to five distributions over four directions.
The combined intent vector has **37 probabilities: 17 + 5 x 4**.

## Targets

- Motion covers actions `a_t` through `a_{t+4}` from observation `s_t`, in the
  order up, down, left, right at each offset. Five consecutive environment steps
  are retained. Interaction, toggle, waiting and missing trajectory-tail frames
  are masked; they do not shift later movement into an earlier offset.
- The heuristic assigns each task segment its next recognized successful
  interaction, including that interaction's frame. Ingredient and plate pickups
  use item-specific labels even from counters; `get_from_counter` means soup
  retrieved from a counter. Unresolved task tails are masked.
- The Manager retains its original task definitions and observation features.
  Its overlapping counter tasks differ from the item-priority intent labels.
- Future recorded actions provide training targets only. IntentNet inference
  uses the current observation without simulated future states or action history.

## Train and evaluate

From the repository root:

```powershell
uv sync --locked --all-packages
uv run --package intent-predictor python -m intent_predictor.train_intent --data trajectories --output outputs/intent_net_five_step --seeds 0 1 2
uv run --package intent-predictor python -m intent_predictor.evaluate --experiment outputs/intent_net_five_step --data trajectories --seed 0 --split test
uv run --package intent-predictor python -m unittest discover -s packages/intent_predictor/tests -v
```

Use an empty output directory. Whole recordings and repeated layout/menu/seed
groups stay in one partition, including both players. Split seed 42 assigns
60%/20%/20% of independent groups to training, validation and test.
The bundled human recordings are replayed with a fixed 225-step order deadline.

Training uses Adam with learning rate 0.001, batch size 256, training-frequency
task weights, and masked cross-entropy for each motion offset. Validation task
macro-F1 selects the checkpoint, with patience 15 and a maximum of 100 epochs.
The motion horizon is fixed at five throughout training, inference and evaluation.

Each run records its configuration, split manifest, source hashes, checkpoints
and metrics. Motion accuracy is conditional on a cardinal movement at the
corresponding offset; evaluation reports both pooled and per-offset accuracy.
Heuristic task agreement does not establish human-intent accuracy or a
cooperation benefit. Across-seed variability does not measure generalization
to new players.

## Supervised results

The fixed split contains 6/2/2 games (18,000 player frames in total). Across seeds
0, 1 and 2, test results are mean +/- sample SD:

| Predictor | Task accuracy | Five-step motion accuracy |
|---|---:|---:|
| Uniform random (expected) | 5.88% | 25.00% |
| Training-majority class | 15.11% | 32.11% |
| IntentNet | **50.02% +/- 0.74 pp** | **56.22% +/- 0.05 pp** |

Test macro-F1 is **0.555 +/- 0.021** over 15 supported classes.
`get_from_counter` and `wait` have no positive examples. These empirical results
support learning heuristic subtask predictions from human gameplay. The fixed
test set contains only two games and was inspected during label development.

`checkpoints/intentNet/` retains one seed-0 model, `splits.json` with exact game
membership, and `train.json` with settings, all three runs, per-class metrics and
reproduction checks. Seed 0 is the fixed deployment model, not the best test run.
All three checkpoints reproduced their saved metrics; a repeated seed-0 training
run matched every weight, epoch-history row and test prediction exactly.

Evaluate the retained model with:

```powershell
uv run --package intent-predictor python -m intent_predictor.evaluate --experiment checkpoints/intentNet --checkpoint checkpoints/intentNet/intent.pt --data trajectories
```

## HA2 integration

The bundled `checkpoints/intentNet/intent.pt` uses the five-step structure and
current task and observation definitions. Its `train.json` records the grouped
human-data split and supervised metrics. Pass the checkpoint path explicitly:

```text
--intent-source intent --intent-path checkpoints/intentNet/intent.pt
```

The loader checks the five-step horizon, direction order, task labels and input
definition. With both heads, the Manager input has 291 values (254 + 37).
Task-only and motion-only inputs add 17 and 20 values respectively. Checkpoint
weights must match the selected input width.
