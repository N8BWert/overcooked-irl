# HA2 self-play

Both players share a learned Manager and Worker using global state. This is a
CoGrid adaptation with active-order action masks. The Manager chooses a task every
game step; the Worker chooses primitive actions. Manager training can also use
frozen partners from an FCP checkpoint pool.

Manager task definitions remain unchanged, including overlapping item-specific
and generic counter pickups. IntentNet human labels separately prioritize the
item (ingredients and plates); its `get_from_counter` means counter soup only.
The two sources share 17 indices but intentionally differ in counter semantics.

## Run

From the repository root:

```powershell
uv sync --locked --all-packages
.\.venv\Scripts\ha2.exe evaluate --render --episodes 1 --seed 30000 --fps 5
```

The default bundle is `checkpoints/ha2-menu20` (included weights). Keep `worker.zip`,
`manager.zip`, and `config.json` together. Omit `--render` for headless evaluation.
The Manager and Worker both sample actions by default, including checkpoint
evaluation during training and the intent-conditioned runner. `--stochastic`
remains an explicit alias for the default. Use `--deterministic-manager` only for
a greedy comparison; `--deterministic-worker` can stall in narrow passages.

The default baseline and `ha2-intent-both` bundles are the seed-501 endpoints of
the [sampled baseline / five-step IntentNet comparison](../../experiments/ha2_sampled_20261213/README.md).
Each Manager receives 524,288 additional transitions from the original
200,000-step policy, against a frozen sampled partner. Worker and IntentNet
weights remain fixed. Training and every evaluation use sampled Managers and
Workers, 20 menu1 recipes, 225-step order deadlines and 900-step games.
All six endpoints from seeds 501, 502 and 503 are included under
`checkpoints/ha2-sampled-comparison`; the default seed was fixed before results.
Independent evaluation averages 51.97% completion for baseline and 52.29% for
five-step IntentNet (+0.32 percentage points), with mixed differences across seeds.
See each bundle's `validation.json` and the experiment report for counts.
Those scores use the original frozen partner; running `ha2 evaluate` with two
copies of a learned endpoint is a separate self-play evaluation.

## Train

Use a new output directory. These budgets do not guarantee convergence:

```powershell
.\.venv\Scripts\ha2.exe train --stage worker --menu menu1 --games 8 --steps 400000 --seed 81 --output checkpoints/new_menu20
.\.venv\Scripts\ha2.exe train --stage manager --menu menu1 --games 8 --steps 400000 --seed 88 --entropy-coef 0.02 --order-mask --order-shaping 2 --output checkpoints/new_menu20
.\.venv\Scripts\ha2.exe train --stage manager --menu menu1 --games 8 --steps 400000 --seed 88 --entropy-coef 0.02 --order-mask --order-shaping 2 --output checkpoints/new_menu20 --fcp-pool fcp_training_checkpoints.json
.\.venv\Scripts\ha2.exe evaluate --output checkpoints/new_menu20 --episodes 20 --seed 40000
.\.venv\Scripts\ha2.exe evaluate --output checkpoints/new_menu20 --episodes 20 --seed 40000 --evaluate-checkpoints
```

The Worker practices subtasks, then remains frozen. The Manager trains from normal
empty-kitchen starts. By default, both players use the learning policy. Pass
`--fcp-pool fcp_training_checkpoints.json` to instead train against frozen partners
sampled uniformly from the `HistoryEntry` list; a new partner is selected for each
episode, and each partner uses its paired Worker and Manager checkpoints. Only the
learning Manager's actions contribute PPO samples. Checkpoint paths in the JSON are
resolved relative to the current working directory. Budgets count agent transitions:
two per game step in self-play and one per game step with an FCP partner.
Numbered worker and manager snapshots are saved every 200,000 transitions by
default. Set `--checkpoint-every N` to change the interval (for example,
`--checkpoint-every 50000`). On resume, the interval starts from the loaded
model's current timestep. Evaluate snapshots rather than assuming the final
model is best. Add `--evaluate-checkpoints` to automatically evaluate the
initial, periodic, and final Manager checkpoints using the fixed final Worker.
The same flag on `evaluate` evaluates the checkpoints already saved in that
output directory (including `initial/`, `snapshots/`, and the final Manager);
each report is saved beside its checkpoint. On `train`, it evaluates checkpoints
as they are created. Use `--checkpoint-eval-episodes N` to set the number of
episodes per checkpoint during training, or `--episodes N` when evaluating
existing checkpoints. `--resume` inherits saved training settings.

`--order-mask` restricts ingredients and deliveries to active orders and reserves
single matching orders when both players hold the same soup. This is domain
knowledge, not learned recipe reasoning. `--order-shaping 2` supplies potential-based
recipe, plate, and serving progress during training; game scores are unchanged.
New checkpoints record the environment definition and reject incompatible changes.
Older checkpoints without a snapshot use the current environment with a warning.

## Intent-conditioned FCP manager

IntentNet supplies 17 task probabilities and five groups of four direction
probabilities. With `--intent-feed both`, the Manager input is 254 + 37 = 291
values. The bundled `checkpoints/intentNet/intent.pt` uses this structure;
see [Five-step IntentNet](../intent_predictor/README.md) for training and evaluation.
The retained `ha2-intent-both` Managers also use this input width. Use
`--intent-path` to select the feature network explicitly and override any saved
machine-specific path.

The intent-conditioned runner can train against the same `HistoryEntry` pool:

```powershell
.\.venv\Scripts\ha2-intent.exe train --stage manager --menu menu1 --games 8 --steps 400000 --seed 88 --entropy-coef 0.02 --order-mask --order-shaping 2 --output checkpoints/new_menu20 --intent-source intent --intent-path checkpoints/intentNet/intent.pt --fcp-pool fcp_training_checkpoints.json
```

It also accepts `--agmes` as an alias for `--games`. `--fcp-pool` changes the
opponent policy only. The frozen intent feature network continues to be loaded
from `--intent-source` and its checkpoint path (or inherited from the output
directory's saved config); it is not replaced with the sampled FCP partner's
Manager. The partner pair and player side are sampled for each episode; only
the learner's manager transitions train PPO. Use
`--intent-source ground-truth --intent-baseline PATH` for ground-truth intent
features, or `--intent-source intent --intent-path PATH` for the trained intent
network. The output directory must contain the learner's frozen `worker.zip`,
as in standard Manager training.

## Code and coplay

- `world.py`: tasks, masks, global observations, and training potential.
- `training.py` / `parallel.py`: shared-policy PPO and independent game processes.
- `run.py` / `evaluation.py`: CLI, viewer, and exact order lifecycle metrics.
- `ha2_intent_training.py` / `parallel_intent.py`: intent-conditioned training and parallel games.

For keyboard collection with this frozen agent, run
`.\.venv\Scripts\ha2-coplay.exe collect --participant p001 --episodes 3`.
See [COPLAY.md](COPLAY.md) for controls and replay. The bundled comparison reports
use a frozen agent partner. Collection smoke checks use synthetic input; they do
not replace a human study of the new sampled checkpoints.
