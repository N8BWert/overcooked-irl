# HA2 self-play

Both players share a learned Manager and Worker using global state. This is a
CoGrid adaptation with active-order action masks, without human data or FCP.
The Manager chooses a task every game step; the Worker chooses primitive actions.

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
Use a greedy Manager and sampled Worker, the defaults. `--stochastic` samples the
Manager too; `--deterministic-worker` can stall in narrow passages.

The selected model uses teammate environment revision `ef130aa`: 20 menu1 recipes,
225-step order deadlines, 900-step games. In 40 held-out games it fulfilled 335/608
orders (55.1%), made zero incorrect deliveries, and delivered all 20 recipe types.
Each game delivered at least five orders. Pure mushroom soup is still weak (1/28).
See `checkpoints/ha2-menu20/validation.json` for counts and limitations.

## Train

Use a new output directory. These budgets do not guarantee convergence:

```powershell
.\.venv\Scripts\ha2.exe train --stage worker --menu menu1 --games 8 --steps 400000 --seed 81 --output checkpoints/new_menu20
.\.venv\Scripts\ha2.exe train --stage manager --menu menu1 --games 8 --steps 400000 --seed 88 --entropy-coef 0.02 --order-mask --order-shaping 2 --output checkpoints/new_menu20
.\.venv\Scripts\ha2.exe evaluate --output checkpoints/new_menu20 --episodes 20 --seed 40000
```

The Worker practices subtasks, then remains frozen. The Manager trains from normal
empty-kitchen starts. Budgets count agent transitions: two per game step.
Manager snapshots are saved every 200,000 transitions; evaluate them rather than
assuming the final model is best. `--resume` inherits saved training settings.

`--order-mask` restricts ingredients and deliveries to active orders and reserves
single matching orders when both players hold the same soup. This is domain
knowledge, not learned recipe reasoning. `--order-shaping 2` supplies potential-based
recipe, plate, and serving progress during training; game scores are unchanged.
New checkpoints record the environment definition and reject incompatible changes.
Older checkpoints without a snapshot use the current environment with a warning.

## Code and coplay

- `world.py`: tasks, masks, global observations, and training potential.
- `training.py` / `parallel.py`: shared-policy PPO and independent game processes.
- `run.py` / `evaluation.py`: CLI, viewer, and exact order lifecycle metrics.

For keyboard collection with this frozen agent, run
`.\.venv\Scripts\ha2-coplay.exe collect --participant p001 --episodes 3`.
See [COPLAY.md](COPLAY.md) for controls and replay. The new weights have been tested
in self-play; the collection checks use synthetic input, not human study data.
