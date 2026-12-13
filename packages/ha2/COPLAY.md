# Human-agent coplay

The collector pairs a keyboard player with the frozen HA2 20-recipe menu1 checkpoint.
The selected baseline uses a sampled Manager, sampled Worker, and active-order masks.
Its reported validation uses a frozen agent partner; these sessions are not expert demonstrations.
Collecting data does not train or update either policy.

## Start

From the repository root, install the workspace if needed:

```powershell
uv sync --locked --all-packages
.\.venv\Scripts\ha2-coplay.exe collect --participant p001 --human-player 1 --seed 0 --episodes 3
```

The default checkpoint is `checkpoints/ha2-menu20`; use `--checkpoint`
to select another compatible bundle. The menu1 weights are included in the repository; keep
`worker.zip`, `manager.zip`, and `config.json` together. The bundle records its training environment; use the matching layout, menu, feature version and order deadline. `--human-player 2` swaps roles. The window marks the human as YOU.
For an intent-trained Manager, add `--include-intent`:

```powershell
uv run ha2-coplay collect --checkpoint checkpoints/my-intent-manager --include-intent --participant p001
```

The collector loads `intent_path` and `intent_feed` from that checkpoint's
`config.json`. Replay uses the recorded actions and does not reload the intent
network.
The checkpoint's saved environment must still match the current environment.

| Key | Action |
| --- | --- |
| Space | Start or pause |
| WASD / arrow keys | Move |
| E / Enter | Interact: pick up, place, or deliver |
| Q | Toggle |
| Esc / close window | Save the partial episode and quit |

Each episode starts paused, including the next episode after a completed game.
Losing window focus pauses the game and clears pending inputs. Press Space to
resume. Short taps are buffered until a game step; holding a direction repeats
movement, while holding E does not repeat interaction. Paused time does not
advance the environment. `--tick-ms 200` is the default, approximately five game
steps per second; a 900-step episode takes about three minutes of active play.
The displayed team score counts the shared reward once.

## Saved data

Each session is a unique UTF-8 JSONL file under `trajectories/ha2-coplay/`.
Use `--data-dir` to change the destination. Records are flushed after each write,
and local recordings are ignored by Git. A typical 900-step episode is about 4 MB.
Agent IDs in the data are zero-based; CLI player numbers are one-based.

| Record type | Contents |
| --- | --- |
| `metadata` | Participant code, human/AI IDs, checkpoint configuration and hashes, source hashes, versions, layout/menu/recipe definitions, action and task names, timing and inference settings |
| `reset` | Episode seed and full initial environment snapshot |
| `transition` | Both executed actions, both global Manager observations and task masks before the action, AI task and Worker observation, raw rewards, terminal flags, input timing, and full next-state snapshot |
| `pause` | User/focus pause events and wall-clock timestamps relative to session start |
| `episode_end` | Step count, team return, and stop reason: horizon, terminated, quit, interrupted, or error |

The initial `state` plus each `next_state` form T+1 states for T transitions.
Snapshots contain positions, directions, inventories, grid objects, pot contents,
orders/timers, and environment RNG state. Mid-game exits keep their actual terminal
flags; an aborted episode is identified by its footer, not relabeled as a win or loss.

For human action learning, use `actions[metadata["human_agent"]]` as the label.
`ai_task` belongs only to the AI; human intent/subtask labels are not inferred.
Keep participant/session boundaries when preparing later training and evaluation
splits. Automated checks use `data_source: "automated_smoke_test"` and a separate
checkpoint folder; real collection uses `data_source: "human_coplay"`.

Example inspection:

```python
import json
from pathlib import Path

rows = [json.loads(line) for line in Path("session.jsonl").read_text().splitlines()]
human = rows[0]["human_agent"]
steps = [row for row in rows if row["type"] == "transition"]
human_actions = [row["actions"][human] for row in steps]
human_observations = [row["manager_observations"][human] for row in steps]
```

## Verify or watch a recording

```powershell
$recording = (Get-ChildItem trajectories/ha2-coplay/*.jsonl | Sort-Object LastWriteTime | Select-Object -Last 1).FullName
.\.venv\Scripts\ha2-coplay.exe replay $recording
.\.venv\Scripts\ha2-coplay.exe replay $recording --render --fps 5
.\.venv\Scripts\ha2-coplay.exe replay $recording --video replay.mp4 --fps 5
```

`--video` saves the rendered replay as an MP4 and opens the replay window; `--fps`
sets both the playback and video frame rate.

Replay uses saved joint actions, not new policy samples, and checks rewards,
terminal flags, and complete next states. It does not need HA2 or intent model
weights and does not regenerate or compare recorded observations. Replay requires
compatible environment code and unchanged layout/menu/recipe definitions. A
mismatched state raises an error. An interrupted file can still be verified
through its last complete record; an incomplete final line is reported.
In the replay window, Space pauses and Esc closes.

`coplay.py` handles keyboard input, the window, and CLI. `recording.py` handles the
frozen policy partner, data records, and replay validation. The existing two-human
game and HA2 training code are unchanged by this collector.
