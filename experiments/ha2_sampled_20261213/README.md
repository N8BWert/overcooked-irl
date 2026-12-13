# Sampled baseline and five-step IntentNet comparison

This reruns the original paired frozen-partner experiment with sampled decisions
throughout. Only learner A's Manager is updated. Frozen partner B's Manager and
both Workers sample actions during training. A and B also sample during
development validation, test, and final evaluation. Worker and IntentNet weights
are unchanged.

## Fixed protocol

- Conditions: baseline and baseline plus the frozen five-step IntentNet.
- Paired training seeds: 501, 502, and 503; six learned Managers in total.
- Initialization: the original 200,000-step HA2 Manager and its Adam state.
  The Intent arm adds 37 zero-initialized input columns, preserving the initial
  policy. Both arms start again from these initial weights.
- Budget: 524,288 additional A-manager transitions per model, ending at 724,288.
- Frozen B: the original 200,000-step Manager. Frozen Worker: 401,408 steps.
- Environment: kitchen, menu1, 20 recipes, 225-step order deadlines, 900-step games;
  original observations, rewards, action masks, and shaping.
- PPO: 16 games, rollout length 256, batch size 256, four epochs, gamma 0.995,
  entropy coefficient 0.02. Learning rate is 3e-4 for 131,072 additional steps,
  then decreases from 1e-4 to 3e-5. Target KL changes from unset to 0.02 at that
  boundary, matching the original experiment.
- Development: 256 games at each of four checkpoints. Test: 256 games per final
  model. Final evaluation: 512 games per final model. Environment seed lists and
  role pairing are identical to the original protocol and disjoint across splits.
- Checkpoints are fixed by the training budget. Test and final evaluation scores
  do not select models. All six endpoints are published. The default bundles use
  seed 501, chosen before the run.

The shared inference RNG streams retain their original seeds. The legacy
`worker_rng_seed` field now seeds all sampled policy calls in an evaluation game.
Training workers sample B and the primitive actions in child processes; PPO
samples A in the training process. Evaluation runs in separate processes and
checks that the learner's RNG state is unchanged.

## Results and checkpoints

| Evaluation split | Baseline completion | Five-step IntentNet completion | IntentNet minus baseline |
| --- | ---: | ---: | ---: |
| Test, 256 games per model | 52.07% | 52.35% | +0.28 pp |
| Independent evaluation, 512 games per model | 51.97% | 52.29% | +0.32 pp |

Means weight the three training seeds equally. The independent-evaluation
differences for seeds 501, 502 and 503 are +2.11, -1.02 and -0.13 percentage
points: IntentNet is higher in one of three seeds. The small positive mean is
not a consistent improvement across training seeds. The sampled initial policy
scores 47.95% on the same independent evaluation set.

Open [report.html](report.html) for learning curves and endpoint comparisons,
[results.json](results.json) for the numerical summary, and
[endpoint_audit.json](endpoint_audit.json) for independent verification.
The audit covers all 39 evaluation reports (11,776 games). Published bundle
hashes and sampled native coplay/replay checks for all six learned endpoints are
recorded in [native_bundle_checks.json](native_bundle_checks.json).
Confidence intervals resample paired environment seeds with both player roles
kept together. They describe evaluation uncertainty for each fixed model pair;
the three training seeds remain the units for training variability.

All endpoints are under
`checkpoints/ha2-sampled-comparison/{baseline,intent_net_5step}/seed_{501,502,503}`.
Each bundle contains its Manager, the unchanged Worker, a sampled inference
configuration, and validation metadata. `checkpoints/ha2-menu20` and
`checkpoints/ha2-intent-both` are the respective seed-501 defaults.
The fixed original partner is retained under
`checkpoints/ha2-sampled-comparison/frozen-partner`; use it to reproduce the
reported frozen-partner evaluation. Two copies of a learned endpoint constitute
a different self-play evaluation.

For exact score reproduction, use the pinned experiment runtime. The current
application adds ingredient-in-pot and soup-in-dish reward terms that were absent
from the original experiment environment. A full 900-step replay matched the
observations, states, masks and terminal flags between the two runtimes, while
their displayed returns differed by those shaping rewards. This rerun preserves
the original reward definition in both arms; see `integration_checks.json`.

The results concern one starting checkpoint, frozen partner, environment and
training budget. The starting checkpoint was inherited from the earlier model
selection; this rerun does not redo its original pretraining. Historical greedy
reports and human recordings are not relabeled as sampled results.

## Reproduce

Use the repository environment and the versions in
[runtime_environment.json](runtime_environment.json). From the repository root,
prepare a new output folder, then run the checks and experiment:

```powershell
.\.venv\Scripts\python.exe experiments/ha2_sampled_20261213/prepare.py --output ../outputs/new_sampled_comparison
.\.venv\Scripts\python.exe ../outputs/new_sampled_comparison/run_experiment.py check
.\.venv\Scripts\python.exe ../outputs/new_sampled_comparison/run_experiment.py run
.\.venv\Scripts\python.exe experiments/ha2_sampled_20261213/render_report.py --root ../outputs/new_sampled_comparison
.\.venv\Scripts\python.exe experiments/ha2_sampled_20261213/audit_results.py --root ../outputs/new_sampled_comparison
```

The rendering command separates nearby plot labels and adds the numerical result
summary to the HTML report. It does not change the analysis, data, or statistics;
`report_rendering.json` records the presentation changes and hashes.
Git preserves the original bytes, including line endings, for the versioned
artifacts with byte-level hashes.

Preparation extracts the exact historical environment and frozen network inputs
from their recorded Git commits and verifies their hashes. Their original
configuration and old validation files remain archival provenance; the experiment
runner explicitly uses sampled inference independently of those historical fields.
The preflight checks both arms' identical initial sampled action sequences,
sampled Manager/Worker calls, normalized intent features, and unchanged frozen
parameters during disposable training smoke runs.

Do not resume a partially trained model with a fresh RNG stream. The coordinator
can skip fully completed jobs, but partial training requires explicit recovery.
