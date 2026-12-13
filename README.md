# Overcooked Interactive Robot Learning

## Description

This is a project attempting to utilize human feedback to improve the performance of an agent playing overcooked with a human.

## Developing

This project uses a justfile for organizing commands.  Right now the following commands exist:
* `just init`: Run this once to initialize the project dependencies
* `just format`: Run this once to use ruff to fix the code formatting for the project
* `just run-coop {{layout}} {{menu}}`: Run this to run two-player local overcooked using a specified menu and layout

## Hierarchical self-play

See [HA2 self-play](packages/ha2/README.md) for training and running the learned worker/manager agents.

## Supervised intent prediction

See [Five-step IntentNet](packages/intent_predictor/README.md) for the fixed 17-task plus five-by-four-direction output, grouped data splits, training, and checkpoint evaluation.

##  Running

To run co-op with the baseline ha2 network run:
```sh
uv run ha2-coplay collect --checkpoint ./checkpoints/ha2-menu20
```

To run co-op with the ha2 + fcp network run:
```sh
uv run ha2-coplay collect --checkpoint ./checkpoints/ha2-fcp
```

To run co-op with the ha2 + IntentNet network run:
```sh
uv run ha2-coplay collect --checkpoint ./checkpoints/ha2-intent-both --include-intent
```

To run co-op with the ha2 + IntentNet + fcp network run:
```sh
uv run ha2-coplay collect --checkpoint ./checkpoints/ha2-intent-fcp --include-intent
```
