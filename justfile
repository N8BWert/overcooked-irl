# Justfile for working with the overcooked-irl project

init:
    uv sync --all-packages
    uvx ruff check --select I --fix

format:
    uvx ruff check --select I --fix

run-coop layout="kitchen" menu="menu1":
    uv run human-cooperation --menu {{menu}} --layout {{layout}}

[arg('n', pattern='^-?\d+$')]
train-fcp-agent-pool n:
    #!/usr/bin/env bash

    mkdir -p "fcp-self-play"
    for i in $(seq 1 {{n}}); do
        uv run fcp-self-play --seed $i --out-dir "fcp-self-play/${i}"
    done

collect-boostrap-data out_dir="bootstrap-data":
    uv run collect-boostrap-data --out-dir {{out_dir}}

[arg('n', pattern='^-?\d+$')]
run-fcp-pool-agent-coop n layout="kitchen" menu="menu1":
    uv run play-fcp-checkpoint --layout {{layout}} --menu {{menu}} --agent {{n}}

[arg('n', pattern='^-?\d+$')]
watch-fcp-pool-agent-coop n layout="kitchen" menu="menu1":
    uv run watch-fcp-checkpoint --layout {{layout}} --menu {{menu}} --agent {{n}}

train-fcp-agent:
    uv run fcp-self-play

