# Justfile for working with the overcooked-irl project

init:
    uv sync --all-packages
    uvx ruff check --select I --fix

format:
    uvx ruff check --select I --fix

run-coop layout="kitchen" menu="menu1":
    uv run human-cooperation --menu {{menu}} --layout {{layout}}

[arg('n', pattern='^-?\d+$')]
train-ha2-fcp-agent-pool n:
    #!/usr/bin/env/bash

    mkdir -p "ha2/fcp/pool"
    for i in $(seq 1 {{n}}); do
        # Train the Worker
        uv run ha2 train --stage worker \
            --menu menu1 \
            --games 8 \
            --steps 400000 \
            --checkpoint-every 20000 \
            --seed $(( 3 * ${i} )) \
            --output "ha2/fcp/pool/${i}"
        # Train the Manager
        uv run ha2 train --stage manager \
            --menu menu1 \
            --games 8 \
            --steps 400000 \
            --checkpoint-every 20000 \
            --seed $(( 3 * ${i} + 1 )) \
            --entropy-coef 0.02 \
            --order-mask \
            --order-shaping 2 \
            --output "ha2/fcp/pool/${i}"
        # Evaluate all Manager checkpoints
        uv run ha2 evaluate \
            --output "ha2/fcp/pool/${i}" \
            --episodes 20 \
            --seed $(( 3 * ${i} + 2 )) \
            --evaluate-checkpoints
    done

    # Parse the evaluation results and save them to a JSON file
    uv run select-checkpoints \
        --base-dir "ha2/fcp/pool" \
        -n {{n}} \
        --checkpoint-every 20000 \
        --total-updates 400000 \
        --output "fcp_training_checkpoints.json"
    
    # Train the FCP agent worker
    uv run ha2 train --stage worker \
        --menu menu1 \
        --games 8 \
        --steps 400000 \
        --checkpoint-every 20000 \
        --seed $(( 3 * ({{n}} + 1) )) \
        --output "ha2/fcp"
    
    # Train the FCP agent manager
    uv run ha2 train --stage manager \
        --menu menu1 \
        --games 8 \
        --steps 400000 \
        --checkpoint-every 20000 \
        --seed $(( 3 * ({{n}} + 1) + 1 )) \
        --entropy-coef 0.02 \
        --order-mask \
        --order-shaping 2 \
        --output "ha2/fcp" \
        --fcp-pool ./fcp_training_checkpoints.json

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

