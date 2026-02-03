#!/bin/bash
# Lambda Wiggle Sweep: full grid on d24 at 20B tokens
# 4 eps × 3 omega × 2 phi + 1 baseline = 25 runs (~3.2hrs each, ~80hrs total)
# Each run logs to its own file under logs/sweep/
set -e

cd /home/ubuntu/kag/nanochat

LOGDIR="logs/sweep"
mkdir -p "$LOGDIR"

COMMON="--depth=24 --device-batch-size=32 --window-pattern=L \
  --target-param-data-ratio=20.0 \
  --kag-every=1000 --kag-attn --kag-resid \
  --core-metric-every=4000 --eval-every=500 --sample-every=4000 \
  --save-every=10000"

TORCHRUN=".venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 -m scripts.base_train --"

RUN=0
TOTAL=25

run_one() {
    local NAME=$1; shift
    RUN=$((RUN + 1))
    echo ""
    echo "============================================================"
    echo "RUN ${RUN}/${TOTAL}: ${NAME}  (log: ${LOGDIR}/${NAME}.log)"
    echo "============================================================"
    $TORCHRUN --run="sweep-${NAME}" --model-tag="sweep-${NAME}" $COMMON "$@" \
        > "${LOGDIR}/${NAME}.log" 2>&1
    # Print final stats to main log
    tail -5 "${LOGDIR}/${NAME}.log"
}

# ---- 1. Baseline ----
run_one "baseline" --wiggle-mode=off

# ---- 2-25. Full grid: eps × omega × phi ----
for EPS in 0.005 0.01 0.02 0.03; do
    for OMEGA in 0.001 0.01 0.1; do
        for PHI in 0 0.26; do
            ETAG=$(echo $EPS | tr -d '.')
            WTAG=$(echo $OMEGA | tr -d '.')
            if [ "$PHI" = "0" ]; then
                PNAME="inphase"
            else
                PNAME="wave"
            fi
            run_one "${PNAME}-e${ETAG}-w${WTAG}" \
                --wiggle-mode=always --wiggle-epsilon=$EPS --wiggle-omega=$OMEGA --wiggle-phi=$PHI
        done
    done
done

echo ""
echo "============================================================"
echo "ALL ${TOTAL} RUNS COMPLETE"
echo "============================================================"
