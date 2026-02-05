#!/bin/bash
# Wiggle V2 Sweep: Exploring larger epsilons and decay schedules
# Based on findings: in-phase (phi=0) works better, larger epsilon showed promise
#
# Experimental axes:
# 1. Larger epsilon: 0.02, 0.05, 0.1, 0.2 (vs current max 0.01)
# 2. Epsilon decay: start high, decay to low (like LR warmdown)
# 3. Omega variations at high epsilon
#
# Total: 1 baseline + 14 wiggle variants = 15 runs (~3.3hrs each, ~50hrs total)
set -e

cd /home/ubuntu/kag/nanochat

LOGDIR="logs/wiggle_v2_sweep"
mkdir -p "$LOGDIR"

# Common settings: d24, 20B tokens (same as v1 for comparison)
COMMON="--depth=24 --device-batch-size=32 --window-pattern=L \
  --target-param-data-ratio=20.0 \
  --kag-every=1000 --kag-attn --kag-resid \
  --core-metric-every=4000 --eval-every=500 --sample-every=4000 \
  --save-every=10000"

TORCHRUN=".venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 -m scripts.base_train --"

RUN=0
TOTAL=15

run_one() {
    local NAME=$1; shift
    RUN=$((RUN + 1))
    echo ""
    echo "============================================================"
    echo "RUN ${RUN}/${TOTAL}: ${NAME}  (log: ${LOGDIR}/${NAME}.log)"
    echo "============================================================"
    $TORCHRUN --run="wiggle2-${NAME}" --model-tag="wiggle2-${NAME}" $COMMON "$@" \
        > "${LOGDIR}/${NAME}.log" 2>&1
    tail -5 "${LOGDIR}/${NAME}.log"
}

# ============================================================
# SECTION 1: Baseline (for this sweep's comparison)
# ============================================================
run_one "baseline" --wiggle-mode=off

# ============================================================
# SECTION 2: Large epsilon exploration (in-phase phi=0, omega=0.001)
# Testing: how far can we push epsilon before it hurts?
# ============================================================
run_one "inphase-e02-w001"   --wiggle-mode=always --wiggle-epsilon=0.02 --wiggle-omega=0.001 --wiggle-phi=0
run_one "inphase-e05-w001"   --wiggle-mode=always --wiggle-epsilon=0.05 --wiggle-omega=0.001 --wiggle-phi=0
run_one "inphase-e10-w001"   --wiggle-mode=always --wiggle-epsilon=0.10 --wiggle-omega=0.001 --wiggle-phi=0

# ============================================================
# SECTION 3: Omega variations at high epsilon
# Testing: does oscillation frequency matter more at high amplitude?
# ============================================================
run_one "inphase-e02-w0001"  --wiggle-mode=always --wiggle-epsilon=0.02 --wiggle-omega=0.0001 --wiggle-phi=0
run_one "inphase-e02-w01"    --wiggle-mode=always --wiggle-epsilon=0.02 --wiggle-omega=0.01 --wiggle-phi=0
run_one "inphase-e05-w0001"  --wiggle-mode=always --wiggle-epsilon=0.05 --wiggle-omega=0.0001 --wiggle-phi=0
run_one "inphase-e05-w01"    --wiggle-mode=always --wiggle-epsilon=0.05 --wiggle-omega=0.01 --wiggle-phi=0

# ============================================================
# SECTION 4: Epsilon decay schedules
# Testing: start large for exploration, decay for fine-tuning
# Linear decay from epsilon to epsilon-end over training
# ============================================================
run_one "decay-e05-to-001"   --wiggle-mode=always --wiggle-epsilon=0.05 --wiggle-epsilon-end=0.001 --wiggle-omega=0.001 --wiggle-phi=0
run_one "decay-e10-to-001"   --wiggle-mode=always --wiggle-epsilon=0.10 --wiggle-epsilon-end=0.001 --wiggle-omega=0.001 --wiggle-phi=0
run_one "decay-e02-to-0"     --wiggle-mode=always --wiggle-epsilon=0.02 --wiggle-epsilon-end=0.0 --wiggle-omega=0.001 --wiggle-phi=0

# ============================================================
# SECTION 5: Wave mode at high epsilon (comparison)
# Testing: does wave mode become competitive at high epsilon?
# ============================================================
run_one "wave-e02-w001"      --wiggle-mode=always --wiggle-epsilon=0.02 --wiggle-omega=0.001 --wiggle-phi=0.26
run_one "wave-e05-w001"      --wiggle-mode=always --wiggle-epsilon=0.05 --wiggle-omega=0.001 --wiggle-phi=0.26

# ============================================================
# SECTION 6: Extreme exploration
# Testing: what breaks? useful for understanding limits
# ============================================================
run_one "inphase-e20-w001"   --wiggle-mode=always --wiggle-epsilon=0.20 --wiggle-omega=0.001 --wiggle-phi=0

echo ""
echo "============================================================"
echo "ALL ${TOTAL} RUNS COMPLETE"
echo "============================================================"
