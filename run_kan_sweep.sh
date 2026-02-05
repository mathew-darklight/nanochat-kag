#!/bin/bash
# KAN MLP Sweep: Comprehensive exploration at d24 scale
# Based on KANGPT findings - testing architectures, sigmas, degrees, optimizers
#
# Experimental axes:
# 1. Architecture: basic (1 branch) vs mult (A*B) vs pade ((A*B)/(1+C²))
# 2. Sigma: 4, 16, 32 (Gaussian envelope - affects gradient sparsity)
# 3. Degrees: [3,5] vs [2,3,5] vs [1,3,5] (polynomial expressiveness)
# 4. Optimizer: AdamW vs Muon for KAN coefficients
# 5. LR: default vs higher for KAN coeffs
#
# Total: 1 baseline + 27 KAN variants = 28 runs (~3.3hrs each, ~92hrs total)
set -e

cd /home/ubuntu/kag/nanochat

LOGDIR="logs/kan_sweep"
mkdir -p "$LOGDIR"

# Common settings: d24, 20B tokens
COMMON="--depth=24 --device-batch-size=32 --window-pattern=L \
  --target-param-data-ratio=20.0 \
  --kag-every=1000 --kag-attn --kag-resid \
  --core-metric-every=4000 --eval-every=500 --sample-every=4000 \
  --save-every=10000"

TORCHRUN=".venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 -m scripts.base_train --"

RUN=0
TOTAL=28

run_one() {
    local NAME=$1; shift
    RUN=$((RUN + 1))
    echo ""
    echo "============================================================"
    echo "RUN ${RUN}/${TOTAL}: ${NAME}  (log: ${LOGDIR}/${NAME}.log)"
    echo "============================================================"
    $TORCHRUN --run="kan-${NAME}" --model-tag="kan-${NAME}" $COMMON "$@" \
        > "${LOGDIR}/${NAME}.log" 2>&1
    # Print final stats to main log
    tail -5 "${LOGDIR}/${NAME}.log"
}

# ============================================================
# SECTION 1: Baseline
# ============================================================
run_one "baseline-gpt" --mlp-type=standard

# ============================================================
# SECTION 2: Architecture comparison (sigma=16, degrees=[3,5])
# Tests the main KANGPT hypothesis: multiplicative and Padé
# ============================================================
run_one "basic-s16"    --mlp-type=kan --kan-sigma=16.0
run_one "mult-s16"     --mlp-type=kan --kan-multiplicative --kan-sigma=16.0
run_one "pade-s16"     --mlp-type=kan --kan-multiplicative --kan-pade --kan-sigma=16.0

# ============================================================
# SECTION 3: Sigma sweep for each architecture
# Tests: how does envelope width affect gradient behavior?
# ============================================================
# Basic
run_one "basic-s4"     --mlp-type=kan --kan-sigma=4.0
run_one "basic-s32"    --mlp-type=kan --kan-sigma=32.0

# Multiplicative
run_one "mult-s4"      --mlp-type=kan --kan-multiplicative --kan-sigma=4.0
run_one "mult-s32"     --mlp-type=kan --kan-multiplicative --kan-sigma=32.0

# Padé
run_one "pade-s4"      --mlp-type=kan --kan-multiplicative --kan-pade --kan-sigma=4.0
run_one "pade-s32"     --mlp-type=kan --kan-multiplicative --kan-pade --kan-sigma=32.0

# ============================================================
# SECTION 4: Degree variations (on multiplicative, sigma=16)
# Tests: polynomial expressiveness vs complexity
# ============================================================
run_one "mult-deg135"  --mlp-type=kan --kan-multiplicative --kan-sigma=16.0 --kan-degrees=1,3,5
run_one "mult-deg235"  --mlp-type=kan --kan-multiplicative --kan-sigma=16.0 --kan-degrees=2,3,5
run_one "mult-deg357"  --mlp-type=kan --kan-multiplicative --kan-sigma=16.0 --kan-degrees=3,5,7
run_one "mult-deg13579" --mlp-type=kan --kan-multiplicative --kan-sigma=16.0 --kan-degrees=1,3,5,7,9

# Same for Padé (might need different degrees due to rational function)
run_one "pade-deg135"  --mlp-type=kan --kan-multiplicative --kan-pade --kan-sigma=16.0 --kan-degrees=1,3,5
run_one "pade-deg235"  --mlp-type=kan --kan-multiplicative --kan-pade --kan-sigma=16.0 --kan-degrees=2,3,5
run_one "pade-deg357"  --mlp-type=kan --kan-multiplicative --kan-pade --kan-sigma=16.0 --kan-degrees=3,5,7

# ============================================================
# SECTION 5: Optimizer experiments (Muon vs AdamW for KAN coeffs)
# Tests: does Muon's orthogonalization help KAN coefficients?
# ============================================================
run_one "mult-muon"    --mlp-type=kan --kan-multiplicative --kan-sigma=16.0 --kan-coeff-use-muon
run_one "pade-muon"    --mlp-type=kan --kan-multiplicative --kan-pade --kan-sigma=16.0 --kan-coeff-use-muon

# ============================================================
# SECTION 6: Learning rate experiments
# Tests: KAN coefficients might need different LR
# ============================================================
run_one "mult-lr05"    --mlp-type=kan --kan-multiplicative --kan-sigma=16.0 --kan-coeff-lr=0.05
run_one "mult-lr20"    --mlp-type=kan --kan-multiplicative --kan-sigma=16.0 --kan-coeff-lr=0.2
run_one "pade-lr05"    --mlp-type=kan --kan-multiplicative --kan-pade --kan-sigma=16.0 --kan-coeff-lr=0.05
run_one "pade-lr20"    --mlp-type=kan --kan-multiplicative --kan-pade --kan-sigma=16.0 --kan-coeff-lr=0.2

# ============================================================
# SECTION 7: Best config variations (assuming mult-s16 or pade-s16 wins)
# Deeper exploration of promising directions
# ============================================================
# Higher sigma + more degrees (for stability with complex polynomials)
run_one "mult-s32-deg357" --mlp-type=kan --kan-multiplicative --kan-sigma=32.0 --kan-degrees=3,5,7
run_one "pade-s32-deg357" --mlp-type=kan --kan-multiplicative --kan-pade --kan-sigma=32.0 --kan-degrees=3,5,7

# Chebyshev basis instead of Hermite (different polynomial family)
run_one "mult-cheb"    --mlp-type=kan --kan-multiplicative --kan-basis=chebyshev --kan-sigma=16.0

echo ""
echo "============================================================"
echo "ALL ${TOTAL} RUNS COMPLETE"
echo "============================================================"

# Chain to wiggle v2 sweep
echo ""
echo "Starting Wiggle V2 sweep..."
WIGGLE2_LOG="/home/ubuntu/kag/wiggle_v2_sweep.log"
nohup bash run_wiggle_v2_sweep.sh > "$WIGGLE2_LOG" 2>&1 &
echo "Wiggle V2 sweep launched. Log: $WIGGLE2_LOG"
