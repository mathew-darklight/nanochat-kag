#!/bin/bash
# Lambda Wiggle Experiment: 5 runs on d24 with full KAG + CORE evaluation
# Baseline + 2x2 grid: (in-phase vs wave) x (eps=0.02 vs eps=0.05)
set -e

cd /home/ubuntu/kag/nanochat

COMMON_ARGS="--depth=24 --device-batch-size=32 --window-pattern=L \
  --target-param-data-ratio=12.0 \
  --kag-every=500 --kag-attn --kag-resid \
  --core-metric-every=2000 --eval-every=250 --sample-every=2000 \
  --save-every=5000"

echo "============================================================"
echo "RUN 1/5: BASELINE (no wiggle)"
echo "============================================================"
.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m scripts.base_train -- \
  --run=wiggle-baseline --model-tag=wiggle-baseline \
  $COMMON_ARGS \
  --wiggle-mode=off

echo ""
echo "============================================================"
echo "RUN 2/5: IN-PHASE eps=0.02 (gentle, all layers in sync)"
echo "============================================================"
.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m scripts.base_train -- \
  --run=wiggle-inphase-e02 --model-tag=wiggle-inphase-e02 \
  $COMMON_ARGS \
  --wiggle-mode=always --wiggle-epsilon=0.02 --wiggle-omega=0.01 --wiggle-phi=0

echo ""
echo "============================================================"
echo "RUN 3/5: WAVE eps=0.02 (gentle, one full wave across 24 layers)"
echo "============================================================"
.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m scripts.base_train -- \
  --run=wiggle-wave-e02 --model-tag=wiggle-wave-e02 \
  $COMMON_ARGS \
  --wiggle-mode=always --wiggle-epsilon=0.02 --wiggle-omega=0.01 --wiggle-phi=0.26

echo ""
echo "============================================================"
echo "RUN 4/5: IN-PHASE eps=0.05 (stronger, all layers in sync)"
echo "============================================================"
.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m scripts.base_train -- \
  --run=wiggle-inphase-e05 --model-tag=wiggle-inphase-e05 \
  $COMMON_ARGS \
  --wiggle-mode=always --wiggle-epsilon=0.05 --wiggle-omega=0.01 --wiggle-phi=0

echo ""
echo "============================================================"
echo "RUN 5/5: WAVE eps=0.05 (stronger, one full wave across 24 layers)"
echo "============================================================"
.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m scripts.base_train -- \
  --run=wiggle-wave-e05 --model-tag=wiggle-wave-e05 \
  $COMMON_ARGS \
  --wiggle-mode=always --wiggle-epsilon=0.05 --wiggle-omega=0.01 --wiggle-phi=0.26

echo ""
echo "============================================================"
echo "ALL 5 RUNS COMPLETE"
echo "============================================================"
