#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# PYTHON=/path/to/python ./run_all.sh [--smoke-test]
PYTHON_BIN="${PYTHON:-python}"
case "${1:-}" in
    --smoke-test)
        echo ">>> Smoke test: outputs go to checkpoints/smoke and results/smoke."
        TRAIN_FLAGS=(--smoke-test --num-workers 0 --out-dir checkpoints/smoke --sample-dir results/smoke/train_samples)
        EVAL_FLAGS=(--smoke-test --ckpt-dir checkpoints/smoke --out-dir results/smoke)
        ;;
    "")
        echo ">>> Full run: 200 epochs per architecture; 5,000 generated samples per configuration."
        TRAIN_FLAGS=(--epochs 200 --batch-size 256 --bf16 --compile)
        EVAL_FLAGS=(--num-samples 5000 --batch-size 250 --seeds 0 1 2)
        ;;
    *)
        echo "Usage: $0 [--smoke-test]" >&2
        exit 2
        ;;
esac
if (( $# > 1 )); then
    echo "Usage: $0 [--smoke-test]" >&2
    exit 2
fi

# Check imports before training either model or downloading CIFAR-10.
"$PYTHON_BIN" -c 'import torch, torchvision, numpy, pandas, scipy, tqdm; import models, diffusion, metrics'
"$PYTHON_BIN" train.py --arch unet "${TRAIN_FLAGS[@]}"
"$PYTHON_BIN" train.py --arch dit "${TRAIN_FLAGS[@]}"
"$PYTHON_BIN" run_experiments.py "${EVAL_FLAGS[@]}"

echo ">>> Pipeline complete. analysis.ipynb reads the full-run outputs in results/."
