#!/bin/bash
# Beyin MR'i: SimpleCNN + DenseNet121 egitimi. Mac uyumasin diye caffeinate kullanilir.
cd "$(dirname "$0")"
mkdir -p logs
exec > >(tee logs/egit_beyin.txt) 2>&1
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1
echo "== $(date) | 1/2 SimpleCNN"
caffeinate -i python train.py --dataset brain --arch SimpleCNN --num-workers 4 || exit 1
echo "== $(date) | 2/2 DenseNet121"
caffeinate -i python train.py --dataset brain --arch DenseNet121 --num-workers 4 || exit 1
echo "== $(date) | EGITIM BITTI. Bu pencereyi kapatabilirsin."
