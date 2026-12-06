#!/bin/bash
# Beyin MR'i DenseNet121 (8 GB Mac icin: son blok ince ayar, batch 16). Mac uyumasin diye caffeinate.
cd "$(dirname "$0")"
mkdir -p logs
exec > >(tee logs/egit_beyin_densenet.txt) 2>&1
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1
echo "== $(date) | DenseNet121 (son blok, batch 16)"
caffeinate -i python train.py --dataset brain --arch DenseNet121 --batch-size 16 --unfreeze last --num-workers 2 || exit 1
echo "== $(date) | EGITIM BITTI. Bu pencereyi kapatabilirsin."
