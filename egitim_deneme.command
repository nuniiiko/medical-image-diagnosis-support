#!/bin/bash
# 1-2 dakikalik deneme: kod Mac'te hatasiz calisiyor mu? (DB'ye yazmaz)
cd "$(dirname "$0")"
mkdir -p logs
exec > >(tee logs/egitim_deneme.txt) 2>&1
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1
echo "== Deneme 1: SimpleCNN (cok kucuk ornek)"
python train.py --dataset brain --arch SimpleCNN --epochs 1 --limit 64 --num-workers 2 || exit 1
echo "== Deneme 2: DenseNet121 (ImageNet agirliklari indirilir)"
python train.py --dataset brain --arch DenseNet121 --epochs 1 --limit 32 --num-workers 2 || exit 1
echo "== DENEME BASARILI. Bu pencereyi kapatabilirsin."
