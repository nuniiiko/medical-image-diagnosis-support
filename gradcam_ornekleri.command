#!/bin/bash
# Sunum icin Grad-CAM ornek gorsellerini uretir (figures/ klasorune).
cd "$(dirname "$0")"
mkdir -p logs
exec > >(tee logs/gradcam_ornekleri.txt) 2>&1
source .venv/bin/activate
for ds in brain chest; do
  for a in DenseNet121 SimpleCNN; do
    if [ -f "weights/${ds}_${a}.pt" ]; then python gradcam_ornekleri.py --dataset $ds --arch $a; fi
  done
done
echo "== BITTI. Gorseller figures klasorunde."
