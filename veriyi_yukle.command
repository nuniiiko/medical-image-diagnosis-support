#!/bin/bash
# Cift tikla: baglantiyi test eder, iki veri setini veritabanina yazar.
cd "$(dirname "$0")"
LOG="$HOME/proje13-data/veriyi_yukle_log.txt"
exec > >(tee "$LOG") 2>&1
source .venv/bin/activate
echo "== 1) Baglanti testi"
python baglanti_testi.py || { echo "HATA: baglanti kurulamadi. .env dosyasini kontrol et."; exit 1; }
echo "== 2) Veriler veritabanina yaziliyor (birkac dakika surebilir)"
python ingest.py --dataset all
echo "== BITTI. Bu pencereyi kapatabilirsin."
