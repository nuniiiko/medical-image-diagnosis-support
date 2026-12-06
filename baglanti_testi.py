"""Veritabani baglantisini ve veri klasorlerini kontrol eder."""
from config import DATA_ROOT, DATASETS
from db.db import get_conn

print("DATA_ROOT:", DATA_ROOT)
for ds, cfg in DATASETS.items():
    for d in cfg["train_dirs"] + cfg["test_dirs"]:
        p = DATA_ROOT / d
        print(f"  {'OK ' if p.exists() else 'YOK'} {p}")

with get_conn() as conn, conn.cursor() as cur:
    cur.execute("SELECT code, modality, num_classes FROM datasets ORDER BY dataset_id")
    print("Veritabani baglantisi OK. datasets tablosu:")
    for row in cur.fetchall():
        print("  ", row)
