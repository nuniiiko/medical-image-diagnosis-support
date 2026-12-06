"""Veri setlerini tarar, train/val/test olarak boler ve veritabanina yazar.

Kullanim:
    python ingest.py --dataset brain           # sadece beyin MR'i
    python ingest.py --dataset chest           # sadece akciger rontgeni
    python ingest.py --dataset all             # ikisi birden
    python ingest.py --dataset brain --dry-run # DB'ye yazmadan sayilari goster
    python ingest.py --dataset brain --reset   # o veri setinin eski kayitlarini silip yeniden yaz

Bolme bir kez yapilir ve DB'ye yazilir; egitimler hep ayni bolmeyi kullanir.
Akciger veri setinde ayni hastanin birden fazla rontgeni var. Ayni hasta hem
train hem val'e dusmesin diye hasta bazli (grouped) bolme yapilir.
"""
import argparse
import re
from collections import Counter
from pathlib import Path

from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from config import DATA_ROOT, DATASETS, IMAGE_EXTS, SEED, VAL_FRAC


def patient_key(dataset: str, filename: str) -> str:
    """Ayni hastanin goruntulerini gruplamak icin anahtar."""
    stem = Path(filename).stem
    if dataset == "chest":
        # person1000_virus_1681 -> person1000 ; IM-0115-0001 -> IM-0115 ; NORMAL2-IM-1427-0001 -> NORMAL2-IM-1427
        if stem.lower().startswith("person"):
            return stem.split("_")[0]
        return re.sub(r"-\d+$", "", stem)
    return stem  # beyin MR'inda hasta bilgisi yok: her goruntu ayri


def scan(dataset: str, dirs: list[str]) -> list[dict]:
    classes = DATASETS[dataset]["classes"]
    items = []
    for d in dirs:
        root = DATA_ROOT / d
        if not root.exists():
            raise SystemExit(f"Klasor bulunamadi: {root}")
        for label in classes:
            cdir = root / label
            if not cdir.exists():
                raise SystemExit(f"Sinif klasoru bulunamadi: {cdir}")
            for f in sorted(cdir.iterdir()):
                if f.name.startswith(".") or f.suffix.lower() not in IMAGE_EXTS:
                    continue
                items.append({
                    "file_path": f.relative_to(DATA_ROOT).as_posix(),
                    "abs_path": f,
                    "label": label,
                    "group": patient_key(dataset, f.name),
                })
    return items


def assign_val(items: list[dict]) -> None:
    """Train havuzunun ~%15'ini, hasta bazli ve sinif oranini koruyarak val yapar."""
    n_splits = max(2, round(1 / VAL_FRAC))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    y = [it["label"] for it in items]
    groups = [it["group"] for it in items]
    _, val_idx = next(sgkf.split(items, y, groups))
    val_set = set(val_idx.tolist())
    for i, it in enumerate(items):
        it["split"] = "val" if i in val_set else "train"


def image_size(path: Path) -> tuple[int | None, int | None]:
    try:
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None, None


def summarize(items: list[dict]) -> None:
    c = Counter((it["split"], it["label"]) for it in items)
    for split in ("train", "val", "test"):
        parts = [f"{lbl}={n}" for (s, lbl), n in sorted(c.items()) if s == split]
        total = sum(n for (s, _), n in c.items() if s == split)
        print(f"  {split:5s} toplam={total:5d}  " + "  ".join(parts))


def reset_dataset(dataset: str) -> None:
    from db.db import get_conn
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("""
            DELETE FROM predictions WHERE image_id IN (
              SELECT i.image_id FROM images i JOIN datasets d ON d.dataset_id = i.dataset_id
              WHERE d.code = %s AND i.split IN ('train','val','test'))""", (dataset,))
        cur.execute("""
            DELETE FROM images WHERE split IN ('train','val','test') AND dataset_id =
              (SELECT dataset_id FROM datasets WHERE code = %s)""", (dataset,))
        cur.execute("""
            DELETE FROM patients p WHERE source = 'kaggle'
              AND NOT EXISTS (SELECT 1 FROM images i WHERE i.patient_id = p.patient_id)""")
    print(f"  '{dataset}' icin eski kayitlar silindi.")


def already_ingested(dataset: str) -> int:
    from db.db import get_conn
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT COUNT(*) FROM images i JOIN datasets d ON d.dataset_id = i.dataset_id
            WHERE d.code = %s AND i.split IN ('train','val','test')""", (dataset,))
        return cur.fetchone()[0]


def write_to_db(dataset: str, items: list[dict]) -> None:
    from db.db import get_conn, insert_images, new_patient_ids

    # Her (split, grup) bir anonim hasta. Test hastalari train'den ayri tutulur.
    def gkey(it):
        return ("test" if it["split"] == "test" else "trainval", it["group"])

    unique_groups = sorted({gkey(it) for it in items})
    print(f"  {len(unique_groups)} anonim hasta, {len(items)} goruntu yaziliyor...")
    with get_conn() as conn, conn.cursor() as cur:
        ids = new_patient_ids(cur, len(unique_groups), "kaggle")
        pid_of = dict(zip(unique_groups, ids))
        rows = []
        for it in items:
            w, h = image_size(it["abs_path"])
            rows.append((pid_of[gkey(it)], it["file_path"], it["label"], it["split"], w, h))
        insert_images(cur, dataset, rows)
    print("  Tamam.")


def ingest(dataset: str, dry_run: bool, reset: bool) -> None:
    cfg = DATASETS[dataset]
    print(f"\n== {dataset} ({cfg['modality']}) | DATA_ROOT = {DATA_ROOT}")
    trainval = scan(dataset, cfg["train_dirs"])
    assign_val(trainval)
    test = scan(dataset, cfg["test_dirs"])
    for it in test:
        it["split"] = "test"
    items = trainval + test

    # Kontrol: ayni hasta hem train hem val'de olmamali
    tr = {it["group"] for it in items if it["split"] == "train"}
    va = {it["group"] for it in items if it["split"] == "val"}
    assert not (tr & va), "Hasta sizintisi: ayni hasta train ve val'de!"
    summarize(items)

    if dry_run:
        print("  (dry-run: DB'ye yazilmadi)")
        return
    existing = already_ingested(dataset)
    if existing and not reset:
        print(f"  DB'de zaten {existing} kayit var, atlandi. Yeniden yazmak icin --reset ekle.")
        return
    if existing and reset:
        reset_dataset(dataset)
    write_to_db(dataset, items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["chest", "brain", "all"], required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()
    targets = ["chest", "brain"] if args.dataset == "all" else [args.dataset]
    for ds in targets:
        ingest(ds, args.dry_run, args.reset)
    if not args.dry_run:
        from db.db import count_images
        print("\nDB'deki goruntu sayilari:")
        print(count_images().to_string(index=False))


if __name__ == "__main__":
    main()
