"""Sunum icin Grad-CAM ornek gorseli uretir (yol haritasi 5.4).

Test tahminlerinden secer: her siniftan en emin dogru tahmin + en emin yanlis tahmin + en dusuk guvenli tahmin.
Kullanim:  python gradcam_ornekleri.py --dataset brain --arch DenseNet121
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from config import DATA_ROOT, FIG_DIR  # noqa: E402
from data import display_image, preprocess  # noqa: E402
from db.db import get_conn  # noqa: E402
from gradcam_utils import predict_with_gradcam  # noqa: E402
from models import load_trained  # noqa: E402

SQL = """
WITH last_run AS (
  SELECT MAX(r.run_id) AS run_id FROM training_runs r
  JOIN models m ON m.model_id = r.model_id JOIN datasets d ON d.dataset_id = m.dataset_id
  WHERE d.code = %(ds)s AND m.arch = %(arch)s
)
SELECT i.file_path, i.true_label, p.predicted_label, p.confidence
FROM predictions p JOIN images i ON i.image_id = p.image_id
WHERE p.run_id = (SELECT run_id FROM last_run) AND i.split = 'test'
"""


def pick_examples(rows, classes):
    chosen, used = [], set()

    def add(row, title):
        if row and row[0] not in used:
            used.add(row[0])
            chosen.append((row, title))

    for c in classes:
        ok = [r for r in rows if r[1] == c and r[2] == c]
        add(max(ok, key=lambda r: r[3], default=None), f"Correct: {c}")
    wrong = [r for r in rows if r[1] != r[2]]
    add(max(wrong, key=lambda r: r[3], default=None), "Confident mistake")
    add(min(rows, key=lambda r: r[3], default=None), "Lowest confidence")
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["chest", "brain"], required=True)
    ap.add_argument("--arch", default="DenseNet121")
    args = ap.parse_args()

    model, classes = load_trained(args.dataset, args.arch, device="cpu")
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(SQL, {"ds": args.dataset, "arch": args.arch})
        rows = cur.fetchall()
    if not rows:
        raise SystemExit("Bu model icin DB'de test tahmini yok. Once train.py calistir.")

    examples = pick_examples(rows, classes)
    fig, axes = plt.subplots(2, len(examples), figsize=(3 * len(examples), 6.4))
    for j, ((path, true, pred, conf), title) in enumerate(examples):
        img = Image.open(DATA_ROOT / path).convert("RGB")
        _, _, _, overlay = predict_with_gradcam(model, args.arch, preprocess(img), display_image(img))
        axes[0, j].imshow(display_image(img)); axes[1, j].imshow(overlay)
        axes[0, j].set_title(f"{title}\ntrue={true}\npred={pred} ({conf:.0%})", fontsize=9)
        for ax in axes[:, j]:
            ax.axis("off")
    fig.suptitle(f"Grad-CAM examples · {args.dataset} · {args.arch}", fontsize=12)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{args.dataset}_{args.arch}_gradcam_examples.png"
    fig.savefig(out, dpi=150)
    print("Kaydedildi:", out)


if __name__ == "__main__":
    main()
