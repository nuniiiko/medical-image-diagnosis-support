"""Proje 13 - ortak ayarlar.

Her bilgisayar kendi .env dosyasini kullanir:
    DATABASE_URL=postgresql://...      (Neon baglanti adresi)
    DATA_ROOT=/Users/<ad>/proje13-data (Colab'da /content/data)
"""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATABASE_URL = os.environ.get("DATABASE_URL", "")
DATA_ROOT = Path(os.environ.get("DATA_ROOT", str(Path.home() / "proje13-data"))).expanduser()
WEIGHTS_DIR = Path(os.environ.get("WEIGHTS_DIR", str(BASE_DIR / "weights"))).expanduser()
FIG_DIR = Path(os.environ.get("FIG_DIR", str(BASE_DIR / "figures"))).expanduser()
GRADCAM_DIR = Path(os.environ.get("GRADCAM_DIR", str(BASE_DIR / "gradcam_outputs"))).expanduser()

IMG_SIZE = 224
SEED = 42
VAL_FRAC = 0.15  # train klasorunun %15'i validation olur

# Klasorler DATA_ROOT'a goreli. DB'ye de goreli yol yazilir.
DATASETS = {
    "chest": {
        "modality": "X-ray",
        "classes": ["NORMAL", "PNEUMONIA"],
        # Kaggle'in hazir 'val' klasorunde sadece 16 goruntu var;
        # onlari train havuzuna katip kendimiz boluyoruz.
        "train_dirs": ["chest_xray/train", "chest_xray/val"],
        "test_dirs": ["chest_xray/test"],
    },
    "brain": {
        "modality": "MRI",
        "classes": ["glioma", "meningioma", "notumor", "pituitary"],
        "train_dirs": ["brain_mri/Training"],
        "test_dirs": ["brain_mri/Testing"],
    },
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def require_db_url() -> str:
    if not DATABASE_URL or "BURAYA" in DATABASE_URL:
        raise SystemExit(
            "DATABASE_URL bulunamadi. Proje klasorundeki .env dosyasina "
            "Neon baglanti adresini yapistir: DATABASE_URL=postgresql://..."
        )
    return DATABASE_URL
