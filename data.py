"""Veri yukleme: goruntu listesi veritabanindan gelir (CSV/klasor taramasi yok)."""
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from config import DATA_ROOT, DATASETS, IMG_SIZE
from db.db import fetch_split

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_transforms(dataset: str, train: bool) -> T.Compose:
    if train:
        aug = [
            T.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            T.RandomRotation(10),
            T.ColorJitter(brightness=0.1, contrast=0.1),
        ]
        # Rontgende kalp solda olmali, ayna goruntu gercekci degil.
        # Beyin MR'i yaklasik simetrik oldugu icin yatay cevirme serbest.
        if dataset == "brain":
            aug.append(T.RandomHorizontalFlip())
    else:
        aug = [T.Resize((IMG_SIZE, IMG_SIZE))]
    return T.Compose([T.Grayscale(num_output_channels=3), *aug, T.ToTensor(), T.Normalize(MEAN, STD)])


def preprocess(img: Image.Image) -> torch.Tensor:
    """Arayuz icin: tek goruntu -> (1, 3, H, W) tensor. Egitimdeki test donusumuyle birebir ayni."""
    return get_transforms("any", train=False)(img.convert("RGB")).unsqueeze(0)


def display_image(img: Image.Image):
    """Grad-CAM'in ustune cizilecegi 0-1 araliginda RGB numpy goruntu (modelin gordugu boyutta)."""
    import numpy as np
    im = img.convert("L").convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    return np.asarray(im, dtype="float32") / 255.0


class DBImageDataset(Dataset):
    def __init__(self, df, classes, transform):
        self.paths = df["file_path"].tolist()
        self.ids = df["image_id"].tolist()
        self.labels = [classes.index(lbl) for lbl in df["true_label"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(DATA_ROOT / self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i], self.ids[i]


def class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    """agirlik = toplam / (K x sinif sayisi): az olan sinifin hatasi daha pahali."""
    counts = torch.bincount(torch.tensor(labels), minlength=num_classes).float()
    return counts.sum() / (num_classes * counts.clamp(min=1))


def make_loaders(dataset: str, batch_size: int, num_workers: int, limit: int | None = None):
    classes = DATASETS[dataset]["classes"]
    loaders = {}
    for split in ("train", "val", "test"):
        df = fetch_split(dataset, split)
        if df.empty:
            raise SystemExit(f"DB'de {dataset}/{split} kaydi yok. Once ingest.py calistir.")
        if limit:  # hizli deneme icin kucuk ornek
            import pandas as pd
            k = limit // len(classes) + 1
            df = pd.concat([g.sample(min(len(g), k), random_state=0)
                            for _, g in df.groupby("true_label")])
        ds = DBImageDataset(df, classes, get_transforms(dataset, train=(split == "train")))
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"),
            num_workers=num_workers, persistent_workers=num_workers > 0,
        )
    return loaders, classes
