"""Modeller: SimpleCNN (sifirdan), DenseNet121 ve MobileNetV2 (ImageNet transfer learning)."""
import torch
import torch.nn as nn
from torchvision import models as tvm

from config import WEIGHTS_DIR

ARCHS = ["SimpleCNN", "DenseNet121", "MobileNetV2"]


class SimpleCNN(nn.Module):
    """4 blok: Conv3x3 -> BatchNorm -> ReLU -> MaxPool (32-64-128-256), sonra GAP -> Dropout -> Linear."""

    def __init__(self, num_classes: int):
        super().__init__()
        layers, c_in = [], 3
        for c in (32, 64, 128, 256):
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c),
                       nn.ReLU(inplace=False), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "SimpleCNN":
        return SimpleCNN(num_classes)
    if arch == "DenseNet121":
        m = tvm.densenet121(weights=tvm.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
        return m
    if arch == "MobileNetV2":
        m = tvm.mobilenet_v2(weights=tvm.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    raise ValueError(f"Bilinmeyen model: {arch}")


def is_pretrained(arch: str) -> bool:
    return arch != "SimpleCNN"


def head_parameters(model: nn.Module, arch: str):
    return model.classifier.parameters()


def set_backbone_trainable(model: nn.Module, arch: str, trainable: bool, mode: str = "all") -> None:
    """trainable=False: govde tamamen donuk (sadece son katman egitilir).
    trainable=True, mode='all': tum govde egitilir (GPU'da, bellek bol ise).
    trainable=True, mode='last': sadece son blok egitilir (8 GB Mac icin; daha hizli, az bellek)."""
    if arch == "SimpleCNN":
        return
    for p in model.features.parameters():
        p.requires_grad = trainable and mode == "all"
    if trainable and mode == "last":
        if arch == "DenseNet121":
            last = [model.features.denseblock4, model.features.norm5]
        else:  # MobileNetV2
            last = [model.features[-4:]]
        for m in last:
            for p in m.parameters():
                p.requires_grad = True


def gradcam_target_layer(model: nn.Module, arch: str):
    if arch == "SimpleCNN":
        return model.features[-2]  # son blogun ReLU cikisi
    return model.features[-1]      # DenseNet: norm5, MobileNetV2: son conv blogu


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def weights_path(dataset: str, arch: str):
    return WEIGHTS_DIR / f"{dataset}_{arch}.pt"


def save_trained(model: nn.Module, dataset: str, arch: str, classes: list[str], extra: dict | None = None):
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    path = weights_path(dataset, arch)
    torch.save({"state_dict": model.state_dict(), "arch": arch, "dataset": dataset,
                "classes": classes, **(extra or {})}, path)
    return path


def load_trained(dataset: str, arch: str, device: str = "cpu"):
    """Egitilmis modeli yukler. (model, sinif_isimleri) dondurur."""
    ckpt = torch.load(weights_path(dataset, arch), map_location=device, weights_only=False)
    model = build_model(arch, len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["classes"]


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
