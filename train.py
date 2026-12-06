"""Egitim + test + veritabanina yazma.

Ornekler:
    python train.py --dataset brain --arch SimpleCNN
    python train.py --dataset brain --arch DenseNet121
    python train.py --dataset chest --arch DenseNet121 --num-workers 2
    python train.py --dataset brain --arch SimpleCNN --epochs 1 --limit 64   # 1 dakikalik deneme

Akis:
    1) train/val/test listesi DB'den cekilir (fetch_split)
    2) model egitilir; her epoch sonunda val F1'e gore en iyi agirlik saklanir (early stopping)
    3) en iyi model test setinde degerlendirilir
    4) metrikler training_runs'a, her test tahmini predictions'a yazilir
    5) grafikler figures/ klasorune kaydedilir
"""
import argparse
import copy
import json
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_score, recall_score, roc_auc_score, roc_curve)

from config import FIG_DIR, IMG_SIZE, SEED  # noqa: E402
from data import class_weights, make_loaders  # noqa: E402
from models import (ARCHS, build_model, count_params, get_device, is_pretrained,  # noqa: E402
                    save_trained, set_backbone_trainable)

DEFAULTS = {  # yol haritasi bolum 5.2
    "SimpleCNN":   {"epochs": 15, "lr": 1e-3, "head_epochs": 0},
    "DenseNet121": {"epochs": 8,  "lr": 1e-4, "head_epochs": 2},
    "MobileNetV2": {"epochs": 8,  "lr": 1e-4, "head_epochs": 2},
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, device, criterion, optimizer=None):
    """optimizer verilirse egitir, verilmezse sadece degerlendirir."""
    train = optimizer is not None
    model.train(train)
    total_loss, all_probs, all_y, all_ids = 0.0, [], [], []
    t0 = time.time()
    with torch.set_grad_enabled(train):
        for b, (x, y, ids) in enumerate(loader, 1):
            if train and b % 50 == 0:
                print(f"    ... {b}/{len(loader)} batch, {time.time() - t0:.0f} sn", flush=True)
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            all_probs.append(torch.softmax(out.detach(), 1).cpu())
            all_y.append(y.cpu())
            all_ids.append(ids)
    probs = torch.cat(all_probs).numpy()
    y = torch.cat(all_y).numpy()
    ids = torch.cat(all_ids).numpy()
    return total_loss / len(y), probs, y, ids


def compute_metrics(y, probs, num_classes):
    pred = probs.argmax(1)
    if num_classes == 2:  # pozitif sinif = 1 (PNEUMONIA)
        avg = "binary"
        auc = roc_auc_score(y, probs[:, 1])
    else:
        avg = "macro"
        auc = roc_auc_score(y, probs, multi_class="ovr", average="macro")
    m = {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, average=avg, zero_division=0),
        "recall": recall_score(y, pred, average=avg, zero_division=0),
        "f1": f1_score(y, pred, average=avg, zero_division=0),
        "roc_auc": auc,
    }
    if num_classes == 2:
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        m["specificity"] = tn / max(tn + fp, 1)
    return {k: float(v) for k, v in m.items()}


def save_figures(tag, classes, history, y, probs):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # 1) egitim egrileri
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ep = range(1, len(history["train_loss"]) + 1)
    ax[0].plot(ep, history["train_loss"], label="train")
    ax[0].plot(ep, history["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, history["val_f1"], label="val F1", color="tab:green")
    ax[1].set_title("Validation F1"); ax[1].set_xlabel("epoch"); ax[1].set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{tag}_curves.png", dpi=150); plt.close(fig)

    # 2) confusion matrix
    cm = confusion_matrix(y, probs.argmax(1), labels=list(range(len(classes))))
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion matrix\n{tag}")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, fraction=0.046); fig.tight_layout()
    fig.savefig(FIG_DIR / f"{tag}_confusion.png", dpi=150); plt.close(fig)

    # 3) ROC
    fig, ax = plt.subplots(figsize=(4.5, 4))
    if len(classes) == 2:
        fpr, tpr, _ = roc_curve(y, probs[:, 1])
        ax.plot(fpr, tpr, label=f"AUC={roc_auc_score(y, probs[:, 1]):.3f}")
    else:
        for k, name in enumerate(classes):
            fpr, tpr, _ = roc_curve((y == k).astype(int), probs[:, k])
            ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score((y == k).astype(int), probs[:, k]):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC - {tag}"); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(FIG_DIR / f"{tag}_roc.png", dpi=150); plt.close(fig)
    np.savez(FIG_DIR / f"{tag}_test_probs.npz", y=y, probs=probs, classes=np.array(classes))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["chest", "brain"], required=True)
    ap.add_argument("--arch", choices=ARCHS, required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--head-epochs", type=int, help="transfer learning: once sadece son katman")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="hizli deneme: her split'ten en fazla bu kadar goruntu")
    ap.add_argument("--no-db", action="store_true", help="sonuclari DB'ye yazma (deneme icin)")
    ap.add_argument("--unfreeze", choices=["auto", "all", "last"], default="auto",
                    help="transfer learning 2. asama: tum govde mi, son blok mu? auto: GPU'da all, Mac'te last")
    args = ap.parse_args()

    d = DEFAULTS[args.arch]
    epochs = args.epochs or d["epochs"]
    lr = args.lr or d["lr"]
    head_epochs = d["head_epochs"] if args.head_epochs is None else args.head_epochs
    if args.limit:
        head_epochs = min(head_epochs, 1)

    set_seed(SEED)
    device = get_device()
    unfreeze = args.unfreeze if args.unfreeze != "auto" else ("all" if device == "cuda" else "last")
    print(f"Cihaz: {device} | veri: {args.dataset} | model: {args.arch} | epoch: {head_epochs}+{epochs} "
          f"| lr: {lr} | batch: {args.batch_size}"
          + (f" | ince ayar: {'tum govde' if unfreeze == 'all' else 'son blok'}" if is_pretrained(args.arch) else ""))

    loaders, classes = make_loaders(args.dataset, args.batch_size, args.num_workers, args.limit)
    K = len(classes)
    print("Goruntu sayilari:", {s: len(l.dataset) for s, l in loaders.items()})

    model = build_model(args.arch, K, pretrained=is_pretrained(args.arch)).to(device)
    w = class_weights(loaders["train"].dataset.labels, K).to(device)
    criterion = nn.CrossEntropyLoss(weight=w)
    print("Sinif agirliklari:", dict(zip(classes, [round(v, 3) for v in w.tolist()])))

    history = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_f1, best_state, best_epoch = -1.0, None, 0
    t0 = time.time()

    # Asama 1 (sadece transfer learning): govde donuk, sadece son katman egitilir
    stages = []
    if is_pretrained(args.arch) and head_epochs > 0:
        stages.append(("bas", head_epochs, 1e-3, False))
    stages.append(("tum", epochs, lr, True))

    epoch_no = 0
    tag = f"{args.dataset}_{args.arch}"
    for name, n_ep, stage_lr, backbone_trainable in stages:
        set_backbone_trainable(model, args.arch, backbone_trainable, unfreeze)
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[{name}] egitilen parametre: {n_train:,}")
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=stage_lr)
        bad = 0
        for _ in range(n_ep):
            epoch_no += 1
            te = time.time()
            tr_loss, _, _, _ = run_epoch(model, loaders["train"], device, criterion, optimizer)
            va_loss, va_probs, va_y, _ = run_epoch(model, loaders["val"], device, criterion)
            va_f1 = f1_score(va_y, va_probs.argmax(1), average="binary" if K == 2 else "macro", zero_division=0)
            history["train_loss"].append(tr_loss); history["val_loss"].append(va_loss); history["val_f1"].append(va_f1)
            mark = ""
            if va_f1 > best_f1:
                best_f1, best_state, best_epoch, bad, mark = va_f1, copy.deepcopy(model.state_dict()), epoch_no, 0, "  <- en iyi"
                # yarida kalirsa emek bosa gitmesin: en iyi agirligi hemen diske yaz
                save_trained(model, args.dataset, args.arch, classes,
                             {"best_epoch": best_epoch, "val_f1": best_f1, "img_size": IMG_SIZE, "partial": True})
            else:
                bad += 1
            print(f"[{name}] epoch {epoch_no:2d} | train loss {tr_loss:.4f} | val loss {va_loss:.4f} "
                  f"| val F1 {va_f1:.4f} | {time.time() - te:.0f} sn{mark}", flush=True)
            if name == "tum" and bad >= args.patience:
                print(f"Early stopping: {args.patience} epoch boyunca iyilesme yok.")
                break

    train_time = time.time() - t0
    model.load_state_dict(best_state)
    wpath = save_trained(model, args.dataset, args.arch, classes,
                         {"best_epoch": best_epoch, "val_f1": best_f1, "img_size": IMG_SIZE})
    print(f"\nEn iyi model (epoch {best_epoch}, val F1 {best_f1:.4f}) kaydedildi: {wpath}")

    # Test
    _, te_probs, te_y, te_ids = run_epoch(model, loaders["test"], device, criterion)
    metrics = compute_metrics(te_y, te_probs, K)
    print("\nTEST SONUCLARI:")
    for k, v in metrics.items():
        print(f"  {k:12s} {v:.4f}")
    save_figures(tag, classes, history, te_y, te_probs)
    (FIG_DIR / f"{tag}_metrics.json").write_text(json.dumps(
        {"metrics": metrics, "best_epoch": best_epoch, "val_f1": best_f1,
         "train_time_sec": train_time, "history": history}, indent=2))
    print(f"Grafikler: {FIG_DIR}")

    if args.no_db or args.limit:
        print("(Deneme modu: sonuclar DB'ye yazilmadi.)")
        return

    from db.db import get_or_create_model, insert_predictions, insert_run
    model_id = get_or_create_model(args.dataset, args.arch, wpath.name, count_params(model))
    hp = {"epochs": epoch_no, "lr": lr, "batch_size": args.batch_size, "img_size": IMG_SIZE}
    run_id = insert_run(model_id, hp, metrics, train_time)
    rows = [{
        "image_id": int(iid), "model_id": model_id, "run_id": run_id,
        "predicted_label": classes[int(p.argmax())], "confidence": float(p.max()),
        "probs": {c: round(float(v), 5) for c, v in zip(classes, p)},
    } for iid, p in zip(te_ids, te_probs)]
    insert_predictions(rows)
    print(f"DB'ye yazildi: model_id={model_id}, run_id={run_id}, {len(rows)} test tahmini.")
    print(f"Toplam sure: {train_time / 60:.1f} dk")


if __name__ == "__main__":
    main()
