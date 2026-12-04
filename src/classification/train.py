"""Train MobileNetV3-Small pill classifier on MEDISEG 32-pill crops."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from src.classification.dataset import MedisegCropDataset, get_transforms


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_classifier(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(1024, num_classes)
    return model


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: str) -> dict[str, Any]:
    model.eval()
    all_preds: list[int] = []
    all_targets: list[int] = []
    all_probs: list[np.ndarray] = []
    top5_hits = 0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu()
        top5 = probs.topk(min(5, probs.shape[1]), dim=1).indices
        top5_hits += int((top5 == y[:, None]).any(dim=1).sum().item())
        preds = probs.argmax(dim=1)
        all_preds.extend(preds.tolist())
        all_targets.extend(y.tolist())
        all_probs.append(probs.numpy())
        total += len(y)

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    probs_np = np.concatenate(all_probs, axis=0)
    top1 = float((y_true == y_pred).mean())
    top5 = float(top5_hits / max(1, total))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return {
        "top1": top1,
        "top5": top5,
        "macro_f1": macro_f1,
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs_np,
    }


def train_classifier(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc_root = Path(cfg["paths"]["processed_root"]) / "classification"
    crops_root = proc_root / "crops"
    models_dir = Path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((Path(cfg["paths"]["local_data_root"]) / "pill_catalog.json").read_text(encoding="utf-8"))
    num_classes = int(catalog["num_classes"])
    class_names = [item["catalog_id"] for item in catalog["items"]]

    cls_cfg = cfg["classification"]
    input_size = int(cls_cfg["input_size"])
    epochs = int(cls_cfg["epochs"])
    batch_size = int(cls_cfg["batch_size"])
    lr = float(cls_cfg["learning_rate"])

    train_tf, eval_tf = get_transforms(input_size=input_size)
    train_ds = MedisegCropDataset(proc_root / "train.csv", crops_root, train_tf)
    val_ds = MedisegCropDataset(proc_root / "val.csv", crops_root, eval_tf)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device == "cuda"))
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device == "cuda"))

    # Mild inverse-sqrt class weights to prevent rare classes from being ignored
    counts = train_ds.df["class_index"].value_counts().reindex(range(num_classes), fill_value=1).to_numpy()
    inv_sqrt = 1.0 / np.sqrt(counts.astype(np.float32))
    class_weights = torch.tensor(inv_sqrt / inv_sqrt.mean(), dtype=torch.float32, device=device)

    model = build_classifier(num_classes=num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score = -1.0
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, float]] = []
    ckpt_path = models_dir / "classifier_best.pt"

    print(f"Training MobileNetV3-Small on {device} ({len(train_ds)} train crops, {len(val_ds)} val crops, {num_classes} classes)")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        for x, y in train_dl:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(y)
        scheduler.step()

        train_loss = running_loss / max(1, len(train_ds))
        val_res = evaluate_loader(model, val_dl, device)
        elapsed = time.time() - t0
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_top1": round(val_res["top1"], 4),
                "val_top5": round(val_res["top5"], 4),
                "val_macro_f1": round(val_res["macro_f1"], 4),
            }
        )
        print(
            f"Epoch {epoch:02d}/{epochs} | loss={train_loss:.4f} | "
            f"val_top1={val_res['top1']:.4f} | val_top5={val_res['top5']:.4f} | "
            f"val_f1={val_res['macro_f1']:.4f} ({elapsed:.1f}s)"
        )

        # Model selection by val top-1 (tie-break macro-F1)
        score = val_res["top1"] + 0.001 * val_res["macro_f1"]
        if score > best_score:
            best_score = score
            best_metrics = {
                "best_epoch": epoch,
                "val_top1": val_res["top1"],
                "val_top5": val_res["top5"],
                "val_macro_f1": val_res["macro_f1"],
            }
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_classes": num_classes,
                    "class_names": class_names,
                    "input_size": input_size,
                    "best_metrics": best_metrics,
                },
                ckpt_path,
            )

    meta = {
        "architecture": "mobilenet_v3_small",
        "device_trained": device,
        "num_classes": num_classes,
        "class_names": class_names,
        "input_size": input_size,
        "best_metrics": best_metrics,
        "history": history,
    }
    (models_dir / "classifier_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    train_classifier()
