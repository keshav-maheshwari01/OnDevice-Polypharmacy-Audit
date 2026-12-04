"""Train EfficientDet-Lite0 pill detector on MEDISEG 1-class pill annotations."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from effdet import create_model
from effdet.bench import DetBenchTrain
from torch.utils.data import DataLoader

from src.detection.dataset import MedisegDetectionDataset, detection_collate_fn
from src.detection.evaluate import evaluate_detector_on_split


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_detector(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    set_seed(int(cfg["project"]["seed"]))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    det_cfg = cfg["detection"]
    input_size = int(det_cfg["input_size"])
    epochs = int(det_cfg["epochs"])
    batch_size = int(det_cfg["batch_size"])
    lr = float(det_cfg["learning_rate"])

    det_root = Path(cfg["paths"]["processed_root"]) / "detection"
    img_dir = Path(cfg["paths"]["mediseg_32_images"])
    models_dir = Path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    train_ds = MedisegDetectionDataset(
        det_root / "train_pills_1class_coco.json", img_dir, input_size=input_size, augment=True
    )
    val_coco_path = det_root / "val_pills_1class_coco.json"
    val_ds = MedisegDetectionDataset(val_coco_path, img_dir, input_size=input_size, augment=False)

    num_workers = 4 if device == "cuda" else 0
    loader_kw: dict[str, Any] = {
        "num_workers": num_workers,
        "collate_fn": detection_collate_fn,
        "pin_memory": (device == "cuda"),
    }
    if num_workers > 0:
        loader_kw["persistent_workers"] = True

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **loader_kw)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_kw)

    bench: DetBenchTrain = create_model(
        "tf_efficientdet_lite0",
        bench_task="train",
        num_classes=1,
        pretrained=True,
        pretrained_backbone=False,
        bench_labeler=True,
    ).to(device)

    optimizer = torch.optim.AdamW(bench.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_map50 = -1.0
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, float]] = []
    ckpt_path = models_dir / "detector_best.pt"

    print(
        f"Training tf_efficientdet_lite0 on {device} "
        f"({len(train_ds)} train imgs, {len(val_ds)} val imgs, input={input_size}x{input_size})"
    )

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        bench.train()
        total_loss = 0.0
        for images, targets in train_dl:
            images = images.to(device, non_blocking=True)
            gpu_targets = {
                "bbox": [b.to(device, non_blocking=True) for b in targets["bbox"]],
                "cls": [c.to(device, non_blocking=True) for c in targets["cls"]],
                "img_scale": targets["img_scale"].to(device, non_blocking=True),
                "img_size": targets["img_size"].to(device, non_blocking=True),
            }
            optimizer.zero_grad()
            out = bench(images, gpu_targets)
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bench.parameters(), max_norm=10.0)
            optimizer.step()
            total_loss += float(loss.item()) * images.shape[0]
        scheduler.step()

        train_loss = total_loss / max(1, len(train_ds))
        val_metrics = evaluate_detector_on_split(
            bench.model,
            val_coco_path,
            val_dl,
            device=device,
            input_size=input_size,
            score_threshold=float(det_cfg["score_threshold"]),
            nms_iou_threshold=float(det_cfg["nms_iou_threshold"]),
            eval_iou_threshold=float(det_cfg["eval_iou_threshold"]),
        )
        elapsed = time.time() - t0
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_map50": val_metrics["map50"],
                "val_map50_95": val_metrics["map50_95"],
            }
        )
        print(
            f"Epoch {epoch:02d}/{epochs} | loss={train_loss:.4f} | "
            f"P={val_metrics['precision']:.4f} R={val_metrics['recall']:.4f} | "
            f"mAP50={val_metrics['map50']:.4f} ({elapsed:.1f}s)"
        )

        if val_metrics["map50"] > best_map50:
            best_map50 = val_metrics["map50"]
            best_metrics = {"best_epoch": epoch, **val_metrics}
            torch.save(
                {
                    "model_state_dict": bench.model.state_dict(),
                    "architecture": "tf_efficientdet_lite0",
                    "num_classes": 1,
                    "input_size": input_size,
                    "best_metrics": best_metrics,
                },
                ckpt_path,
            )

    meta = {
        "architecture": "tf_efficientdet_lite0",
        "device_trained": device,
        "num_classes": 1,
        "input_size": input_size,
        "best_metrics": best_metrics,
        "history": history,
    }
    (models_dir / "detector_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    train_detector()
