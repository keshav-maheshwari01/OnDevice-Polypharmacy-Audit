"""COCO dataset and collation utilities for MEDISEG pill localization."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class MedisegDetectionDataset(Dataset):
    """Loads MEDISEG COCO annotations resized to EfficientDet-Lite0 input size."""

    def __init__(
        self,
        coco_json: str | Path,
        images_dir: str | Path,
        input_size: int = 320,
        augment: bool = False,
    ) -> None:
        coco = json.loads(Path(coco_json).read_text(encoding="utf-8"))
        self.images_dir = Path(images_dir)
        self.input_size = int(input_size)
        self.augment = augment
        self.images: list[dict[str, Any]] = coco["images"]

        anns_by_img: dict[int, list[dict[str, Any]]] = {}
        for ann in coco["annotations"]:
            anns_by_img.setdefault(ann["image_id"], []).append(ann)
        self.anns_by_img = anns_by_img

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, Any]]:
        im_info = self.images[idx]
        img_path = self.images_dir / im_info["file_name"]
        with Image.open(img_path) as pil_img:
            rgb = np.array(pil_img.convert("RGB"))

        orig_h, orig_w = rgb.shape[:2]
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        sx = self.input_size / float(orig_w)
        sy = self.input_size / float(orig_h)

        anns = self.anns_by_img.get(im_info["id"], [])
        boxes_yxyx: list[list[float]] = []
        classes: list[float] = []
        for ann in anns:
            x, y, w, h = [float(v) for v in ann["bbox"]]
            x1 = max(0.0, x * sx)
            y1 = max(0.0, y * sy)
            x2 = min(float(self.input_size), (x + w) * sx)
            y2 = min(float(self.input_size), (y + h) * sy)
            if x2 > x1 + 1.0 and y2 > y1 + 1.0:
                boxes_yxyx.append([y1, x1, y2, x2])
                classes.append(float(ann["category_id"]))

        if self.augment:
            if random.random() < 0.5:
                resized = np.ascontiguousarray(resized[:, ::-1, :])
                for b in boxes_yxyx:
                    xmin, xmax = b[1], b[3]
                    b[1] = self.input_size - xmax
                    b[3] = self.input_size - xmin
            if random.random() < 0.5:
                resized = np.ascontiguousarray(resized[::-1, :, :])
                for b in boxes_yxyx:
                    ymin, ymax = b[0], b[2]
                    b[0] = self.input_size - ymax
                    b[2] = self.input_size - ymin
            # Mild brightness/contrast jitter
            if random.random() < 0.5:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-15.0, 15.0)
                resized = np.clip(resized.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        arr = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1)).astype(np.float32))

        target = {
            "bbox": torch.tensor(boxes_yxyx, dtype=torch.float32) if boxes_yxyx else torch.zeros((0, 4), dtype=torch.float32),
            "cls": torch.tensor(classes, dtype=torch.float32) if classes else torch.zeros((0,), dtype=torch.float32),
            "img_scale": torch.tensor(1.0, dtype=torch.float32),
            "img_size": torch.tensor([float(self.input_size), float(self.input_size)], dtype=torch.float32),
            "image_id": int(im_info["id"]),
            "orig_size": (orig_w, orig_h),
        }
        return tensor, target


def detection_collate_fn(batch: list[tuple[torch.Tensor, dict[str, Any]]]) -> tuple[torch.Tensor, dict[str, Any]]:
    images = torch.stack([b[0] for b in batch], dim=0)
    targets = {
        "bbox": [b[1]["bbox"] for b in batch],
        "cls": [b[1]["cls"] for b in batch],
        "img_scale": torch.stack([b[1]["img_scale"] for b in batch]),
        "img_size": torch.stack([b[1]["img_size"] for b in batch]),
        "image_id": [b[1]["image_id"] for b in batch],
        "orig_size": [b[1]["orig_size"] for b in batch],
    }
    return images, targets
