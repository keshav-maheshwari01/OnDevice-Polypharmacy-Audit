"""Evaluate EfficientDet-Lite0 pill detector (Precision, Recall, mAP, FP, FN)."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from effdet import create_model
from effdet.anchors import Anchors
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader

from src.detection.dataset import MedisegDetectionDataset, detection_collate_fn
from src.detection.postprocess import decode_efficientdet_outputs


def _box_iou_matrix(pred_xyxy: np.ndarray, gt_xyxy: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(pred_xyxy[:, 0:1], gt_xyxy[None, :, 0])
    iy1 = np.maximum(pred_xyxy[:, 1:2], gt_xyxy[None, :, 1])
    ix2 = np.minimum(pred_xyxy[:, 2:3], gt_xyxy[None, :, 2])
    iy2 = np.minimum(pred_xyxy[:, 3:4], gt_xyxy[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_p = np.maximum(0.0, pred_xyxy[:, 2] - pred_xyxy[:, 0]) * np.maximum(0.0, pred_xyxy[:, 3] - pred_xyxy[:, 1])
    area_g = np.maximum(0.0, gt_xyxy[:, 2] - gt_xyxy[:, 0]) * np.maximum(0.0, gt_xyxy[:, 3] - gt_xyxy[:, 1])
    union = area_p[:, None] + area_g[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


@torch.no_grad()
def evaluate_detector_on_split(
    raw_model: torch.nn.Module,
    coco_json: str | Path,
    loader: DataLoader,
    device: str,
    input_size: int = 320,
    score_threshold: float = 0.35,
    nms_iou_threshold: float = 0.45,
    eval_iou_threshold: float = 0.50,
    record_failures: bool = False,
) -> dict[str, Any]:
    raw_model.eval()
    anchors = Anchors.from_config(raw_model.config).boxes.cpu().numpy()
    coco_gt = COCO(str(coco_json))

    coco_results: list[dict[str, Any]] = []
    tp = fp = fn = 0
    failure_examples: list[dict[str, Any]] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        class_out, box_out = raw_model(images)
        class_np = [c.cpu().numpy() for c in class_out]
        box_np = [b.cpu().numpy() for b in box_out]

        for b_idx in range(images.shape[0]):
            image_id = int(targets["image_id"][b_idx])
            orig_w, orig_h = targets["orig_size"][b_idx]
            scale_x = orig_w / float(input_size)
            scale_y = orig_h / float(input_size)

            # High-recall list for COCOeval mAP
            all_dets = decode_efficientdet_outputs(
                [c[b_idx : b_idx + 1] for c in class_np],
                [b[b_idx : b_idx + 1] for b in box_np],
                anchors,
                num_classes=1,
                score_threshold=0.05,
                nms_iou_threshold=nms_iou_threshold,
                max_det_per_image=100,
                scale_x=scale_x,
                scale_y=scale_y,
                orig_w=orig_w,
                orig_h=orig_h,
                channels_last=False,
            )
            for det in all_dets:
                x1, y1, x2, y2 = det["box"]
                coco_results.append(
                    {
                        "image_id": image_id,
                        "category_id": 1,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": det["score"],
                    }
                )

            # Operating-point Precision / Recall / FP / FN at score_threshold
            op_dets = [d for d in all_dets if float(d["score"]) >= score_threshold]
            gt_ann_ids = coco_gt.getAnnIds(imgIds=[image_id])
            gt_anns = coco_gt.loadAnns(gt_ann_ids)
            gt_boxes = np.array(
                [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in gt_anns],
                dtype=np.float32,
            ) if gt_anns else np.zeros((0, 4), dtype=np.float32)
            pred_boxes = np.array([d["box"] for d in op_dets], dtype=np.float32) if op_dets else np.zeros((0, 4), dtype=np.float32)

            img_tp = 0
            if len(pred_boxes) > 0 and len(gt_boxes) > 0:
                ious = _box_iou_matrix(pred_boxes, gt_boxes)
                matched_gt: set[int] = set()
                for p_i in range(len(pred_boxes)):
                    best_g = int(np.argmax(ious[p_i]))
                    if ious[p_i, best_g] >= eval_iou_threshold and best_g not in matched_gt:
                        matched_gt.add(best_g)
                        img_tp += 1
            img_fp = len(pred_boxes) - img_tp
            img_fn = len(gt_boxes) - img_tp
            tp += img_tp
            fp += img_fp
            fn += img_fn

            if record_failures and (img_fp > 0 or img_fn > 0) and len(failure_examples) < 25:
                failure_examples.append(
                    {
                        "image_id": image_id,
                        "file_name": coco_gt.loadImgs([image_id])[0]["file_name"],
                        "gt_count": len(gt_boxes),
                        "pred_count": len(pred_boxes),
                        "tp": img_tp,
                        "fp": img_fp,
                        "fn": img_fn,
                    }
                )

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    map50 = map50_95 = 0.0
    if coco_results:
        with contextlib.redirect_stdout(io.StringIO()):
            coco_dt = coco_gt.loadRes(coco_results)
            coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
        map50_95 = float(coco_eval.stats[0])
        map50 = float(coco_eval.stats[1])

    out = {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }
    if record_failures:
        out["failure_examples"] = failure_examples
    return out


def evaluate_detector(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    det_cfg = cfg["detection"]
    input_size = int(det_cfg["input_size"])
    det_root = Path(cfg["paths"]["processed_root"]) / "detection"
    img_dir = Path(cfg["paths"]["mediseg_32_images"])
    models_dir = Path(cfg["paths"]["models_dir"])
    eval_dir = Path(cfg["paths"]["evaluation_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(models_dir / "detector_best.pt", map_location=device, weights_only=False)
    bench = create_model(
        "tf_efficientdet_lite0",
        bench_task="train",
        num_classes=1,
        pretrained=False,
        pretrained_backbone=False,
        bench_labeler=False,
    )
    raw_model = bench.model.to(device)
    raw_model.load_state_dict(ckpt["model_state_dict"])

    test_coco = det_root / "test_pills_1class_coco.json"
    test_ds = MedisegDetectionDataset(test_coco, img_dir, input_size=input_size, augment=False)
    test_dl = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0, collate_fn=detection_collate_fn)

    metrics = evaluate_detector_on_split(
        raw_model,
        test_coco,
        test_dl,
        device=device,
        input_size=input_size,
        score_threshold=float(det_cfg["score_threshold"]),
        nms_iou_threshold=float(det_cfg["nms_iou_threshold"]),
        eval_iou_threshold=float(det_cfg["eval_iou_threshold"]),
        record_failures=True,
    )
    payload = {
        "model": "tf_efficientdet_lite0",
        "split": "test",
        "score_threshold": float(det_cfg["score_threshold"]),
        "nms_iou_threshold": float(det_cfg["nms_iou_threshold"]),
        "eval_iou_threshold": float(det_cfg["eval_iou_threshold"]),
        **metrics,
    }
    (eval_dir / "detection_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Detector Test | P={payload['precision']:.4f} | R={payload['recall']:.4f} | "
        f"mAP@0.5={payload['map50']:.4f} | mAP@0.5:0.95={payload['map50_95']:.4f} | "
        f"FP={payload['fp']} FN={payload['fn']}"
    )
    return payload


if __name__ == "__main__":
    evaluate_detector()
