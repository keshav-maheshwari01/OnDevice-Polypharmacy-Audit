"""Benchmark end-to-end TFLite pipeline accuracy and latency on held-out multi-pill test images."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.detection.evaluate import _box_iou_matrix
from src.inference.pipeline import ImageScanner


def run_benchmark(config_path: str | Path = "configs/config.yaml", max_images: int = 100) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    scanner = ImageScanner(config_path)

    det_root = Path(cfg["paths"]["processed_root"]) / "detection"
    img_dir = Path(cfg["paths"]["mediseg_32_images"])
    eval_dir = Path(cfg["paths"]["evaluation_dir"])

    test_coco = json.loads((det_root / "test_coco.json").read_text(encoding="utf-8"))
    cat_by_id = {c["id"]: c["name"] for c in test_coco["categories"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for ann in test_coco["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    # Prioritize multi-pill images
    imgs_sorted = sorted(test_coco["images"], key=lambda im: -len(anns_by_img.get(im["id"], [])))[:max_images]

    det_times: list[float] = []
    cls_times: list[float] = []
    total_times: list[float] = []
    matched_gt_pills = 0
    total_gt_pills = 0
    e2e_top1_hits = 0
    e2e_top5_hits = 0

    for im in imgs_sorted:
        res = scanner.scan(img_dir / im["file_name"])
        if res["status"] == "LOW_QUALITY" or res["status"] == "UNKNOWN":
            continue
        t = res["timing_ms"]
        det_times.append(float(t["detector"]))
        cls_times.append(float(t["classifier_all_crops"]))
        total_times.append(float(t["total"]))

        gt_anns = anns_by_img.get(im["id"], [])
        total_gt_pills += len(gt_anns)
        if not res["detections"] or not gt_anns:
            continue

        pred_boxes = np.array([d["box"] for d in res["detections"]], dtype=np.float32)
        gt_boxes = np.array(
            [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in gt_anns],
            dtype=np.float32,
        )
        ious = _box_iou_matrix(pred_boxes, gt_boxes)
        used_preds: set[int] = set()
        for g_idx, gt_ann in enumerate(gt_anns):
            best_p = int(np.argmax(ious[:, g_idx]))
            if ious[best_p, g_idx] >= 0.50 and best_p not in used_preds:
                used_preds.add(best_p)
                matched_gt_pills += 1
                true_cat = cat_by_id[gt_ann["category_id"]]
                cands = [c["catalog_id"] for c in res["detections"][best_p]["candidates"]]
                if cands and cands[0] == true_cat:
                    e2e_top1_hits += 1
                if true_cat in cands[:5]:
                    e2e_top5_hits += 1

    summary = {
        "evaluated_images": len(total_times),
        "total_gt_pills": total_gt_pills,
        "matched_gt_pills_at_iou_0_5": matched_gt_pills,
        "detection_recall_on_sample": round(matched_gt_pills / max(1, total_gt_pills), 4),
        "end_to_end_top1_on_detected": round(e2e_top1_hits / max(1, matched_gt_pills), 4),
        "end_to_end_top5_on_detected": round(e2e_top5_hits / max(1, matched_gt_pills), 4),
        "overall_gt_pill_top1": round(e2e_top1_hits / max(1, total_gt_pills), 4),
        "overall_gt_pill_top5": round(e2e_top5_hits / max(1, total_gt_pills), 4),
        "latency_ms_cpu_xnnpack": {
            "detector_mean": round(float(np.mean(det_times)), 2) if det_times else 0.0,
            "classifier_all_crops_mean": round(float(np.mean(cls_times)), 2) if cls_times else 0.0,
            "total_mean": round(float(np.mean(total_times)), 2) if total_times else 0.0,
            "total_p95": round(float(np.percentile(total_times, 95)), 2) if total_times else 0.0,
        },
    }
    (eval_dir / "end_to_end_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_benchmark()
