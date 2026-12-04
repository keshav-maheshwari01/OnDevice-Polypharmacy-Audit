"""End-to-end integration tests using exported LiteRT (.tflite) models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.inference.pipeline import ImageScanner
from src.rules.audit_engine import InteractionAudit, MedicineStore

ROOT = Path(__file__).resolve().parents[1]


def test_end_to_end_tflite_scan_to_audit(tmp_path: Path):
    scanner = ImageScanner(ROOT / "configs" / "config.yaml")

    # 1. Poor quality dark image must be rejected before inference
    dark_path = tmp_path / "dark.jpg"
    Image.fromarray(np.full((320, 320, 3), 8, dtype=np.uint8)).save(dark_path)
    low_q = scanner.scan(dark_path)
    assert low_q["status"] == "LOW_QUALITY"
    assert low_q["detections"] == []

    # 2. Real held-out MEDISEG test image (multi-pill)
    test_coco = json.loads(
        (ROOT / "data" / "mediseg_processed" / "detection" / "test_pills_1class_coco.json").read_text(
            encoding="utf-8"
        )
    )
    multi_img_id = None
    counts: dict[int, int] = {}
    for ann in test_coco["annotations"]:
        counts[ann["image_id"]] = counts.get(ann["image_id"], 0) + 1
    for im in test_coco["images"]:
        if counts.get(im["id"], 0) >= 2:
            multi_img_id = im
            break
    assert multi_img_id is not None

    img_path = ROOT / "data" / "raw" / "MEDISEG" / "32pills" / "images" / multi_img_id["file_name"]
    scan_res = scanner.scan(img_path)
    assert scan_res["status"] == "OK"
    assert len(scan_res["detections"]) >= 1
    first_det = scan_res["detections"][0]
    assert len(first_det["box"]) == 4
    assert 1 <= len(first_det["candidates"]) <= 5

    # 3. User confirmation -> Local MedicineStore -> InteractionAudit
    store = MedicineStore(ROOT / "local-data" / "pill_catalog.json")
    audit = InteractionAudit(
        ROOT / "local-data" / "ingredients.json",
        ROOT / "local-data" / "interaction_rules.json",
    )

    for det in scan_res["detections"]:
        top_cand = det["candidates"][0]
        saved = store.confirm(top_cand["catalog_id"], user_confirmed=True, decision="confirm")
        assert saved.status == "SAVED"

    report = audit.check(store.list_entries())
    assert report["status"] in {"COMPLETE", "UNCOVERED"}
    assert len(report["checked_entries"]) == len(scan_res["detections"])
