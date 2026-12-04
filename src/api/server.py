"""Local FastAPI server serving the web frontend and offline ML + audit APIs."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from src.inference.pipeline import ImageScanner
from src.rules.audit_engine import ConfirmedMedicineEntry, InteractionAudit, normalize_ingredient_id

ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT_DIR / "configs" / "config.yaml"
FRONTEND_DIR = ROOT_DIR / "frontend"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class AuditEntryInput(BaseModel):
    entry_id: str = Field(..., min_length=1)
    catalog_id: str | None = None
    display_name: str = Field(..., min_length=1)
    ingredient_ids: list[str] = Field(default_factory=list)
    strength: str = ""
    confirmed_by_user: bool
    source: str = "user_confirmed"
    ndc: str = ""
    labeler: int | None = None
    product: int | None = None


class AuditRequest(BaseModel):
    entries: list[AuditEntryInput]


class EnrollCustomPillRequest(BaseModel):
    display_name: str = Field(..., min_length=1)
    ingredient_ids: list[str] = Field(default_factory=list)
    strength: str = ""
    imprint: str = ""
    form: str = "Tablet"
    crop_data_url: str = Field(..., min_length=10)


class _AppState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        self.scanner = ImageScanner(CONFIG_PATH)
        local_data = ROOT_DIR / self.cfg["paths"]["local_data_root"]
        self.catalog = json.loads((local_data / "pill_catalog.json").read_text(encoding="utf-8"))
        self.ingredients = json.loads((local_data / "ingredients.json").read_text(encoding="utf-8"))
        self.rules_meta = json.loads((local_data / "interaction_rules.json").read_text(encoding="utf-8"))
        self.audit = InteractionAudit(
            local_data / "ingredients.json",
            local_data / "interaction_rules.json",
        )
        self.demo_samples = self._find_demo_samples()
        self.mediseg_ref_map = self._build_mediseg_ref_map()
        self.epillid_ref_map = self._build_epillid_ref_map()

    def _find_demo_samples(self) -> list[dict[str, Any]]:
        samples: list[dict[str, Any]] = []
        test_coco_path = ROOT_DIR / self.cfg["paths"]["processed_root"] / "detection" / "test_coco.json"
        img_dir = ROOT_DIR / self.cfg["paths"]["mediseg_32_images"]
        if test_coco_path.exists() and img_dir.exists():
            coco = json.loads(test_coco_path.read_text(encoding="utf-8"))
            counts: dict[int, int] = {}
            for ann in coco["annotations"]:
                counts[ann["image_id"]] = counts.get(ann["image_id"], 0) + 1
            seen_counts: set[int] = set()
            for im in sorted(coco["images"], key=lambda x: -counts.get(x["id"], 0)):
                c = counts.get(im["id"], 0)
                if 2 <= c <= 6 and c not in seen_counts and (img_dir / im["file_name"]).exists():
                    seen_counts.add(c)
                    samples.append(
                        {
                            "id": f"mediseg-{len(samples) + 1}",
                            "catalog": "mediseg_32",
                            "file_name": im["file_name"],
                            "path": str(img_dir / im["file_name"]),
                            "label": f"MEDISEG test ({c} pills)",
                        }
                    )
                if len(samples) >= 2:
                    break

        # Include a real held-out ePillID sample (e.g., TL 20 / Cialis 20mg) for quick testing
        epill_test = ROOT_DIR / "data" / "processed" / "test.csv"
        epill_648_test = ROOT_DIR / "data" / "processed_648" / "test.csv"
        epill_root = ROOT_DIR / self.cfg["paths"].get("epillid_images_dir", "data/raw/epillid/ePillID_data/classification_data")
        for csv_p, cat_key, preferred_id in [
            (epill_648_test, "epillid_648", "00002-4463-30_B5155ACA"),
            (epill_test, "epillid_40", None),
        ]:
            if csv_p.exists() and epill_root.exists():
                df = pd.read_csv(csv_p)
                if preferred_id and (df["pilltype_id"] == preferred_id).any():
                    row = df[df["pilltype_id"] == preferred_id].iloc[0]
                else:
                    row = df.iloc[0]
                fp = epill_root / row["image_path"]
                if fp.exists():
                    samples.append(
                        {
                            "id": f"epillid-{len(samples) + 1}",
                            "catalog": cat_key,
                            "file_name": Path(row["image_path"]).name,
                            "path": str(fp),
                            "label": f"ePillID test ({row['pilltype_id'].split('_')[0]})",
                        }
                    )

        if not samples:
            deploy_dir = ROOT_DIR / self.cfg["paths"]["local_data_root"] / "deploy_assets"
            manifest_path = deploy_dir / "samples_manifest.json"
            if manifest_path.exists():
                for entry in json.loads(manifest_path.read_text(encoding="utf-8")):
                    fp = deploy_dir / entry["rel_path"]
                    if fp.exists():
                        samples.append(
                            {
                                "id": entry["id"],
                                "catalog": entry["catalog"],
                                "file_name": entry["file_name"],
                                "path": str(fp),
                                "label": entry["label"],
                            }
                        )
        return samples

    def _build_mediseg_ref_map(self) -> dict[str, Path]:
        crops_dir = ROOT_DIR / self.cfg["paths"]["processed_root"] / "classification" / "crops"
        train_csv = ROOT_DIR / self.cfg["paths"]["processed_root"] / "classification" / "train.csv"
        mapping: dict[str, Path] = {}
        if train_csv.exists():
            df = pd.read_csv(train_csv)
            for cid, grp in df.groupby("catalog_id"):
                fp = crops_dir / grp.iloc[0]["crop_path"]
                if fp.exists():
                    mapping[str(cid)] = fp
        if not mapping:
            deploy_refs = ROOT_DIR / self.cfg["paths"]["local_data_root"] / "deploy_assets" / "mediseg_refs"
            if deploy_refs.exists():
                for fp in deploy_refs.glob("*.jpg"):
                    mapping[fp.stem] = fp
        return mapping

    def _build_epillid_ref_map(self) -> dict[str, Path]:
        epill_root = ROOT_DIR / self.cfg["paths"].get("epillid_images_dir", "data/raw/epillid/ePillID_data/classification_data")
        deploy_refs = ROOT_DIR / self.cfg["paths"]["local_data_root"] / "deploy_assets" / "epillid_refs"
        cat648 = self.scanner.epillid_catalogs.get(648, [])
        mapping: dict[str, Path] = {}
        for item in cat648:
            fp = epill_root / item["ref_path"]
            if fp.exists():
                mapping[item["id"]] = fp
            else:
                thumb = deploy_refs / f"{item['id']}.jpg"
                if thumb.exists():
                    mapping[item["id"]] = thumb
        return mapping


_state: _AppState | None = None
_state_init_lock = threading.Lock()


def get_state() -> _AppState:
    global _state
    if _state is None:
        with _state_init_lock:
            if _state is None:
                _state = _AppState()
    return _state


app = FastAPI(
    title="MediLens Local — OnDevice Polypharmacy Audit",
    description="Local TFLite + PyTorch dual-catalog multi-pill identification and interaction audit service.",
    version="1.1.0",
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    st = get_state()
    return {
        "status": "ok",
        "offline_core": True,
        "available_catalogs": st.scanner.available_catalogs(),
        "detector": {
            "architecture": st.scanner.det_meta.get("architecture"),
            "size_mb": st.scanner.det_meta.get("tflite_export", {}).get("size_mb"),
        },
        "classifier": {
            "architecture": st.scanner.cls_meta.get("architecture"),
            "size_mb": st.scanner.cls_meta.get("tflite_export", {}).get("size_mb"),
            "unknown_threshold": st.scanner.unknown_threshold,
        },
        "catalog_version": st.catalog.get("catalog_version"),
        "catalog_count": st.catalog.get("num_classes"),
        "custom_pills_count": len(st.scanner.custom_pills),
        "rule_set_version": st.rules_meta.get("rule_set_version"),
        "rules_count": len(st.rules_meta.get("rules", [])),
        "rules_review_date": st.rules_meta.get("review_date"),
    }


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    st = get_state()
    return {
        "available_catalogs": st.scanner.available_catalogs(),
        "comparison": st.scanner.comparison_metrics,
    }


@app.get("/api/catalog")
def get_catalog() -> dict[str, Any]:
    st = get_state()
    return {
        "catalog_version": st.catalog.get("catalog_version"),
        "items": st.catalog.get("items", []),
        "ingredients": st.ingredients.get("ingredients", []),
    }


@app.get("/api/demo-samples")
def list_demo_samples() -> dict[str, Any]:
    st = get_state()
    return {
        "samples": [
            {"id": s["id"], "catalog": s["catalog"], "file_name": s["file_name"], "label": s["label"]}
            for s in st.demo_samples
        ]
    }


@app.get("/api/demo-samples/{sample_id}")
def get_demo_sample_image(sample_id: str) -> FileResponse:
    st = get_state()
    match = next((s for s in st.demo_samples if s["id"] == sample_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail="Sample image not found.")
    img_path = Path(match["path"])
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Sample file missing on disk.")
    return FileResponse(img_path, media_type="image/jpeg")


@app.get("/api/reference/{source}/{item_id}")
def get_reference_image(source: str, item_id: str) -> FileResponse:
    st = get_state()
    if source == "mediseg":
        fp = st.mediseg_ref_map.get(item_id)
    elif source == "epillid":
        fp = st.epillid_ref_map.get(item_id)
    elif source == "custom":
        if not re.fullmatch(r"CUSTOM-[A-Z0-9]+", item_id):
            raise HTTPException(status_code=400, detail="Invalid custom pill ID.")
        fp = st.scanner.custom_refs_dir / f"{item_id}.jpg"
    else:
        raise HTTPException(status_code=404, detail="Unsupported reference source.")
    if fp is None or not fp.exists():
        raise HTTPException(status_code=404, detail="Reference image not available.")
    return FileResponse(fp, media_type="image/jpeg")


@app.get("/api/custom-pills")
def list_custom_pills() -> dict[str, Any]:
    st = get_state()
    return {"items": st.scanner.list_custom_pills()}


@app.post("/api/custom-pills/enroll")
def enroll_custom_pill(payload: EnrollCustomPillRequest) -> dict[str, Any]:
    data_url = payload.crop_data_url.strip()
    if "," in data_url and data_url.startswith("data:"):
        b64_part = data_url.split(",", 1)[1]
    else:
        b64_part = data_url
    try:
        raw = base64.b64decode(b64_part, validate=True)
        with Image.open(io.BytesIO(raw)) as pil_img:
            rgb_crop = np.array(ImageOps.exif_transpose(pil_img).convert("RGB"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not decode pill crop image.") from exc

    norm_ings = [normalize_ingredient_id(x) for x in payload.ingredient_ids]
    norm_ings = [x for x in dict.fromkeys(norm_ings) if x]
    if not norm_ings:
        raise HTTPException(status_code=400, detail="Provide at least one active ingredient.")

    st = get_state()
    with st.lock:
        saved = st.scanner.enroll_custom_pill(
            rgb_crop=rgb_crop,
            display_name=payload.display_name,
            ingredient_ids=norm_ings,
            strength=payload.strength,
            imprint=payload.imprint,
            form=payload.form,
        )
    return {"status": "ENROLLED", "item": saved}


@app.delete("/api/custom-pills/{custom_id}")
def remove_custom_pill(custom_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"CUSTOM-[A-Z0-9]+", custom_id):
        raise HTTPException(status_code=400, detail="Invalid custom pill ID.")
    st = get_state()
    with st.lock:
        deleted = st.scanner.delete_custom_pill(custom_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Custom pill not found.")
    return {"status": "DELETED", "custom_id": custom_id}


@app.post("/api/scan")
def scan_image(
    image: UploadFile = File(...),
    catalog: str = Form("mediseg_32"),
    scan_mode: str = Form("auto"),
) -> dict[str, Any]:
    raw = image.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit.")

    try:
        with Image.open(io.BytesIO(raw)) as pil_img:
            rgb = np.array(ImageOps.exif_transpose(pil_img).convert("RGB"))
    except Exception:
        return {
            "status": "UNKNOWN",
            "catalog": catalog,
            "scan_mode": scan_mode,
            "quality": {
                "status": "UNKNOWN",
                "reasons": ["unreadable_image"],
                "metrics": {},
                "message": "The selected file could not be decoded as an image.",
            },
            "detections": [],
        }

    st = get_state()
    if catalog not in st.scanner.available_catalogs():
        raise HTTPException(status_code=400, detail=f"Unsupported catalog: {catalog}")
    if scan_mode not in ("auto", "multi_pill", "single_pill"):
        raise HTTPException(status_code=400, detail="scan_mode must be auto, multi_pill, or single_pill.")

    with st.lock:
        result = st.scanner.scan_rgb(
            rgb,
            include_crops_b64=True,
            catalog=catalog,
            scan_mode=scan_mode,
        )
    return result


@app.post("/api/compare-scan")
def compare_scan_image(
    image: UploadFile = File(...),
    scan_mode: str = Form("auto"),
) -> dict[str, Any]:
    raw = image.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit.")

    try:
        with Image.open(io.BytesIO(raw)) as pil_img:
            rgb = np.array(ImageOps.exif_transpose(pil_img).convert("RGB"))
    except Exception:
        return {
            "status": "UNKNOWN",
            "scan_mode": scan_mode,
            "quality": {
                "status": "UNKNOWN",
                "reasons": ["unreadable_image"],
                "metrics": {},
                "message": "The selected file could not be decoded as an image.",
            },
            "results": [],
        }

    if scan_mode not in ("auto", "multi_pill", "single_pill"):
        raise HTTPException(status_code=400, detail="scan_mode must be auto, multi_pill, or single_pill.")

    st = get_state()
    with st.lock:
        return st.scanner.compare_rgb(
            rgb,
            scan_mode=scan_mode,
            include_crops_b64=True,
        )


@app.post("/api/audit")
def run_audit(payload: AuditRequest) -> dict[str, Any]:
    if any(not entry.confirmed_by_user for entry in payload.entries):
        raise HTTPException(
            status_code=400,
            detail="Unconfirmed predictions cannot enter the interaction audit.",
        )
    st = get_state()
    confirmed = [
        ConfirmedMedicineEntry(
            entry_id=e.entry_id,
            catalog_id=e.catalog_id,
            display_name=e.display_name,
            ingredient_ids=e.ingredient_ids,
            strength=e.strength,
            confirmed_by_user=True,
            source=e.source,
            ndc=e.ndc,
            labeler=e.labeler,
            product=e.product,
        )
        for e in payload.entries
    ]
    return st.audit.check(confirmed)


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


def main() -> None:
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("src.api.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
