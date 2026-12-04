"""Integration tests for the FastAPI web server handlers, dual catalogs, and offline frontend."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException, UploadFile
from PIL import Image

from src.api.server import (
    FRONTEND_DIR,
    AuditEntryInput,
    AuditRequest,
    EnrollCustomPillRequest,
    app,
    compare_scan_image,
    enroll_custom_pill,
    get_catalog,
    get_demo_sample_image,
    get_reference_image,
    health,
    list_custom_pills,
    list_demo_samples,
    list_models,
    remove_custom_pill,
    run_audit,
    scan_image,
)
from src.detection.postprocess import _suppress_nested_and_composite


def test_frontend_exists_without_external_cdn():
    index_html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    assert "MediLens Local" in index_html
    assert "unpkg.com" not in index_html
    assert (FRONTEND_DIR / "sw.js").exists()
    assert (FRONTEND_DIR / "manifest.webmanifest").exists()
    assert any(getattr(r, "path", None) == "/api/scan" for r in app.routes)
    assert any(getattr(r, "path", None) == "/api/audit" for r in app.routes)


def test_health_models_catalog_and_references():
    h = health()
    assert h["status"] == "ok"
    assert h["offline_core"] is True
    assert "mediseg_32" in h["available_catalogs"]
    assert "epillid_648" in h["available_catalogs"]

    models_info = list_models()
    assert "mediseg_32" in models_info["comparison"]
    assert "epillid_648" in models_info["comparison"]

    catalog = get_catalog()
    assert len(catalog["items"]) == 32
    assert len(catalog["ingredients"]) == 27

    samples = list_demo_samples()["samples"]
    assert len(samples) >= 2
    file_resp = get_demo_sample_image(samples[0]["id"])
    assert Path(file_resp.path).exists()

    # Both MEDISEG and ePillID reference images resolve
    med_ref = get_reference_image("mediseg", "HK-41421")
    assert Path(med_ref.path).exists()
    ep_ref = get_reference_image("epillid", "00002-4463-30_B5155ACA")
    assert Path(ep_ref.path).exists()

    # Cloud deploy asset bundle exists for serverless / Docker deployments without raw data/
    deploy_root = FRONTEND_DIR.parent / "local-data" / "deploy_assets"
    assert (deploy_root / "samples_manifest.json").exists()
    assert len(list((deploy_root / "mediseg_refs").glob("*.jpg"))) == 32
    assert len(list((deploy_root / "epillid_refs").glob("*.jpg"))) == 648


def test_scan_mediseg_and_epillid_648_with_288x216_support():
    # Low-quality dark image rejected
    buf = io.BytesIO()
    Image.fromarray(np.full((320, 320, 3), 10, dtype=np.uint8)).save(buf, format="JPEG")
    buf.seek(0)
    low_q = scan_image(UploadFile(filename="dark.jpg", file=buf), catalog="mediseg_32", scan_mode="auto")
    assert low_q["status"] == "LOW_QUALITY"
    assert low_q["detections"] == []

    # Real MEDISEG held-out multi-pill sample
    samples = list_demo_samples()["samples"]
    med_sample = next(s for s in samples if s["catalog"] == "mediseg_32")
    med_path = Path(get_demo_sample_image(med_sample["id"]).path)
    with med_path.open("rb") as fh:
        scan_res = scan_image(
            UploadFile(filename=med_path.name, file=fh),
            catalog="mediseg_32",
            scan_mode="auto",
        )
    assert scan_res["status"] == "OK"
    assert len(scan_res["detections"]) >= 1
    det0 = scan_res["detections"][0]
    assert len(det0["box_pct"]) == 4
    assert det0["crop_data_url"].startswith("data:image/jpeg;base64,")
    assert det0["candidates"][0]["ref_url"].startswith("/api/reference/mediseg/")

    # Real ePillID 648 sample resized to 288x216 (matching user's uploaded pill resolution)
    ep_sample = next((s for s in samples if s["catalog"] == "epillid_648"), None)
    assert ep_sample is not None
    ep_path = Path(get_demo_sample_image(ep_sample["id"]).path)
    with Image.open(ep_path) as im:
        resized_buf = io.BytesIO()
        im.convert("RGB").resize((288, 216)).save(resized_buf, format="JPEG")
        resized_buf.seek(0)
    ep_res = scan_image(
        UploadFile(filename="tl20_288x216.jpg", file=resized_buf),
        catalog="epillid_648",
        scan_mode="auto",
    )
    assert ep_res["status"] == "OK"
    assert len(ep_res["detections"]) == 1
    top_ep = ep_res["detections"][0]["candidates"][0]
    assert top_ep["catalog_id"] == "00002-4463-30_B5155ACA"
    assert "NDC 00002-4463-30" in top_ep["display_name"]
    assert len(top_ep["drug_name"]) > 0
    assert "ing_tadalafil" in top_ep["ingredient_ids"]
    assert top_ep["ref_url"].startswith("/api/reference/epillid/")

    # Live multi-model comparison across all 5 catalogs (32 -> 648 classes)
    resized_buf.seek(0)
    comp_res = compare_scan_image(UploadFile(filename="tl20_288x216.jpg", file=resized_buf), scan_mode="auto")
    assert comp_res["status"] == "OK"
    catalogs_returned = [entry["catalog"] for entry in comp_res["results"]]
    assert catalogs_returned == ["mediseg_32", "epillid_40", "epillid_100", "epillid_250", "epillid_648"]
    ep648_entry = next(entry for entry in comp_res["results"] if entry["catalog"] == "epillid_648")
    assert ep648_entry["detections"][0]["candidates"][0]["catalog_id"] == "00002-4463-30_B5155ACA"


def test_postprocess_removes_overlapping_and_bridge_boxes():
    boxes = np.array(
        [
            [80, 105, 200, 200],  # duplicate overlapping bottom pill
            [82, 10, 198, 95],    # top pill
            [78, 55, 202, 165],   # composite bridge wrapping both
            [84, 112, 196, 196],  # tight duplicate inside box 0
        ],
        dtype=np.float32,
    )
    kept = _suppress_nested_and_composite(boxes, np.array([0, 1, 2, 3]), iomin_threshold=0.55)
    assert len(kept) == 2
    assert set(kept) == {0, 1}


def test_audit_endpoint_handles_interactions_and_epillid_ndc_duplicates():
    unconfirmed = AuditRequest(
        entries=[
            AuditEntryInput(
                entry_id="e1",
                catalog_id="HK-41421",
                display_name="WARFARIN TAB 1MG",
                ingredient_ids=["ing_warfarin"],
                confirmed_by_user=False,
            )
        ]
    )
    with pytest.raises(HTTPException) as exc_info:
        run_audit(unconfirmed)
    assert exc_info.value.status_code == 400

    confirmed = AuditRequest(
        entries=[
            AuditEntryInput(
                entry_id="e1",
                catalog_id="HK-41421",
                display_name="WARFARIN TAB 1MG",
                ingredient_ids=["ing_warfarin"],
                confirmed_by_user=True,
            ),
            AuditEntryInput(
                entry_id="e2",
                catalog_id="HK-27294",
                display_name="CORDARONE TAB 200MG",
                ingredient_ids=["ing_amiodarone"],
                confirmed_by_user=True,
            ),
            AuditEntryInput(
                entry_id="e3",
                catalog_id="HK-44466",
                display_name="METLOL TAB 50MG",
                ingredient_ids=["ing_metoprolol"],
                confirmed_by_user=True,
            ),
            AuditEntryInput(
                entry_id="e4",
                catalog_id="HK-49649",
                display_name="BETALOC ZOK TAB 25MG",
                ingredient_ids=["ing_metoprolol"],
                confirmed_by_user=True,
            ),
            AuditEntryInput(
                entry_id="ep1",
                catalog_id="00002-4463-30_B5155ACA",
                display_name="NDC 00002-4463-30",
                ingredient_ids=[],
                ndc="00002-4463-30",
                labeler=2,
                product=4463,
                confirmed_by_user=True,
            ),
            AuditEntryInput(
                entry_id="ep2",
                catalog_id="00002-4463-30_B5155ACA",
                display_name="NDC 00002-4463-30",
                ingredient_ids=[],
                ndc="00002-4463-30",
                labeler=2,
                product=4463,
                confirmed_by_user=True,
            ),
        ]
    )
    data = run_audit(confirmed)
    assert data["status"] == "COMPLETE"
    assert any(d["ingredient_id"] == "ing_metoprolol" for d in data["duplicate_ingredients"])
    assert any(dp["type"] == "duplicate_pill" for dp in data["duplicate_products"])
    assert any(f["rule_id"] == "R001" for f in data["findings"])
    assert len(data["unmapped_entries"]) == 2


def test_unseen_pill_enroll_visual_traits_and_custom_audit():
    import base64

    # Create a distinctive synthetic unseen pill crop (bright cyan/blue oval tablet on light grey background)
    img = np.full((200, 260, 3), 185, dtype=np.uint8)
    img[60:140, 50:210] = [40, 145, 220]
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG")
    data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    enroll_res = enroll_custom_pill(
        EnrollCustomPillRequest(
            display_name="Test Unseen Tablet 650",
            ingredient_ids=["acetaminophen", "warfarin sodium"],
            strength="650 MG",
            imprint="TST650",
            crop_data_url=data_url,
        )
    )
    assert enroll_res["status"] == "ENROLLED"
    custom_id = enroll_res["item"]["custom_id"]
    assert enroll_res["item"]["appearance"]["shape"] == "Capsule / Oblong"

    try:
        listed = list_custom_pills()["items"]
        assert any(item["custom_id"] == custom_id for item in listed)

        ref_resp = get_reference_image("custom", custom_id)
        assert Path(ref_resp.path).exists()

        # Slightly perturbed unseen pill photo must match our enrolled embedding even under mediseg_32
        img2 = np.clip(img.astype(np.int32) + 8, 0, 255).astype(np.uint8)
        buf2 = io.BytesIO()
        Image.fromarray(img2).save(buf2, format="JPEG")
        buf2.seek(0)
        res = scan_image(UploadFile(filename="unseen.jpg", file=buf2), catalog="mediseg_32", scan_mode="single_pill")
        assert res["status"] == "OK"
        det = res["detections"][0]
        assert det["appearance"]["shape"] == "Capsule / Oblong"
        assert det["classification_status"] == "CUSTOM_ENROLLED_MATCH"
        assert det["candidates"][0]["catalog_id"] == custom_id
        assert det["candidates"][0]["is_custom"] is True

        # Custom ingredient synonym audit (paracetamol == acetaminophen duplicate + warfarin/amiodarone rule)
        audit_res = run_audit(
            AuditRequest(
                entries=[
                    AuditEntryInput(
                        entry_id="u1",
                        catalog_id=custom_id,
                        display_name="Test Unseen Tablet 650",
                        ingredient_ids=enroll_res["item"]["ingredient_ids"],
                        confirmed_by_user=True,
                    ),
                    AuditEntryInput(
                        entry_id="u2",
                        catalog_id=None,
                        display_name="Dolo 650",
                        ingredient_ids=["paracetamol"],
                        confirmed_by_user=True,
                    ),
                    AuditEntryInput(
                        entry_id="u3",
                        catalog_id="HK-27294",
                        display_name="Cordarone",
                        ingredient_ids=["amiodarone hydrochloride"],
                        confirmed_by_user=True,
                    ),
                ]
            )
        )
        assert any(d["ingredient_id"] == "ing_paracetamol" for d in audit_res["duplicate_ingredients"])
        assert any(f["rule_id"] == "R001" for f in audit_res["findings"])
    finally:
        del_res = remove_custom_pill(custom_id)
        assert del_res["status"] == "DELETED"
