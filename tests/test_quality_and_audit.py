"""Unit tests for QualityChecker, MedicineStore, and InteractionAudit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.data.build_mediseg_dataset import build_local_catalog_files, normalize_ingredient
from src.quality.checker import QualityChecker, QualityStatus
from src.rules.audit_engine import ConfirmedMedicineEntry, InteractionAudit, MedicineStore

ROOT = Path(__file__).resolve().parents[1]
METADATA_CSV = ROOT / "data" / "raw" / "MEDISEG" / "metadata.csv"
RULES_JSON = ROOT / "local-data" / "interaction_rules.json"


@pytest.fixture()
def local_store_and_audit(tmp_path: Path):
    build_local_catalog_files(METADATA_CSV, tmp_path)
    store = MedicineStore(tmp_path / "pill_catalog.json")
    audit = InteractionAudit(tmp_path / "ingredients.json", RULES_JSON)
    return store, audit


def test_quality_checker_detects_dark_blurry_small_and_valid():
    checker = QualityChecker()

    # Too small
    small = np.full((100, 100, 3), 128, dtype=np.uint8)
    assert checker.check_array(small).status == QualityStatus.LOW_QUALITY

    # Too dark
    dark = np.full((320, 320, 3), 10, dtype=np.uint8)
    res_dark = checker.check_array(dark)
    assert res_dark.status == QualityStatus.LOW_QUALITY
    assert "too_dark" in res_dark.reasons

    # Sharp 288x216 image (like ePillID TL 20 studio photo) must pass -> OK
    y, x = np.indices((216, 288))
    pattern = (((x // 8) + (y // 8)) % 2 * 180 + 40).astype(np.uint8)
    valid = np.stack([pattern, pattern, pattern], axis=-1)
    res_ok = checker.check_array(valid)
    assert res_ok.status == QualityStatus.OK
    assert res_ok.reasons == []


def test_salt_form_normalization():
    assert normalize_ingredient("frusemide") == ("ing_furosemide", "furosemide")
    assert normalize_ingredient("metoprolol tartrate (as metoprolol succinate)") == (
        "ing_metoprolol",
        "metoprolol",
    )


def test_store_enforces_explicit_confirmation(local_store_and_audit):
    store, audit = local_store_and_audit

    # Unconfirmed prediction must be rejected
    rejected = store.confirm("HK-41421", user_confirmed=False, decision="confirm")
    assert rejected.status == "INVALID"
    assert store.list_entries() == []

    # Marked unknown must not enter store
    unknown = store.confirm("HK-41421", user_confirmed=True, decision="unknown")
    assert unknown.status == "UNKNOWN"
    assert store.list_entries() == []

    # Unconfirmed entry passed directly to audit must raise
    fake_unconfirmed = ConfirmedMedicineEntry(
        entry_id="e1",
        catalog_id="HK-41421",
        display_name="WARFARIN",
        ingredient_ids=["ing_warfarin"],
        confirmed_by_user=False,
    )
    with pytest.raises(ValueError):
        audit.check([fake_unconfirmed])


def test_audit_detects_interactions_duplicates_and_uncovered_pairs(local_store_and_audit):
    store, audit = local_store_and_audit

    # Confirm Warfarin + Amiodarone + two Metoprolol brands + Pantoprazole
    assert store.confirm("HK-41421", user_confirmed=True).status == "SAVED"  # warfarin
    assert store.confirm("HK-27294", user_confirmed=True).status == "SAVED"  # amiodarone
    assert store.confirm("HK-44466", user_confirmed=True).status == "SAVED"  # metoprolol tartrate
    assert store.confirm("HK-49649", user_confirmed=True).status == "SAVED"  # metoprolol succinate
    assert store.confirm("HK-65248", user_confirmed=True).status == "SAVED"  # pantoprazole

    report = audit.check(store.list_entries())
    assert report["status"] == "COMPLETE"
    assert report["rule_set_version"] == "mediseg-dailymed-rules-v1.0"

    # Duplicate metoprolol caught across different brand names
    dup_ids = [d["ingredient_id"] for d in report["duplicate_ingredients"]]
    assert "ing_metoprolol" in dup_ids

    # Warfarin + Amiodarone and Amiodarone + Metoprolol matched with DailyMed source & review_date
    rule_ids = {f["rule_id"] for f in report["findings"]}
    assert "R001" in rule_ids
    assert "R007" in rule_ids
    for finding in report["findings"]:
        assert finding["source"]
        assert finding["review_date"]

    # Uncovered pair (e.g., metoprolol + pantoprazole) explicitly reported
    assert len(report["uncovered_pairs"]) > 0


def test_audit_reports_uncovered_when_no_rules_match(local_store_and_audit):
    store, audit = local_store_and_audit
    store.confirm("HK-65248", user_confirmed=True)  # pantoprazole
    store.confirm("HK-43821", user_confirmed=True)  # zopiclone

    report = audit.check(store.list_entries())
    assert report["status"] == "UNCOVERED"
    assert report["findings"] == []
    assert report["duplicate_ingredients"] == []
    assert len(report["uncovered_pairs"]) == 1
