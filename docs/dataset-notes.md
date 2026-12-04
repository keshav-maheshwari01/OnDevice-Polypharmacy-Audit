# Dataset Inventory & Preparation Notes

## 1. Selected Unified Dataset: MEDISEG (`32pills`)

- **Source directory:** `data/raw/MEDISEG/32pills/` + `data/raw/MEDISEG/metadata.csv`
- **License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`, see `data/raw/MEDISEG/LICENSE`).
- **Why MEDISEG was selected over ePillID for the unified end-to-end pipeline:**
  - `MEDISEG/32pills` provides **8,261 multi-pill images** (`640x640`) with **14,069 bounding boxes** across **32 registered pharmaceutical products** (`HK-*` IDs) — supporting both multi-pill detection and single-pill crop classification on the **same catalog**.
  - `MEDISEG/metadata.csv` maps every `HK-*` product directly to its product name and active ingredients (`ingredients/0`, `ingredients/1`), enabling direct connection to the drug-interaction audit engine without catalog mismatch.
  - Note: `data/raw/epillid` contains US single-pill images (`all_labels.csv`) and has no multi-pill bounding boxes; in this repo, ePillID consumer photos are additionally used as **out-of-catalog unknown samples** during classifier abstention calibration.

## 2. Cleaning & Leakage-Free Splitting (`src/data/build_mediseg_dataset.py`)

- Removed **13 images** with no valid boxes (`empty_annotation_images` recorded in `evaluation/dataset_inventory.json`).
- Dropped **49 boxes** smaller than `12px` in width or height (`min_box_pixels`).
- Verified **0 missing/corrupt files** and **0 MD5 duplicate images** across the remaining **8,248 valid images**.
- **Image-level stratified split (70% / 15% / 15%, `seed=42`)**:
  - `train`: 5,773 images / 9,794 crops & boxes
  - `val`: 1,237 images / 2,104 crops & boxes
  - `test`: 1,238 images / 2,122 crops & boxes
- Because splitting is performed by **source image ID**, no pill crop from a validation/test photograph ever appears in training (`leakage_check_passed: true`).
