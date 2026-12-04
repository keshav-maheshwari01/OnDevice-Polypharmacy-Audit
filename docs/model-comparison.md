# Model Comparison & Unified Architecture (`MEDISEG` vs `ePillID`)

Generated from measured metrics in `evaluation/model_comparison.json`, `evaluation/classification_metrics.json`, `evaluation/detection_metrics.json`, and `evaluation/end_to_end_benchmark.json`.

## 1. Side-by-Side Measured Comparison

| Model / Catalog | Classes | Val Top-1 | Val Top-5 | Test Top-1 | Test Top-5 | Calibrated Unknown Threshold | Test Abstention @ Thr | Cross-Dataset OOD Rejection @ Thr | Artifact Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`mediseg_32` Classifier** (`MobileNetV3-Small` `.tflite`) | 32 | `0.8826` | `0.9772` | `0.8794` | `0.9816` | `0.85` | `0.4675` | `0.9417` (on ePillID crops) | `5.931 MB` |
| **`epillid_40` Classifier** (`MobileNetV3-Small` `.pt`) | 40 | `0.8250` | `0.9250` | `0.7250` | `0.8500` | `0.80` | `0.4250` | `0.8583` (on MEDISEG crops) | `6.076 MB` |
| **`epillid_100` Classifier** (`MobileNetV3-Small` `.pt`) | 100 | `0.7000` | `0.8800` | `0.6300` | `0.8300` | `0.65` | `0.3800` | `0.8167` (on MEDISEG crops) | `6.310 MB` |
| **`epillid_250` Classifier** (`MobileNetV3-Small` `.pt`) | 250 | `0.6080` | `0.8080` | `0.6320` | `0.8880` | `0.80` | `0.4480` | `0.8167` (on MEDISEG crops) | `6.897 MB` |
| **`epillid_648` Classifier** (`MobileNetV3-Small` `.pt`) | 648 | `0.5602` | `0.8534` | `0.5741` | `0.8194` | `0.90` | `0.6219` | `0.8167` (on MEDISEG crops) | `8.453 MB` |

### Detection & End-to-End Pipeline (`mediseg_32`)

- **Detector (`tf_efficientdet_lite0` `.tflite`, `12.539 MB`):** Test Precision `0.9706`, Recall `0.8874`, F1 `0.9272`, mAP@0.5 `0.9643`, mAP@0.5:0.95 `0.8087`.
- **Classifier (`mobilenet_v3_small` `.tflite`, `5.931 MB`):** Test Macro-F1 `0.8304`, Accepted Top-1 Accuracy at `0.85` threshold `0.9894`.
- **End-to-End CPU XNNPACK Benchmark (`97` multi-pill test images, `565` GT pills):** Detected pill Top-1 `0.8770`, Top-5 `0.9799`, mean latency `94.11 ms` (`p95 = 133.12 ms`).

---

## 2. Strengths & Gaps Found

### Strengths of the MEDISEG Pipeline
- Multi-pill bounding-box detection (`EfficientDet-Lite0`) + per-crop classification (`MobileNetV3-Small` `.tflite`).
- High in-distribution Top-1 (`0.8794`), Top-5 (`0.9816`), and OOD rejection (`0.9417`).
- Full ingredient + DailyMed rule-based polypharmacy audit (`local-data/ingredients.json`, `local-data/interaction_rules.json`) with salt-form normalization and explicit human confirmation gate.

### Strengths of the `pillid.zip` ePillID Pipeline
- Broad US prescription/OTC pill coverage up to `648` NDC product classes (`catalog_40.json`, `catalog_100.json`, `catalog_250.json`, `catalog_648.json`) with reference pill images (`data/raw/epillid/classification_data/segmented_nih_pills_224/`).
- Works directly on single-pill close-up photos (`288x216` NIH/ePillID images such as `TL 20`).

### Problems Fixed in the Unified System
1. **Low-resolution rejection on valid `288x216` single-pill images:** `configs/config.yaml` and `src/quality/checker.py` previously required `min_height: 224`, blocking sharp `288x216` close-up pill photos (`resolution_too_low`). Updated to `min_width: 128`, `min_height: 128`, `min_blur_variance: 15.0`, plus `ImageOps.exif_transpose()` orientation normalization.
2. **Domain mismatch & missing ePillID integration:** Integrated `models/epillid/classifier_{40,100,250,648}.pt`, `local-data/epillid_catalogs/catalog_{40,100,250,648}.json`, and `/api/reference/{source}/{item_id}` into `src/inference/pipeline.py` and `src/api/server.py`, allowing `catalog` (`mediseg_32`, `epillid_40`, `epillid_100`, `epillid_250`, `epillid_648`) and `scan_mode` (`auto`, `multi_pill`, `single_pill`).
3. **Single-pill full-image fallback:** When `scan_mode=single_pill` or when the multi-pill detector finds zero boxes in `scan_mode=auto`, `ImageScanner` classifies the clean single-pill crop directly instead of returning an empty detection list.
4. **NDC / product-level duplicate auditing:** `src/rules/audit_engine.py` now inspects `ndc`, `labeler`, and `product` fields alongside `active_ingredients` so ePillID entries produce `duplicate_products` (`duplicate_pill` / `same_product`) and explicit `unmapped_entries` notices rather than silently appearing safe.
5. **Offline UI & notebook bugfixes:** Replaced external `unpkg.com` icon dependencies with inline SVGs (`frontend/js/icons.js`), added camera capture + PWA manifest/service worker + side-by-side reference thumbnails, fixed `val1`/`val5` key lookups in `notebooks/05_scaling.ipynb`, and guarded `wrong[19]` indexing in `notebooks/3.ipynb`.
