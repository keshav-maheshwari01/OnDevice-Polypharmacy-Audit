# System Architecture — OnDevice-Polypharmacy-Audit

## 1. End-to-End Local Pipeline

All image analysis, candidate ranking, medicine storage, and drug-interaction checking run **100% locally** without network calls or cloud uploads.

```text
Input Multi-Pill Photo
        |
        v
QualityChecker (src/quality/checker.py)
  - Decodability, min resolution (224x224)
  - Brightness bounds [35, 245]
  - Blur variance (>= 25.0)
  +-- LOW_QUALITY / UNKNOWN --> Stop & ask user to retake
        | OK
        v
Detector: EfficientDet-Lite0 (models/detector.tflite, 320x320 NHWC)
  - Class-agnostic pill localization
  - Anchor decoding + NMS (src/detection/postprocess.py)
        |
        v
Crop Extraction (10% box padding, RGB)
        |
        v
Classifier: MobileNetV3-Small (models/classifier.tflite, 224x224 NHWC)
  - Ranks Top-5 candidates across 32 MEDISEG catalog pills
  - Applies validation-calibrated unknown threshold
        |
        v
User Review Gate (MedicineStore.confirm)
  - Model suggestions NEVER enter audit automatically
  - User explicitly chooses Confirm / Reject / Unknown
        |
        v
InteractionAudit (src/rules/audit_engine.py)
  - Duplicate active ingredient detection (with salt-form normalization)
  - Pairwise check against local-data/interaction_rules.json
  - Explicit reporting of uncovered pairs + DailyMed sources + review dates
```

## 2. Android / LiteRT Integration Contract

- **Detector (`models/detector.tflite`)**
  - Input: `float32`, shape `[1, 320, 320, 3]` (`NHWC`), RGB normalized via `(pixel / 255.0 - 0.5) / 0.5` to `[-1.0, 1.0]`.
  - Outputs: 5-level BiFPN class logits and box regressions mapped via `models/detector_metadata.json` (`tflite_export.output_mapping`) and decoded against `models/detector_anchors.npy`.
- **Classifier (`models/classifier.tflite`)**
  - Input: `float32`, shape `[1, 224, 224, 3]` (`NHWC`), RGB normalized with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
  - Output: `float32` logits `[1, 32]` matching `class_names` in `models/classifier_metadata.json`.
  - Unknown handling: if `max(softmax(logits)) < unknown_threshold`, mark crop `LOW_CONFIDENCE_UNKNOWN` while still allowing user inspection or manual entry.

## 3. Local Data Schema (`local-data/`)

- `pill_catalog.json`: 32 catalog items (`catalog_id`, `class_index`, `display_name`, `strength`, `ingredient_ids`).
- `ingredients.json`: 27 canonical active ingredients normalized across salt forms (e.g., `frusemide` -> `furosemide`, `metoprolol tartrate` / `metoprolol succinate` -> `metoprolol`).
- `interaction_rules.json`: Curated pairwise rules with `rule_id`, `severity`, `summary`, `source`, `label_id`, `review_date`, and `rule_set_version`.
