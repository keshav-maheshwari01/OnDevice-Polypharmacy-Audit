# Model Evaluation Report — MEDISEG 32-Pill Pipeline

**Team:** Team 84 (GLA University, Mathura)  
**Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (training), CPU XNNPACK LiteRT (inference benchmark)  
**Dataset:** `MEDISEG/32pills` (`CC BY 4.0`, 8,248 valid `640x640` images, 32 product classes, 70/15/15 image-level split)

---

## 1. Pill Detection (`tf_efficientdet_lite0` $\rightarrow$ `models/detector.tflite`)

- **Role:** Class-agnostic pill localization (`320x320` NHWC input, `12.539 MB` `.tflite`).
- **TFLite Parity vs PyTorch:** max absolute difference `0.000008`.
- **Held-out Test Split (1,238 images, IoU=0.50, score threshold=0.35):**
  - **Precision:** `0.9706`
  - **Recall:** `0.8874`
  - **F1:** `0.9272`
  - **mAP@0.5:** `0.9643`
  - **mAP@0.5:0.95:** `0.8087`
  - **False Positives / False Negatives:** `FP = 57`, `FN = 239`
- **Source:** `evaluation/detection_metrics.json`

## 2. Pill Classification & Unknown Handling (`mobilenet_v3_small` $\rightarrow$ `models/classifier.tflite`)

- **Role:** Ranks Top-5 candidate matches from the 32-pill catalog (`224x224` NHWC input, `5.931 MB` `.tflite`).
- **TFLite Parity vs PyTorch:** max absolute difference `0.000005`.
- **Held-out Test Split (2,122 single-pill crops):**
  - **Top-1 Accuracy:** `0.8794`
  - **Top-5 Accuracy:** `0.9816`
  - **Macro-F1:** `0.8304`
- **Out-of-Catalog Unknown Calibration:**
  - Calibrated on validation crops + `120` out-of-catalog `ePillID` consumer pill photos.
  - Selected softmax threshold: **`0.85`**
  - **Accepted In-Catalog Top-1 Accuracy:** `0.9894` (abstention rate `0.4675` — abstained crops still present Top-5 suggestions flagged `LOW_CONFIDENCE_UNKNOWN` for human review)
  - **OOD Unknown Rejection Rate:** `0.9417` (`94.17%`)
- **Source:** `evaluation/classification_metrics.json`, `evaluation/classification_confusion_matrix.csv`

## 3. End-to-End LiteRT (`.tflite`) Pipeline Benchmark

Evaluated on the `100` densest multi-pill test images (`97` passed `QualityChecker`, containing `565` ground-truth pills; `3` rejected as `LOW_QUALITY` prior to inference):

- **Detected Pill Match Recall (IoU $\ge 0.50$):** `0.7912` (`447 / 565`)
- **End-to-End Top-1 on Detected Pills:** `0.8770`
- **End-to-End Top-5 on Detected Pills:** `0.9799`
- **CPU XNNPACK Latency:**
  - Detector mean: `47.27 ms`
  - Classifier (all crops per image) mean: `27.89 ms`
  - Total end-to-end mean: `94.11 ms` (`p95 = 133.12 ms`)
- **Source:** `evaluation/end_to_end_benchmark.json`
