---
title: MediLens Local Polypharmacy Audit
emoji: 💊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# OnDevice-Polypharmacy-Audit

Offline-first prototype for multi-pill detection, Top-5 candidate ranking, explicit human confirmation, and local drug-interaction auditing (**Team 84 — GLA University, Mathura**).

> **Academic Prototype Disclaimer:** Not a clinical or medical device. Model outputs are candidate suggestions requiring explicit user verification against original packaging. Absence of a matched interaction rule never implies a combination is safe.

---

## Architecture & Directory Layout

- `configs/config.yaml` — Paths, quality thresholds, training hyperparameters, and inference settings.
- `src/data/build_mediseg_dataset.py` — Cleans `MEDISEG/32pills`, generates leakage-free 70/15/15 image-level splits + single-pill crops, and builds `local-data/pill_catalog.json` & `local-data/ingredients.json`.
- `src/quality/checker.py` — `QualityChecker` (decodability, resolution, brightness, Laplacian blur check) and deterministic `ImageProcessor`.
- `src/detection/` — `tf_efficientdet_lite0` training (`train.py`), COCO/precision/recall evaluation (`evaluate.py`), anchor decoding & NMS (`postprocess.py`), and LiteRT export (`export.py` $\rightarrow$ `models/detector.tflite`).
- `src/classification/` — `mobilenet_v3_small` crop dataset (`dataset.py`), training (`train.py`), test evaluation & unknown-threshold calibration (`evaluate.py`), and LiteRT export (`export.py` $\rightarrow$ `models/classifier.tflite`).
- `src/rules/audit_engine.py` — `MedicineStore` (confirmation gate) and `InteractionAudit` (duplicate active ingredients + pairwise DailyMed-sourced rules + explicit uncovered-pair reporting).
- `src/inference/` — Unified `ImageScanner` (`pipeline.py`) supporting `mediseg_32` (`.tflite` detector + classifier), `epillid_{40,100,250,648}` (`.pt`), 5-model side-by-side comparison (`compare_rgb()`), visual trait analyzer, and zero-retrain `1024-d` few-shot unseen-pill matching.
- `src/api/server.py` — Local/cloud FastAPI server serving `frontend/` and ML/audit REST endpoints (`/api/scan`, `/api/compare-scan`, `/api/custom-pills/enroll`, `/api/audit`, `/api/models`, `/api/catalog`, `/api/reference/{source}/{item_id}`, `/api/health`).
- `local-data/` — Versioned local JSONs (`pill_catalog.json`, `ingredients.json`, `interaction_rules.json`, `epillid_catalogs/catalog_{40,100,250,648}.json`, `epillid_ndc_metadata.json` with `611/611` OpenFDA/RxNav enriched NDCs, and lightweight `deploy_assets/` thumbnails).
- `evaluation/` — Dataset inventory, detection/classification/end-to-end metrics, unified model comparison (`model_comparison.json`), and confusion matrix.
- `tests/` — Unit, LiteRT pipeline, and FastAPI web integration tests.
- `frontend/` — Offline-first PWA web application (HTML/CSS/ES modules + inline SVG icons + webcam capture + reference pill comparison) connected to `src/api/server.py`.
- `notebooks/` — Earlier ePillID single-pill exploration & scaling notebooks (`1.ipynb`–`4.ipynb`, `05_scaling.ipynb`).

---

## Measured Performance (`MEDISEG 32pills` & `ePillID` Test Splits)

| Component / Catalog | Artifact | Key Test Metrics |
|---|---|---|
| Multi-Pill Detector (`EfficientDet-Lite0`) | `models/detector.tflite` (12.539 MB) | Precision `0.9706`, Recall `0.8874`, mAP@0.5 `0.9643`, mAP@0.5:0.95 `0.8087` |
| `mediseg_32` Classifier (`MobileNetV3-Small`) | `models/classifier.tflite` (5.931 MB) | Top-1 `0.8794`, Top-5 `0.9816`, Macro-F1 `0.8304`, OOD Reject `0.9417` (`thr=0.85`) |
| `epillid_40` Classifier (`MobileNetV3-Small`) | `models/epillid/classifier_40.pt` (6.076 MB) | Top-1 `0.7250`, Top-5 `0.8500`, OOD Reject `0.8583` (`thr=0.80`) |
| `epillid_100` Classifier (`MobileNetV3-Small`) | `models/epillid/classifier_100.pt` (6.310 MB) | Top-1 `0.6300`, Top-5 `0.8300`, OOD Reject `0.8167` (`thr=0.65`) |
| `epillid_250` Classifier (`MobileNetV3-Small`) | `models/epillid/classifier_250.pt` (6.897 MB) | Top-1 `0.6320`, Top-5 `0.8880`, OOD Reject `0.8167` (`thr=0.80`) |
| `epillid_648` Classifier (`MobileNetV3-Small`) | `models/epillid/classifier_648.pt` (8.453 MB) | Top-1 `0.5741`, Top-5 `0.8194`, OOD Reject `0.8167` (`thr=0.90`) |
| End-to-End LiteRT Pipeline (CPU XNNPACK) | `src/inference/pipeline.py` | Detected Top-1 `0.8770`, Top-5 `0.9799`, Mean Latency `94.11 ms` (`p95=133.12 ms`) |

Full details: [docs/model-comparison.md](docs/model-comparison.md), [docs/model-evaluation.md](docs/model-evaluation.md), [docs/architecture.md](docs/architecture.md), [docs/dataset-notes.md](docs/dataset-notes.md), [docs/Team_84_Presentation_Guide.pdf](docs/Team_84_Presentation_Guide.pdf).

---

## Quickstart

```powershell
# 1. Start the local web application (serves frontend + real TFLite ML + audit API)
.\.venv\Scripts\python.exe -m uvicorn src.api.server:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000 in your browser

# 2. Run all tests (quality, confirmation gate, interaction audit, TFLite pipeline, and web API)
.\.venv\Scripts\python.exe -m pytest tests -v

# 3. Run offline CLI scan + simulated user confirmation + audit on an image
.\.venv\Scripts\python.exe -m src.inference.demo_cli --image data\raw\MEDISEG\32pills\images\<image>.jpg --confirm-top1
```

## Live Cloud Deployment (Hugging Face Spaces / Docker)

The repository includes `Dockerfile`, `.dockerignore`, `requirements-deploy.txt` (CPU PyTorch + `ai-edge-litert`), and lightweight `local-data/deploy_assets/` (`< 1 MB` containing held-out samples + `96x96` reference thumbnails for all `32` MEDISEG and `648` ePillID classes). Deploy directly on **Hugging Face Spaces (Docker SDK, Free 16 GB RAM)** on port `7860`:

```bash
docker build -t medilens-local .
docker run -p 7860:7860 medilens-local
```

To rebuild datasets, retrain models, evaluate, and re-export `.tflite` files:

```powershell
.\.venv\Scripts\python.exe -m src.data.build_mediseg_dataset
.\.venv\Scripts\python.exe -m src.classification.train
.\.venv\Scripts\python.exe -m src.classification.evaluate
.\.venv\Scripts\python.exe -m src.classification.export
.\.venv\Scripts\python.exe -m src.detection.train
.\.venv\Scripts\python.exe -m src.detection.evaluate
.\.venv\Scripts\python.exe -m src.detection.export
.\.venv\Scripts\python.exe -m src.inference.benchmark
```
