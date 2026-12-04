"""End-to-end offline inference pipeline supporting MEDISEG LiteRT (.tflite) & ePillID catalogs."""

from __future__ import annotations

import base64
import gc
import io
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image

try:
    from ai_edge_litert.interpreter import Interpreter as TFLiteInterpreter
except ImportError:
    import tensorflow as tf

    TFLiteInterpreter = tf.lite.Interpreter

from src.detection.postprocess import decode_efficientdet_outputs
from src.quality.checker import ImageProcessor, QualityChecker, QualityConfig, QualityStatus

EPILLID_SIZES = (40, 100, 250, 648)


def _color_name_from_hsv(h: float, s: float, v: float) -> str:
    if v < 60:
        return "Dark / Charcoal"
    if s < 36:
        if v >= 185:
            return "White"
        if v >= 120:
            return "Off-White / Light Grey"
        return "Grey"
    if h < 10 or h >= 165:
        return "Pink" if (s < 135 and v > 165) else "Red / Coral"
    if h < 22:
        return "Orange / Brown"
    if h < 36:
        return "Yellow / Tan"
    if h < 82:
        return "Green"
    if h < 130:
        return "Blue / Teal"
    return "Purple / Lavender"


def describe_pill_appearance(rgb_crop: np.ndarray) -> dict[str, Any]:
    """Extracts offline visual traits (color, shape, aspect ratio) for unseen pills."""
    h, w = rgb_crop.shape[:2]
    if h < 8 or w < 8:
        return {"color": "Unknown", "shape": "Unknown", "aspect_ratio": 1.0, "size_px": [int(w), int(h)]}

    # Estimate background from outer 10% border, isolate foreground object in center
    border = np.concatenate(
        [rgb_crop[: max(1, h // 10), :, :].reshape(-1, 3), rgb_crop[-max(1, h // 10) :, :, :].reshape(-1, 3)],
        axis=0,
    )
    bg_med = np.median(border, axis=0)
    dist = np.linalg.norm(rgb_crop.astype(np.float32) - bg_med[None, None, :], axis=2)
    mask = (dist > 22.0).astype(np.uint8)

    # Focus on center region if segmentation is noisy or empty
    if int(mask.sum()) < max(25, (h * w) // 25):
        cy1, cy2 = h // 4, max(h // 4 + 1, (3 * h) // 4)
        cx1, cx2 = w // 4, max(w // 4 + 1, (3 * w) // 4)
        fg_pixels = rgb_crop[cy1:cy2, cx1:cx2].reshape(-1, 3)
        aspect = round(max(h, w) / max(1.0, min(h, w)), 2)
    else:
        fg_pixels = rgb_crop[mask > 0]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            _, _, bw, bh = cv2.boundingRect(largest)
            aspect = round(max(bw, bh) / max(1.0, min(bw, bh)), 2)
        else:
            aspect = round(max(h, w) / max(1.0, min(h, w)), 2)

    fg_med_rgb = np.median(fg_pixels, axis=0).astype(np.uint8).reshape(1, 1, 3)
    hsv = cv2.cvtColor(fg_med_rgb, cv2.COLOR_RGB2HSV)[0, 0]
    color_name = _color_name_from_hsv(float(hsv[0]), float(hsv[1]), float(hsv[2]))

    if aspect <= 1.22:
        shape = "Round"
    elif aspect <= 1.75:
        shape = "Oval / Almond"
    else:
        shape = "Capsule / Oblong"

    return {
        "color": color_name,
        "shape": shape,
        "aspect_ratio": aspect,
        "size_px": [int(w), int(h)],
    }


class ImageScanner:
    """Runs offline quality check, pill localization, and catalog candidate ranking."""

    def __init__(self, config_path: str | Path = "configs/config.yaml") -> None:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        cfg_path = Path(config_path).resolve()
        self.root_dir = cfg_path.parent.parent
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        self.cfg = cfg

        q_cfg = cfg["quality"]
        self.quality_checker = QualityChecker(
            QualityConfig(
                min_width=int(q_cfg["min_width"]),
                min_height=int(q_cfg["min_height"]),
                min_brightness=float(q_cfg["min_brightness"]),
                max_brightness=float(q_cfg["max_brightness"]),
                min_blur_variance=float(q_cfg["min_blur_variance"]),
            )
        )

        models_dir = self.root_dir / cfg["paths"]["models_dir"]
        local_data_dir = self.root_dir / cfg["paths"]["local_data_root"]
        eval_dir = self.root_dir / cfg["paths"]["evaluation_dir"]

        self.det_meta = json.loads((models_dir / "detector_metadata.json").read_text(encoding="utf-8"))
        self.cls_meta = json.loads((models_dir / "classifier_metadata.json").read_text(encoding="utf-8"))
        self.catalog = json.loads((local_data_dir / "pill_catalog.json").read_text(encoding="utf-8"))
        self.catalog_by_id = {item["catalog_id"]: item for item in self.catalog["items"]}

        self.anchors = np.load(models_dir / "detector_anchors.npy")
        self.det_interpreter = TFLiteInterpreter(model_path=str(models_dir / "detector.tflite"))
        self.det_interpreter.allocate_tensors()
        self.det_in = self.det_interpreter.get_input_details()[0]
        self.det_outs = self.det_interpreter.get_output_details()

        self.cls_interpreter = TFLiteInterpreter(model_path=str(models_dir / "classifier.tflite"))
        self.cls_interpreter.allocate_tensors()
        self.cls_in = self.cls_interpreter.get_input_details()[0]
        self.cls_out = self.cls_interpreter.get_output_details()[0]

        self.det_size = int(cfg["detection"]["input_size"])
        self.cls_size = int(cfg["classification"]["input_size"])
        self.score_threshold = float(cfg["detection"]["score_threshold"])
        self.nms_iou_threshold = float(cfg["detection"]["nms_iou_threshold"])
        self.top_k = int(cfg["classification"]["top_k"])
        self.unknown_threshold = float(
            self.cls_meta.get("unknown_threshold", cfg["classification"]["default_unknown_threshold"])
        )
        self.crop_padding = float(cfg["dataset"]["crop_padding_ratio"])

        # Optional ePillID catalogs + calibrated thresholds (lazy-loaded PyTorch models)
        self.epillid_models_dir = self.root_dir / cfg["paths"].get("epillid_models_dir", "models/epillid")
        self.epillid_catalogs_dir = self.root_dir / cfg["paths"].get("epillid_catalogs_dir", "local-data/epillid_catalogs")
        self.epillid_catalogs: dict[int, list[dict[str, Any]]] = {}
        for n in EPILLID_SIZES:
            cat_p = self.epillid_catalogs_dir / f"catalog_{n}.json"
            if cat_p.exists():
                self.epillid_catalogs[n] = json.loads(cat_p.read_text(encoding="utf-8"))

        self.comparison_metrics: dict[str, Any] = {}
        comp_path = eval_dir / "model_comparison.json"
        if comp_path.exists():
            self.comparison_metrics = json.loads(comp_path.read_text(encoding="utf-8"))

        self._epillid_torch_models: dict[int, Any] = {}
        self._torch = None

        # Zero-retrain few-shot memory for user-enrolled unseen pills
        self.custom_pills_path = local_data_dir / "custom_pills.json"
        self.custom_refs_dir = local_data_dir / "custom_refs"
        self.custom_pills: list[dict[str, Any]] = []
        self._load_custom_pills()

    def _load_custom_pills(self) -> None:
        if self.custom_pills_path.exists():
            try:
                data = json.loads(self.custom_pills_path.read_text(encoding="utf-8"))
                self.custom_pills = list(data.get("items", [])) if isinstance(data, dict) else []
            except Exception:
                self.custom_pills = []
        else:
            self.custom_pills = []

    def _save_custom_pills(self) -> None:
        self.custom_pills_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": "1.0", "items": self.custom_pills}
        self.custom_pills_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def list_custom_pills(self) -> list[dict[str, Any]]:
        """Returns enrolled unseen pills without heavy raw embedding arrays."""
        return [
            {k: v for k, v in item.items() if k != "embedding"}
            for item in self.custom_pills
        ]

    @staticmethod
    def _square_pad_rgb(rgb_crop: np.ndarray) -> np.ndarray:
        h, w = rgb_crop.shape[:2]
        if abs(h - w) <= max(h, w) * 0.08:
            return rgb_crop
        side = max(h, w)
        border = np.concatenate([rgb_crop[0, :], rgb_crop[-1, :], rgb_crop[:, 0], rgb_crop[:, -1]], axis=0)
        bg = np.median(border, axis=0).astype(np.uint8)
        square = np.empty((side, side, 3), dtype=np.uint8)
        square[:, :] = bg
        y_off = (side - h) // 2
        x_off = (side - w) // 2
        square[y_off : y_off + h, x_off : x_off + w] = rgb_crop
        return square

    def _extract_embedding(self, rgb_crop: np.ndarray) -> np.ndarray:
        """Extracts an L2-normalized 1024-d MobileNetV3-Small embedding for few-shot matching."""
        # Prefer the 648-class pill backbone when available; fall back to any available ePillID backbone.
        backbone_n = next(
            (n for n in (648, 250, 100, 40) if (self.epillid_models_dir / f"classifier_{n}.pt").exists()),
            None,
        )
        if backbone_n is not None:
            model = self._get_epillid_model(backbone_n)
        else:
            if self._torch is None:
                import torch
                self._torch = torch
            from torchvision.models import mobilenet_v3_small
            model = mobilenet_v3_small(weights=None)
            model.eval()

        sq = self._square_pad_rgb(rgb_crop)
        chw = ImageProcessor.preprocess_classifier(sq, size=self.cls_size)
        tensor = self._torch.from_numpy(chw[None, ...])
        with self._torch.no_grad():
            feat = model.avgpool(model.features(tensor)).flatten(1)
            emb = model.classifier[2](model.classifier[1](model.classifier[0](feat)))[0].cpu().numpy()
        norm = float(np.linalg.norm(emb))
        return (emb / norm).astype(np.float32) if norm > 1e-8 else emb.astype(np.float32)

    def enroll_custom_pill(
        self,
        rgb_crop: np.ndarray,
        display_name: str,
        ingredient_ids: list[str],
        strength: str = "",
        imprint: str = "",
        form: str = "Tablet",
    ) -> dict[str, Any]:
        """Registers an unseen pill's visual embedding and reference image locally."""
        clean_name = display_name.strip()
        if not clean_name:
            raise ValueError("display_name is required to enroll an unseen pill.")

        custom_id = f"CUSTOM-{uuid.uuid4().hex[:8].upper()}"
        self.custom_refs_dir.mkdir(parents=True, exist_ok=True)
        sq = self._square_pad_rgb(rgb_crop)
        ref_path = self.custom_refs_dir / f"{custom_id}.jpg"
        Image.fromarray(sq).save(ref_path, format="JPEG", quality=92)

        emb = self._extract_embedding(rgb_crop)
        appearance = describe_pill_appearance(rgb_crop)
        entry = {
            "custom_id": custom_id,
            "display_name": clean_name,
            "ingredient_ids": [i.strip() for i in ingredient_ids if i.strip()],
            "strength": strength.strip(),
            "imprint": imprint.strip(),
            "form": form.strip() or "Tablet",
            "appearance": appearance,
            "ref_path": str(ref_path.relative_to(self.root_dir)).replace("\\", "/"),
            "ref_url": f"/api/reference/custom/{custom_id}",
            "embedding": [round(float(v), 6) for v in emb.tolist()],
        }
        self.custom_pills.append(entry)
        self._save_custom_pills()
        return {k: v for k, v in entry.items() if k != "embedding"}

    def delete_custom_pill(self, custom_id: str) -> bool:
        before = len(self.custom_pills)
        self.custom_pills = [p for p in self.custom_pills if p.get("custom_id") != custom_id]
        if len(self.custom_pills) == before:
            return False
        ref_file = self.custom_refs_dir / f"{custom_id}.jpg"
        if ref_file.exists():
            ref_file.unlink(missing_ok=True)
        self._save_custom_pills()
        return True

    def _match_custom_pills(self, rgb_crop: np.ndarray, top_k: int = 3) -> list[dict[str, Any]]:
        if not self.custom_pills:
            return []
        emb = self._extract_embedding(rgb_crop)
        scored: list[tuple[float, dict[str, Any]]] = []
        for item in self.custom_pills:
            stored = np.asarray(item.get("embedding", []), dtype=np.float32)
            if stored.shape != emb.shape:
                continue
            sim = float(np.clip(np.dot(emb, stored), 0.0, 1.0))
            scored.append((sim, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        matches = []
        for sim, item in scored[:top_k]:
            if sim < 0.72:
                continue
            matches.append(
                {
                    "catalog_id": item["custom_id"],
                    "display_name": item["display_name"],
                    "strength": item.get("strength", ""),
                    "imprint": item.get("imprint", ""),
                    "ingredient_ids": item.get("ingredient_ids", []),
                    "ref_url": f"/api/reference/custom/{item['custom_id']}",
                    "score": round(sim, 4),
                    "is_custom": True,
                }
            )
        return matches

    def _classify_crop_with_open_set(self, crop: np.ndarray, catalog: str) -> tuple[dict[str, Any], float, dict[str, Any]]:
        appearance = describe_pill_appearance(crop)
        if catalog == "mediseg_32":
            ranked, active_thr = self._rank_mediseg_tflite(crop)
        else:
            ranked, active_thr = self._rank_epillid_torch(crop, int(catalog.split("_")[1]))

        custom_matches = self._match_custom_pills(crop)
        if custom_matches:
            top_closed_score = ranked["candidates"][0]["score"] if ranked["candidates"] else 0.0
            top_custom_score = custom_matches[0]["score"]
            if ranked["status"] == "LOW_CONFIDENCE_UNKNOWN" or top_custom_score >= top_closed_score:
                existing_ids = {c["catalog_id"] for c in custom_matches}
                merged = list(custom_matches) + [c for c in ranked["candidates"] if c["catalog_id"] not in existing_ids]
                ranked["candidates"] = merged[: self.top_k]
                if top_custom_score >= 0.76:
                    ranked["status"] = "CUSTOM_ENROLLED_MATCH"
        return ranked, active_thr, appearance

    def available_catalogs(self) -> list[str]:
        cats = ["mediseg_32"]
        for n in EPILLID_SIZES:
            if n in self.epillid_catalogs and (self.epillid_models_dir / f"classifier_{n}.pt").exists():
                cats.append(f"epillid_{n}")
        return cats

    def _get_epillid_model(self, n: int):
        if self._torch is None:
            import torch
            self._torch = torch
        if n in self._epillid_torch_models:
            return self._epillid_torch_models[n]
        from torchvision.models import mobilenet_v3_small

        if os.environ.get("LOW_RAM_MODE", "").strip() == "1" and self._epillid_torch_models:
            self._epillid_torch_models.clear()
            gc.collect()

        model = mobilenet_v3_small(weights=None)
        model.classifier[3] = self._torch.nn.Linear(1024, n)
        ckpt_path = self.epillid_models_dir / f"classifier_{n}.pt"
        state = self._torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        self._epillid_torch_models[n] = model
        return model

    def _run_detector_tflite(self, rgb_image: np.ndarray) -> list[dict[str, Any]]:
        orig_h, orig_w = rgb_image.shape[:2]
        chw, scale_x, scale_y = ImageProcessor.preprocess_detector(rgb_image, size=self.det_size)
        batch = chw[None, ...]
        det_layout = self.det_meta["tflite_export"]["input_layout"]
        if det_layout == "NHWC":
            batch = np.transpose(batch, (0, 2, 3, 1)).astype(np.float32)

        self.det_interpreter.set_tensor(self.det_in["index"], batch)
        self.det_interpreter.invoke()

        raw_tensors = [self.det_interpreter.get_tensor(d["index"]) for d in self.det_outs]
        mapping = {item["name"]: item["tflite_tensor_index"] for item in self.det_meta["tflite_export"]["output_mapping"]}
        class_outputs = [raw_tensors[mapping[f"cls_{i}"]] for i in range(5)]
        box_outputs = [raw_tensors[mapping[f"box_{i}"]] for i in range(5)]

        return decode_efficientdet_outputs(
            class_outputs=class_outputs,
            box_outputs=box_outputs,
            anchor_boxes_yxyx=self.anchors,
            num_classes=1,
            score_threshold=self.score_threshold,
            nms_iou_threshold=self.nms_iou_threshold,
            max_det_per_image=50,
            scale_x=scale_x,
            scale_y=scale_y,
            orig_w=orig_w,
            orig_h=orig_h,
            channels_last=(det_layout == "NHWC"),
        )

    def _rank_mediseg_tflite(self, rgb_crop: np.ndarray) -> tuple[dict[str, Any], float]:
        chw = ImageProcessor.preprocess_classifier(rgb_crop, size=self.cls_size)
        batch = chw[None, ...]
        cls_layout = self.cls_meta["tflite_export"]["input_layout"]
        if cls_layout == "NHWC":
            batch = np.transpose(batch, (0, 2, 3, 1)).astype(np.float32)

        self.cls_interpreter.set_tensor(self.cls_in["index"], batch)
        self.cls_interpreter.invoke()
        logits = self.cls_interpreter.get_tensor(self.cls_out["index"])[0]
        shifted = logits - np.max(logits)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores)

        top_indices = np.argsort(-probs)[: self.top_k]
        class_names: list[str] = self.cls_meta["class_names"]

        candidates = []
        for idx in top_indices:
            cid = class_names[int(idx)]
            item = self.catalog_by_id[cid]
            candidates.append(
                {
                    "catalog_id": cid,
                    "display_name": item["display_name"],
                    "strength": item.get("strength", ""),
                    "ingredient_ids": item["ingredient_ids"],
                    "ref_url": f"/api/reference/mediseg/{cid}",
                    "score": round(float(probs[int(idx)]), 4),
                }
            )

        thr = self.unknown_threshold
        top1_score = candidates[0]["score"] if candidates else 0.0
        status = "CANDIDATES_AVAILABLE" if top1_score >= thr else "LOW_CONFIDENCE_UNKNOWN"
        return {"status": status, "candidates": candidates}, thr

    def _rank_epillid_torch(self, rgb_crop: np.ndarray, n: int) -> tuple[dict[str, Any], float]:
        model = self._get_epillid_model(n)
        rgb_crop = self._square_pad_rgb(rgb_crop)
        chw = ImageProcessor.preprocess_classifier(rgb_crop, size=self.cls_size)
        tensor = self._torch.from_numpy(chw[None, ...])
        with self._torch.no_grad():
            logits = model(tensor)
            probs = self._torch.softmax(logits, dim=1)[0].cpu().numpy()

        top_indices = np.argsort(-probs)[: self.top_k]
        cat_items = self.epillid_catalogs[n]
        candidates = []
        for idx in top_indices:
            meta = cat_items[int(idx)]
            cid = meta["id"]
            drug_name = str(meta.get("drug_name") or "").strip()
            display_name = f"{drug_name} · NDC {meta['ndc']}" if drug_name else f"NDC {meta['ndc']}"
            candidates.append(
                {
                    "catalog_id": cid,
                    "display_name": display_name,
                    "drug_name": drug_name,
                    "ndc": meta["ndc"],
                    "labeler": meta["labeler"],
                    "product": meta["product"],
                    "strength": meta.get("strength", ""),
                    "form": meta.get("form", ""),
                    "active_ingredients": meta.get("active_ingredients", []),
                    "ingredient_ids": meta.get("ingredient_ids", []),
                    "ref_url": f"/api/reference/epillid/{cid}",
                    "score": round(float(probs[int(idx)]), 4),
                }
            )

        thr = float(self.comparison_metrics.get(f"epillid_{n}", {}).get("calibrated_threshold", 0.50))
        top1_score = candidates[0]["score"] if candidates else 0.0
        status = "CANDIDATES_AVAILABLE" if top1_score >= thr else "LOW_CONFIDENCE_UNKNOWN"
        return {"status": status, "candidates": candidates}, thr

    @staticmethod
    def _encode_crop_data_url(rgb_crop: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(rgb_crop).save(buf, format="JPEG", quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    def scan_rgb(
        self,
        rgb: np.ndarray,
        include_crops_b64: bool = False,
        catalog: str = "mediseg_32",
        scan_mode: str = "auto",
    ) -> dict[str, Any]:
        if catalog not in self.available_catalogs():
            raise ValueError(f"Unsupported catalog '{catalog}'. Available: {self.available_catalogs()}")
        if scan_mode not in ("auto", "multi_pill", "single_pill"):
            raise ValueError("scan_mode must be 'auto', 'multi_pill', or 'single_pill'.")

        t0 = time.perf_counter()
        quality_report = self.quality_checker.check_array(rgb)
        if quality_report.status != QualityStatus.OK:
            return {
                "status": quality_report.status.value,
                "catalog": catalog,
                "scan_mode": scan_mode,
                "quality": quality_report.to_dict(),
                "detections": [],
                "timing_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        orig_h, orig_w = rgb.shape[:2]
        t_det0 = time.perf_counter()
        boxes: list[dict[str, Any]] = []
        crop_source = "detector"

        # Tight single-pill studio crops (e.g., 224x224 or 288x216 ePillID images) classify directly in auto mode
        if scan_mode == "single_pill" or (
            scan_mode == "auto" and catalog.startswith("epillid_") and max(orig_w, orig_h) <= 320
        ):
            boxes = [{"box": [0.0, 0.0, float(orig_w), float(orig_h)], "score": 1.0}]
            crop_source = "full_image"
        else:
            boxes = self._run_detector_tflite(rgb)
            if not boxes and scan_mode == "auto":
                boxes = [{"box": [0.0, 0.0, float(orig_w), float(orig_h)], "score": 1.0}]
                crop_source = "full_image_fallback"

        det_ms = (time.perf_counter() - t_det0) * 1000.0

        t_cls0 = time.perf_counter()
        results = []
        active_thr = self.unknown_threshold
        for idx, det in enumerate(boxes):
            if crop_source == "detector":
                crop = ImageProcessor.crop_box(rgb, det["box"], padding_ratio=self.crop_padding)
            else:
                crop = rgb

            ranked, active_thr, appearance = self._classify_crop_with_open_set(crop, catalog)

            x1, y1, x2, y2 = det["box"]
            box_pct = [
                round(100.0 * x1 / max(1, orig_w), 2),
                round(100.0 * y1 / max(1, orig_h), 2),
                round(100.0 * (x2 - x1) / max(1, orig_w), 2),
                round(100.0 * (y2 - y1) / max(1, orig_h), 2),
            ]
            item: dict[str, Any] = {
                "crop_id": f"PILL_{idx + 1:03d}",
                "box": det["box"],
                "box_pct": box_pct,
                "detection_score": det["score"],
                "crop_source": crop_source,
                "appearance": appearance,
                "classification_status": ranked["status"],
                "candidates": ranked["candidates"],
            }
            if include_crops_b64:
                item["crop_data_url"] = self._encode_crop_data_url(crop)
            results.append(item)
        cls_ms = (time.perf_counter() - t_cls0) * 1000.0

        overall_status = "OK" if results else "UNKNOWN"
        return {
            "status": overall_status,
            "catalog": catalog,
            "scan_mode": scan_mode,
            "crop_source": crop_source,
            "image_size": {"width": int(orig_w), "height": int(orig_h)},
            "quality": quality_report.to_dict(),
            "unknown_threshold": active_thr,
            "detections": results,
            "timing_ms": {
                "total": round((time.perf_counter() - t0) * 1000.0, 2),
                "detector": round(det_ms, 2),
                "classifier_all_crops": round(cls_ms, 2),
            },
        }

    def scan(
        self,
        image_path: str | Path,
        include_crops_b64: bool = False,
        catalog: str = "mediseg_32",
        scan_mode: str = "auto",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        quality_report = self.quality_checker.check_path(image_path)
        if quality_report.status != QualityStatus.OK:
            return {
                "status": quality_report.status.value,
                "catalog": catalog,
                "scan_mode": scan_mode,
                "quality": quality_report.to_dict(),
                "detections": [],
                "timing_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        rgb = ImageProcessor.load_rgb(image_path)
        return self.scan_rgb(
            rgb,
            include_crops_b64=include_crops_b64,
            catalog=catalog,
            scan_mode=scan_mode,
        )

    def compare_rgb(
        self,
        rgb: np.ndarray,
        scan_mode: str = "auto",
        include_crops_b64: bool = True,
    ) -> dict[str, Any]:
        """Runs every available catalog model on the same input image for live comparison."""
        if scan_mode not in ("auto", "multi_pill", "single_pill"):
            raise ValueError("scan_mode must be 'auto', 'multi_pill', or 'single_pill'.")

        t0 = time.perf_counter()
        quality_report = self.quality_checker.check_array(rgb)
        if quality_report.status != QualityStatus.OK:
            return {
                "status": quality_report.status.value,
                "scan_mode": scan_mode,
                "quality": quality_report.to_dict(),
                "results": [],
                "timing_ms": {"total": round((time.perf_counter() - t0) * 1000.0, 2)},
            }

        orig_h, orig_w = rgb.shape[:2]
        cached_det_boxes: list[dict[str, Any]] | None = None
        cached_det_ms = 0.0
        comparison_results: list[dict[str, Any]] = []

        for cat in self.available_catalogs():
            tc0 = time.perf_counter()
            direct_single = scan_mode == "single_pill" or (
                scan_mode == "auto" and cat.startswith("epillid_") and max(orig_w, orig_h) <= 320
            )
            if direct_single:
                boxes = [{"box": [0.0, 0.0, float(orig_w), float(orig_h)], "score": 1.0}]
                crop_source = "full_image"
                det_ms = 0.0
            else:
                if cached_det_boxes is None:
                    td0 = time.perf_counter()
                    cached_det_boxes = self._run_detector_tflite(rgb)
                    cached_det_ms = (time.perf_counter() - td0) * 1000.0
                det_ms = cached_det_ms
                if not cached_det_boxes and scan_mode == "auto":
                    boxes = [{"box": [0.0, 0.0, float(orig_w), float(orig_h)], "score": 1.0}]
                    crop_source = "full_image_fallback"
                else:
                    boxes = cached_det_boxes
                    crop_source = "detector"

            t_cls0 = time.perf_counter()
            detections = []
            active_thr = self.unknown_threshold
            for idx, det in enumerate(boxes):
                crop = ImageProcessor.crop_box(rgb, det["box"], padding_ratio=self.crop_padding) if crop_source == "detector" else rgb
                ranked, active_thr, appearance = self._classify_crop_with_open_set(crop, cat)
                x1, y1, x2, y2 = det["box"]
                item: dict[str, Any] = {
                    "crop_id": f"PILL_{idx + 1:03d}",
                    "box": det["box"],
                    "box_pct": [
                        round(100.0 * x1 / max(1, orig_w), 2),
                        round(100.0 * y1 / max(1, orig_h), 2),
                        round(100.0 * (x2 - x1) / max(1, orig_w), 2),
                        round(100.0 * (y2 - y1) / max(1, orig_h), 2),
                    ],
                    "detection_score": det["score"],
                    "crop_source": crop_source,
                    "appearance": appearance,
                    "classification_status": ranked["status"],
                    "candidates": ranked["candidates"],
                }
                if include_crops_b64:
                    item["crop_data_url"] = self._encode_crop_data_url(crop)
                detections.append(item)
            cls_ms = (time.perf_counter() - t_cls0) * 1000.0
            bench = self.comparison_metrics.get(cat, {})
            num_classes = int(bench.get("num_classes") or (32 if cat == "mediseg_32" else int(cat.split("_")[1])))
            comparison_results.append(
                {
                    "catalog": cat,
                    "num_classes": num_classes,
                    "runtime": "LiteRT (.tflite)" if cat == "mediseg_32" else "PyTorch (.pt)",
                    "benchmark": bench,
                    "status": "OK" if detections else "UNKNOWN",
                    "crop_source": crop_source,
                    "unknown_threshold": active_thr,
                    "detections": detections,
                    "timing_ms": {
                        "total": round((time.perf_counter() - tc0) * 1000.0, 2),
                        "detector": round(det_ms, 2),
                        "classifier_all_crops": round(cls_ms, 2),
                    },
                }
            )

        return {
            "status": "OK",
            "scan_mode": scan_mode,
            "image_size": {"width": int(orig_w), "height": int(orig_h)},
            "quality": quality_report.to_dict(),
            "results": comparison_results,
            "timing_ms": {"total": round((time.perf_counter() - t0) * 1000.0, 2)},
        }
