"""Image quality checks and preprocessing shared across training and inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps


class QualityStatus(str, Enum):
    OK = "OK"
    LOW_QUALITY = "LOW_QUALITY"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class QualityConfig:
    min_width: int = 128
    min_height: int = 128
    min_brightness: float = 30.0
    max_brightness: float = 248.0
    min_blur_variance: float = 15.0


@dataclass
class QualityReport:
    status: QualityStatus
    reasons: list[str]
    metrics: dict[str, Any]
    message: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


class QualityChecker:
    """Validates whether an input pill photograph is suitable for detection."""

    def __init__(self, config: QualityConfig | None = None) -> None:
        self.config = config or QualityConfig()

    def check_path(self, image_path: str | Path) -> QualityReport:
        path = Path(image_path)
        if not path.exists() or not path.is_file():
            return QualityReport(
                status=QualityStatus.UNKNOWN,
                reasons=["file_not_found"],
                metrics={},
                message="Image file could not be found.",
            )
        try:
            with Image.open(path) as img:
                rgb = np.array(ImageOps.exif_transpose(img).convert("RGB"))
        except Exception as exc:
            return QualityReport(
                status=QualityStatus.UNKNOWN,
                reasons=["unreadable_image"],
                metrics={"error": str(exc)},
                message="Image could not be decoded. Please select another photo.",
            )
        return self.check_array(rgb)

    def check_array(self, rgb_image: np.ndarray) -> QualityReport:
        if rgb_image is None or rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
            return QualityReport(
                status=QualityStatus.UNKNOWN,
                reasons=["invalid_image_shape"],
                metrics={},
                message="Image must be an RGB array.",
            )

        height, width = rgb_image.shape[:2]
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        mean_brightness = float(gray.mean())
        blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        reasons: list[str] = []
        if width < self.config.min_width or height < self.config.min_height:
            reasons.append("resolution_too_low")
        if mean_brightness < self.config.min_brightness:
            reasons.append("too_dark")
        if mean_brightness > self.config.max_brightness:
            reasons.append("overexposed")
        if blur_variance < self.config.min_blur_variance:
            reasons.append("too_blurry")

        metrics = {
            "width": int(width),
            "height": int(height),
            "mean_brightness": round(mean_brightness, 2),
            "blur_variance": round(blur_variance, 2),
        }

        if reasons:
            return QualityReport(
                status=QualityStatus.LOW_QUALITY,
                reasons=reasons,
                metrics=metrics,
                message="Photo quality is insufficient for reliable analysis. Please retake in better lighting and focus.",
            )

        return QualityReport(
            status=QualityStatus.OK,
            reasons=[],
            metrics=metrics,
            message="Image quality is suitable for pill detection.",
        )


class ImageProcessor:
    """Deterministic RGB preprocessing matching MobileNetV3-Small & detector requirements."""

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    @staticmethod
    def load_rgb(image_path: str | Path) -> np.ndarray:
        with Image.open(image_path) as img:
            return np.array(ImageOps.exif_transpose(img).convert("RGB"))

    @staticmethod
    def crop_box(
        rgb_image: np.ndarray,
        box_xyxy: tuple[float, float, float, float] | list[float],
        padding_ratio: float = 0.10,
    ) -> np.ndarray:
        h, w = rgb_image.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in box_xyxy]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        pad_x = bw * padding_ratio
        pad_y = bh * padding_ratio
        ix1 = max(0, int(np.floor(x1 - pad_x)))
        iy1 = max(0, int(np.floor(y1 - pad_y)))
        ix2 = min(w, int(np.ceil(x2 + pad_x)))
        iy2 = min(h, int(np.ceil(y2 + pad_y)))
        if ix2 <= ix1 or iy2 <= iy1:
            return rgb_image
        return rgb_image[iy1:iy2, ix1:ix2]

    @classmethod
    def preprocess_classifier(cls, rgb_crop: np.ndarray, size: int = 224) -> np.ndarray:
        """Returns float32 NCHW-ready CHW tensor normalized with ImageNet stats."""
        resized = cv2.resize(rgb_crop, (size, size), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - cls.IMAGENET_MEAN) / cls.IMAGENET_STD
        return np.transpose(arr, (2, 0, 1)).astype(np.float32)

    @staticmethod
    def preprocess_detector(rgb_image: np.ndarray, size: int = 320) -> tuple[np.ndarray, float, float]:
        """Resizes image to (size, size) and returns CHW float32 [-1, 1] + scale factors."""
        orig_h, orig_w = rgb_image.shape[:2]
        resized = cv2.resize(rgb_image, (size, size), interpolation=cv2.INTER_LINEAR)
        arr = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        chw = np.transpose(arr, (2, 0, 1)).astype(np.float32)
        return chw, orig_w / float(size), orig_h / float(size)
