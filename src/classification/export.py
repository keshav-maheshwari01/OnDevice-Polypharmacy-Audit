"""Export trained MobileNetV3-Small pill classifier to ONNX and LiteRT (.tflite)."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import onnx
import tensorflow as tf
import torch
import yaml

from src.classification.train import build_classifier


def export_classifier_tflite(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    models_dir = Path(cfg["paths"]["models_dir"])
    ckpt_path = models_dir / "classifier_best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    num_classes = int(ckpt["num_classes"])
    input_size = int(ckpt["input_size"])

    model = build_classifier(num_classes=num_classes, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dummy_nchw = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)
    onnx_path = models_dir / "classifier.onnx"
    tflite_path = models_dir / "classifier.tflite"

    torch.onnx.export(
        model,
        dummy_nchw,
        str(onnx_path),
        input_names=["image"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(onnx_path))

    import onnx2tf
    import onnx2tf.onnx2tf as _onnx2tf_mod

    rng = np.random.default_rng(0)
    _onnx2tf_mod.download_test_image_data = lambda: rng.random((20, 128, 128, 3), dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmp_dir:
        onnx2tf.convert(
            input_onnx_file_path=str(onnx_path),
            output_folder_path=tmp_dir,
            non_verbose=True,
            output_signaturedefs=True,
        )
        candidates = sorted(Path(tmp_dir).glob("*_float32.tflite")) or sorted(Path(tmp_dir).glob("*.tflite"))
        if not candidates:
            raise FileNotFoundError("onnx2tf did not produce a .tflite file for classifier.")
        shutil.copy2(candidates[0], tflite_path)

    # Parity check between PyTorch and TFLite Interpreter
    with torch.no_grad():
        pt_logits = model(dummy_nchw).numpy()

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    dummy_np = dummy_nchw.numpy()
    if tuple(in_det["shape"]) == (1, input_size, input_size, 3):
        dummy_in = np.transpose(dummy_np, (0, 2, 3, 1)).astype(np.float32)
        input_layout = "NHWC"
    else:
        dummy_in = dummy_np.astype(np.float32)
        input_layout = "NCHW"

    interpreter.set_tensor(in_det["index"], dummy_in)
    interpreter.invoke()
    tfl_logits = interpreter.get_tensor(out_det["index"])
    max_abs_diff = float(np.max(np.abs(pt_logits - tfl_logits)))

    info = {
        "tflite_path": str(tflite_path),
        "size_mb": round(tflite_path.stat().st_size / (1024 * 1024), 3),
        "input_shape": [int(v) for v in in_det["shape"]],
        "input_layout": input_layout,
        "output_shape": [int(v) for v in out_det["shape"]],
        "max_abs_diff_vs_pytorch": round(max_abs_diff, 6),
    }

    meta_path = models_dir / "classifier_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["tflite_export"] = info
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Exported {tflite_path} ({info['size_mb']} MB, layout={input_layout}, max_diff={max_abs_diff:.6f})")
    return info


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    export_classifier_tflite()
