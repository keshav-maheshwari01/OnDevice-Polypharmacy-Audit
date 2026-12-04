"""Export trained EfficientDet-Lite0 pill detector to ONNX and LiteRT (.tflite)."""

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
import onnx_graphsurgeon as gs
import onnxruntime as ort
import tensorflow as tf
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from effdet import create_model
from effdet.anchors import Anchors
from effdet.efficientdet import FpnCombine, Interpolate2d
from timm.layers.conv2d_same import Conv2dSame
from timm.layers.padding import get_same_padding
from timm.layers.pool2d_same import MaxPool2dSame


class _StaticInterpolate2d(nn.Module):
    def __init__(self, out_size: tuple[int, int], mode: str, align_corners: bool | None) -> None:
        super().__init__()
        self.out_size = out_size
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=self.out_size, mode=self.mode, align_corners=self.align_corners)


class _StaticFpnCombine(nn.Module):
    """4D-only weighted sum replacement for FpnCombine (avoids 5D Concat in TFLite)."""

    def __init__(self, orig: FpnCombine) -> None:
        super().__init__()
        self.inputs_offsets = orig.inputs_offsets
        self.weight_method = orig.weight_method
        self.resample = orig.resample
        self.edge_weights = orig.edge_weights

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        nodes = [resample(x[offset]) for offset, resample in zip(self.inputs_offsets, self.resample.values())]
        if self.weight_method == "attn":
            w = torch.softmax(self.edge_weights.to(dtype=nodes[0].dtype), dim=0)
            out = nodes[0] * w[0]
            for i in range(1, len(nodes)):
                out = out + nodes[i] * w[i]
            return out
        if self.weight_method == "fastattn":
            ew = F.relu(self.edge_weights.to(dtype=nodes[0].dtype))
            w = ew / (torch.sum(ew) + 0.0001)
            out = nodes[0] * w[0]
            for i in range(1, len(nodes)):
                out = out + nodes[i] * w[i]
            return out
        out = nodes[0]
        for i in range(1, len(nodes)):
            out = out + nodes[i]
        return out


def _prepare_model_for_static_onnx(model: nn.Module, dummy_input: torch.Tensor) -> None:
    """Replaces dynamic padding, dynamic resize, and 5D BiFPN stack with static 4D ops."""
    input_shapes: dict[str, tuple[int, int]] = {}
    output_shapes: dict[str, tuple[int, int]] = {}
    hooks = []

    for name, mod in model.named_modules():
        if isinstance(mod, (Conv2dSame, MaxPool2dSame, Interpolate2d)):
            def _hook(_m, inp, out, key=name):
                input_shapes[key] = (int(inp[0].shape[2]), int(inp[0].shape[3]))
                output_shapes[key] = (int(out.shape[2]), int(out.shape[3]))
            hooks.append(mod.register_forward_hook(_hook))

    with torch.no_grad():
        model(dummy_input)
    for h in hooks:
        h.remove()

    def _set_submodule(root: nn.Module, path: str, new_mod: nn.Module) -> None:
        parts = path.split(".")
        parent = root
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], new_mod)

    for name, mod in list(model.named_modules()):
        if isinstance(mod, Conv2dSame):
            ih, iw = input_shapes[name]
            pad_h = get_same_padding(ih, mod.kernel_size[0], mod.stride[0], mod.dilation[0])
            pad_w = get_same_padding(iw, mod.kernel_size[1], mod.stride[1], mod.dilation[1])
            pl, pr = pad_w // 2, pad_w - pad_w // 2
            pt, pb = pad_h // 2, pad_h - pad_h // 2
            static_conv = nn.Conv2d(
                mod.in_channels,
                mod.out_channels,
                kernel_size=mod.kernel_size,
                stride=mod.stride,
                padding=(pt, pl) if (pl == pr and pt == pb) else 0,
                dilation=mod.dilation,
                groups=mod.groups,
                bias=(mod.bias is not None),
            )
            static_conv.weight.data.copy_(mod.weight.data)
            if mod.bias is not None:
                static_conv.bias.data.copy_(mod.bias.data)
            if pl == pr and pt == pb:
                _set_submodule(model, name, static_conv)
            else:
                _set_submodule(model, name, nn.Sequential(nn.ZeroPad2d((pl, pr, pt, pb)), static_conv))

        elif isinstance(mod, MaxPool2dSame):
            ih, iw = input_shapes[name]
            ks = mod.kernel_size if isinstance(mod.kernel_size, tuple) else (mod.kernel_size, mod.kernel_size)
            st = mod.stride if isinstance(mod.stride, tuple) else (mod.stride, mod.stride)
            dl = mod.dilation if isinstance(mod.dilation, tuple) else (mod.dilation, mod.dilation)
            pad_h = get_same_padding(ih, ks[0], st[0], dl[0])
            pad_w = get_same_padding(iw, ks[1], st[1], dl[1])
            pl, pr = pad_w // 2, pad_w - pad_w // 2
            pt, pb = pad_h // 2, pad_h - pad_h // 2
            static_pool = nn.MaxPool2d(
                kernel_size=ks,
                stride=st,
                padding=(pt, pl) if (pl == pr and pt == pb) else 0,
                dilation=dl,
                ceil_mode=mod.ceil_mode,
            )
            if pl == pr and pt == pb:
                _set_submodule(model, name, static_pool)
            else:
                _set_submodule(
                    model,
                    name,
                    nn.Sequential(nn.ConstantPad2d((pl, pr, pt, pb), float("-inf")), static_pool),
                )

        elif isinstance(mod, Interpolate2d):
            _set_submodule(
                model,
                name,
                _StaticInterpolate2d(output_shapes[name], mod.mode, mod.align_corners),
            )

    for name, mod in list(model.named_modules()):
        if isinstance(mod, FpnCombine):
            _set_submodule(model, name, _StaticFpnCombine(mod))


class RawEfficientDetExportWrapper(nn.Module):
    """Flattens EfficientDet's 5-level (class_out, box_out) tuple for clean ONNX/TFLite export."""

    def __init__(self, raw_model: nn.Module) -> None:
        super().__init__()
        self.raw_model = raw_model

    def forward(self, x: torch.Tensor):
        class_out, box_out = self.raw_model(x)
        return (*class_out, *box_out)


def export_detector_tflite(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    models_dir = Path(cfg["paths"]["models_dir"])
    ckpt = torch.load(models_dir / "detector_best.pt", map_location="cpu", weights_only=False)
    input_size = int(ckpt["input_size"])

    bench = create_model(
        "tf_efficientdet_lite0",
        bench_task="train",
        num_classes=int(ckpt["num_classes"]),
        pretrained=False,
        pretrained_backbone=False,
        bench_labeler=False,
    )
    raw_model = bench.model
    raw_model.load_state_dict(ckpt["model_state_dict"])
    raw_model.eval()

    # Save deterministic anchors for inference parity (Python & Android)
    anchors_yxyx = Anchors.from_config(raw_model.config).boxes.cpu().numpy().astype(np.float32)
    anchors_path = models_dir / "detector_anchors.npy"
    np.save(anchors_path, anchors_yxyx)

    dummy_nchw = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)
    with torch.no_grad():
        ref_cls, ref_box = raw_model(dummy_nchw)
        ref_outs = [o.numpy() for o in (*ref_cls, *ref_box)]

    _prepare_model_for_static_onnx(raw_model, dummy_nchw)
    wrapper = RawEfficientDetExportWrapper(raw_model).eval()

    onnx_path = models_dir / "detector.onnx"
    tflite_path = models_dir / "detector.tflite"

    output_names = [f"cls_{i}" for i in range(5)] + [f"box_{i}" for i in range(5)]
    torch.onnx.export(
        wrapper,
        dummy_nchw,
        str(onnx_path),
        input_names=["image"],
        output_names=output_names,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Fold dynamic Cast/Constant inputs on Pad nodes into static initializers so onnx2tf
    # preserves exact NCHW->NHWC axis mapping across asymmetric padding layers.
    onnx_model = onnx.load(str(onnx_path))
    graph = gs.import_onnx(onnx_model)
    pad_nodes = [n for n in graph.nodes if n.op == "Pad"]
    pad_eval_names: list[str] = []
    for n in pad_nodes:
        if len(n.inputs) >= 2 and not isinstance(n.inputs[1], gs.Constant):
            pad_eval_names.append(n.inputs[1].name)
            onnx_model.graph.output.append(
                onnx.helper.make_tensor_value_info(n.inputs[1].name, onnx.TensorProto.INT64, [8])
            )
        if len(n.inputs) >= 3 and n.inputs[2].name != "" and not isinstance(n.inputs[2], gs.Constant):
            pad_eval_names.append(n.inputs[2].name)
            onnx_model.graph.output.append(
                onnx.helper.make_tensor_value_info(n.inputs[2].name, onnx.TensorProto.FLOAT, [])
            )
    if pad_eval_names:
        sess = ort.InferenceSession(onnx_model.SerializeToString(), providers=["CPUExecutionProvider"])
        eval_vals = sess.run(pad_eval_names, {"image": np.zeros((1, 3, input_size, input_size), dtype=np.float32)})
        val_map = dict(zip(pad_eval_names, eval_vals))
        for idx, n in enumerate(pad_nodes):
            if len(n.inputs) >= 2 and n.inputs[1].name in val_map:
                n.inputs[1] = gs.Constant(f"folded_pad_{idx}", values=val_map[n.inputs[1].name].astype(np.int64))
            if len(n.inputs) >= 3 and n.inputs[2].name in val_map:
                n.inputs[2] = gs.Constant(
                    f"folded_padval_{idx}", values=val_map[n.inputs[2].name].astype(np.float32)
                )
        graph.cleanup().toposort()
        onnx.save(gs.export_onnx(graph), str(onnx_path))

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
            raise FileNotFoundError("onnx2tf did not produce a .tflite file for detector.")
        shutil.copy2(candidates[0], tflite_path)

    # Parity check between original PyTorch model and TFLite Interpreter
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_dets = interpreter.get_output_details()

    dummy_np = dummy_nchw.numpy()
    if tuple(in_det["shape"]) == (1, input_size, input_size, 3):
        dummy_in = np.transpose(dummy_np, (0, 2, 3, 1)).astype(np.float32)
        input_layout = "NHWC"
    else:
        dummy_in = dummy_np.astype(np.float32)
        input_layout = "NCHW"

    interpreter.set_tensor(in_det["index"], dummy_in)
    interpreter.invoke()

    # Match TFLite output tensors to PyTorch outputs by spatial size & channel count
    tfl_tensors = [interpreter.get_tensor(d["index"]) for d in out_dets]
    max_diffs: list[float] = []
    output_mapping: list[dict[str, Any]] = []
    used: set[int] = set()
    for name, pt_t in zip(output_names, ref_outs):
        pt_nhwc = np.transpose(pt_t, (0, 2, 3, 1))
        best_idx = -1
        best_diff = float("inf")
        for idx, tfl_t in enumerate(tfl_tensors):
            if idx in used:
                continue
            if tfl_t.shape == pt_nhwc.shape:
                diff = float(np.max(np.abs(pt_nhwc - tfl_t)))
                if diff < best_diff:
                    best_diff = diff
                    best_idx = idx
            elif tfl_t.shape == pt_t.shape:
                diff = float(np.max(np.abs(pt_t - tfl_t)))
                if diff < best_diff:
                    best_diff = diff
                    best_idx = idx
        if best_idx < 0:
            raise RuntimeError(f"Could not match TFLite output for {name} (expected {pt_nhwc.shape})")
        used.add(best_idx)
        max_diffs.append(best_diff)
        output_mapping.append(
            {
                "name": name,
                "tflite_tensor_index": best_idx,
                "shape": [int(v) for v in tfl_tensors[best_idx].shape],
            }
        )

    info = {
        "tflite_path": str(tflite_path),
        "anchors_path": str(anchors_path),
        "size_mb": round(tflite_path.stat().st_size / (1024 * 1024), 3),
        "input_shape": [int(v) for v in in_det["shape"]],
        "input_layout": input_layout,
        "output_mapping": output_mapping,
        "max_abs_diff_vs_pytorch": round(max(max_diffs), 6),
    }

    meta_path = models_dir / "detector_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["tflite_export"] = info
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"Exported {tflite_path} ({info['size_mb']} MB, layout={input_layout}, "
        f"max_diff={info['max_abs_diff_vs_pytorch']:.6f})"
    )
    return info


if __name__ == "__main__":
    export_detector_tflite()
