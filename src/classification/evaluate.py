"""Evaluate pill classifier on held-out test split and calibrate unknown threshold."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from src.classification.dataset import MedisegCropDataset, get_transforms
from src.classification.train import build_classifier, evaluate_loader


def calibrate_unknown_threshold(
    val_probs: np.ndarray,
    val_true: np.ndarray,
    ood_probs: np.ndarray | None = None,
    target_false_accept: float = 0.10,
) -> dict[str, Any]:
    """Selects a conservative confidence threshold from validation + optional OOD samples."""
    val_max = val_probs.max(axis=1)
    val_pred = val_probs.argmax(axis=1)
    val_correct = val_pred == val_true

    sweep: list[dict[str, float]] = []
    best_thr = 0.50
    best_utility = -1.0

    for thr in np.round(np.arange(0.20, 0.91, 0.05), 2):
        accepted = val_max >= thr
        abstention_rate = float((~accepted).mean())
        accepted_acc = float(val_correct[accepted].mean()) if accepted.any() else 0.0
        coverage = float(accepted.mean())
        ood_reject = float((ood_probs.max(axis=1) < thr).mean()) if (ood_probs is not None and len(ood_probs) > 0) else None

        row = {
            "threshold": float(thr),
            "val_coverage": round(coverage, 4),
            "val_abstention_rate": round(abstention_rate, 4),
            "val_accepted_top1": round(accepted_acc, 4),
        }
        if ood_reject is not None:
            row["ood_unknown_rejection_rate"] = round(ood_reject, 4)
        sweep.append(row)

        # Balance keeping accepted accuracy high & OOD false-accepts low without over-abstaining
        if ood_reject is not None:
            false_accept = 1.0 - ood_reject
            utility = (accepted_acc * coverage) + 0.5 * ood_reject - (0.5 if false_accept > target_false_accept else 0.0)
        else:
            utility = accepted_acc * (coverage ** 0.5)

        if utility > best_utility:
            best_utility = utility
            best_thr = float(thr)

    return {"selected_threshold": best_thr, "sweep": sweep}


@torch.no_grad()
def score_epillid_ood_samples(
    model: torch.nn.Module,
    eval_tf: Any,
    device: str,
    max_samples: int = 120,
) -> np.ndarray | None:
    """Uses held-out ePillID consumer photos as true out-of-catalog unknown pills."""
    epill_csv = Path("data/raw/epillid/ePillID_data/all_labels.csv")
    epill_imgs = Path("data/raw/epillid/ePillID_data/classification_data")
    if not epill_csv.exists():
        return None
    df = pd.read_csv(epill_csv)
    cons = df[~df["is_ref"]].sample(n=min(max_samples, len(df[~df["is_ref"]])), random_state=42)
    tensors = []
    for rel in cons["image_path"]:
        fp = epill_imgs / rel
        if fp.exists():
            with Image.open(fp) as im:
                tensors.append(eval_tf(im.convert("RGB")))
    if not tensors:
        return None
    batch = torch.stack(tensors).to(device)
    logits = model(batch)
    return torch.softmax(logits, dim=1).cpu().numpy()


def evaluate_classifier(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc_root = Path(cfg["paths"]["processed_root"]) / "classification"
    crops_root = proc_root / "crops"
    models_dir = Path(cfg["paths"]["models_dir"])
    eval_dir = Path(cfg["paths"]["evaluation_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(models_dir / "classifier_best.pt", map_location=device, weights_only=False)
    num_classes = int(ckpt["num_classes"])
    class_names: list[str] = ckpt["class_names"]
    input_size = int(ckpt["input_size"])

    model = build_classifier(num_classes=num_classes, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    _, eval_tf = get_transforms(input_size=input_size)
    val_ds = MedisegCropDataset(proc_root / "val.csv", crops_root, eval_tf)
    test_ds = MedisegCropDataset(proc_root / "test.csv", crops_root, eval_tf)
    val_dl = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    test_dl = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    val_res = evaluate_loader(model, val_dl, device)
    test_res = evaluate_loader(model, test_dl, device)
    ood_probs = score_epillid_ood_samples(model, eval_tf, device)

    calib = calibrate_unknown_threshold(
        val_res["probs"],
        val_res["y_true"],
        ood_probs=ood_probs,
        target_false_accept=float(cfg["classification"]["target_false_accept_rate"]),
    )
    thr = calib["selected_threshold"]

    test_max = test_res["probs"].max(axis=1)
    test_accepted = test_max >= thr
    test_abstention_rate = float((~test_accepted).mean())
    test_accepted_top1 = float((test_res["y_pred"][test_accepted] == test_res["y_true"][test_accepted]).mean()) if test_accepted.any() else 0.0

    # Per-class report & confusion matrix
    cls_report = classification_report(
        test_res["y_true"],
        test_res["y_pred"],
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(test_res["y_true"], test_res["y_pred"], labels=list(range(num_classes)))
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        eval_dir / "classification_confusion_matrix.csv"
    )

    # Record failure examples for inspection
    failures = []
    for idx in np.where(test_res["y_pred"] != test_res["y_true"])[0][:25]:
        row = test_ds.df.iloc[int(idx)]
        failures.append(
            {
                "crop_path": row["crop_path"],
                "true_catalog_id": class_names[int(test_res["y_true"][idx])],
                "pred_catalog_id": class_names[int(test_res["y_pred"][idx])],
                "confidence": round(float(test_max[idx]), 4),
            }
        )

    summary = {
        "model": "mobilenet_v3_small",
        "num_classes": num_classes,
        "val_top1": round(val_res["top1"], 4),
        "val_top5": round(val_res["top5"], 4),
        "val_macro_f1": round(val_res["macro_f1"], 4),
        "test_top1": round(test_res["top1"], 4),
        "test_top5": round(test_res["top5"], 4),
        "test_macro_f1": round(test_res["macro_f1"], 4),
        "unknown_threshold": thr,
        "test_abstention_rate": round(test_abstention_rate, 4),
        "test_accepted_top1": round(test_accepted_top1, 4),
        "ood_unknown_samples": int(len(ood_probs)) if ood_probs is not None else 0,
        "ood_rejection_rate_at_threshold": round(float((ood_probs.max(axis=1) < thr).mean()), 4)
        if ood_probs is not None
        else None,
        "threshold_sweep": calib["sweep"],
        "per_class_report": cls_report,
        "failure_examples": failures,
    }
    (eval_dir / "classification_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save threshold into metadata for inference
    meta_path = models_dir / "classifier_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["unknown_threshold"] = thr
        meta["test_metrics"] = {
            "test_top1": summary["test_top1"],
            "test_top5": summary["test_top5"],
            "test_macro_f1": summary["test_macro_f1"],
            "test_abstention_rate": summary["test_abstention_rate"],
            "test_accepted_top1": summary["test_accepted_top1"],
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"Test Top-1: {summary['test_top1']:.4f} | Top-5: {summary['test_top5']:.4f} | "
        f"Macro-F1: {summary['test_macro_f1']:.4f} | Unknown thr={thr:.2f} | "
        f"Abstention={summary['test_abstention_rate']:.4f} | OOD Reject={summary['ood_rejection_rate_at_threshold']}"
    )
    return summary


if __name__ == "__main__":
    evaluate_classifier()
