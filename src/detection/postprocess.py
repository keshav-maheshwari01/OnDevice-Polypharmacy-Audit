"""Shared EfficientDet-Lite0 anchor decoding and NMS post-processing for PyTorch and TFLite."""

from __future__ import annotations

import numpy as np
import torch
from torchvision.ops import nms


def decode_efficientdet_outputs(
    class_outputs: list[np.ndarray],
    box_outputs: list[np.ndarray],
    anchor_boxes_yxyx: np.ndarray,
    num_classes: int = 1,
    score_threshold: float = 0.35,
    nms_iou_threshold: float = 0.45,
    max_det_per_image: int = 100,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    orig_w: int = 640,
    orig_h: int = 640,
    channels_last: bool = False,
) -> list[dict[str, object]]:
    """Decodes raw 5-level BiFPN class/box outputs into xyxy detections in original image coordinates."""
    cls_flat = []
    box_flat = []
    for c_lvl, b_lvl in zip(class_outputs, box_outputs):
        # PyTorch gives [B, C, H, W]; TFLite (from onnx2tf) may output [B, H, W, C]
        if not channels_last:
            c_lvl = np.transpose(c_lvl, (0, 2, 3, 1))
            b_lvl = np.transpose(b_lvl, (0, 2, 3, 1))
        b = c_lvl.shape[0]
        cls_flat.append(c_lvl.reshape(b, -1, num_classes))
        box_flat.append(b_lvl.reshape(b, -1, 4))

    cls_all = np.concatenate(cls_flat, axis=1)[0]  # [N_anchors, num_classes]
    box_all = np.concatenate(box_flat, axis=1)[0]  # [N_anchors, 4]

    # Sigmoid scores (numerically stable)
    probs = 1.0 / (1.0 + np.exp(-np.clip(cls_all, -30.0, 30.0)))
    scores = probs.max(axis=1)
    classes = probs.argmax(axis=1)

    keep_mask = scores >= score_threshold
    if not np.any(keep_mask):
        return []

    scores = scores[keep_mask]
    classes = classes[keep_mask]
    rel_boxes = box_all[keep_mask]
    anchors = anchor_boxes_yxyx[keep_mask]

    # Pre-NMS top-K cap for speed
    if len(scores) > 1000:
        top_idx = np.argsort(-scores)[:1000]
        scores = scores[top_idx]
        classes = classes[top_idx]
        rel_boxes = rel_boxes[top_idx]
        anchors = anchors[top_idx]

    ycenter_a = (anchors[:, 0] + anchors[:, 2]) * 0.5
    xcenter_a = (anchors[:, 1] + anchors[:, 3]) * 0.5
    ha = anchors[:, 2] - anchors[:, 0]
    wa = anchors[:, 3] - anchors[:, 1]

    ty, tx, th, tw = rel_boxes[:, 0], rel_boxes[:, 1], rel_boxes[:, 2], rel_boxes[:, 3]
    w = np.exp(np.clip(tw, -10.0, 10.0)) * wa
    h = np.exp(np.clip(th, -10.0, 10.0)) * ha
    ycenter = ty * ha + ycenter_a
    xcenter = tx * wa + xcenter_a

    xmin = np.clip((xcenter - w * 0.5) * scale_x, 0.0, float(orig_w))
    ymin = np.clip((ycenter - h * 0.5) * scale_y, 0.0, float(orig_h))
    xmax = np.clip((xcenter + w * 0.5) * scale_x, 0.0, float(orig_w))
    ymax = np.clip((ycenter + h * 0.5) * scale_y, 0.0, float(orig_h))

    boxes_xyxy = np.stack([xmin, ymin, xmax, ymax], axis=1).astype(np.float32)
    valid = (boxes_xyxy[:, 2] > boxes_xyxy[:, 0] + 1.0) & (boxes_xyxy[:, 3] > boxes_xyxy[:, 1] + 1.0)
    boxes_xyxy = boxes_xyxy[valid]
    scores = scores[valid].astype(np.float32)
    classes = classes[valid]

    if len(boxes_xyxy) == 0:
        return []

    keep = nms(
        torch.from_numpy(boxes_xyxy),
        torch.from_numpy(scores),
        float(nms_iou_threshold),
    ).numpy()[:max_det_per_image]

    # Secondary cleanup: remove heavily overlapping nested duplicates (IoMin >= 0.55)
    # and composite bridge boxes that span 2+ distinct pill detections.
    keep_list = _suppress_nested_and_composite(boxes_xyxy, keep, iomin_threshold=0.55)

    detections = []
    for idx in keep_list:
        x1, y1, x2, y2 = [round(float(v), 2) for v in boxes_xyxy[idx]]
        detections.append(
            {
                "box": [x1, y1, x2, y2],
                "score": round(float(scores[idx]), 4),
                "class_id": int(classes[idx]) + 1,
            }
        )
    return detections


def _suppress_nested_and_composite(
    boxes_xyxy: np.ndarray,
    keep_indices: np.ndarray,
    iomin_threshold: float = 0.55,
) -> list[int]:
    """Suppress duplicate nested boxes and composite bridge boxes wrapping multiple pills."""
    if len(keep_indices) <= 1:
        return [int(i) for i in keep_indices]

    areas = np.maximum(1.0, (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1]))

    def _intersection(a: int, b: int) -> float:
        ix1 = max(float(boxes_xyxy[a, 0]), float(boxes_xyxy[b, 0]))
        iy1 = max(float(boxes_xyxy[a, 1]), float(boxes_xyxy[b, 1]))
        ix2 = min(float(boxes_xyxy[a, 2]), float(boxes_xyxy[b, 2]))
        iy2 = min(float(boxes_xyxy[a, 3]), float(boxes_xyxy[b, 3]))
        return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

    # Pass 1: greedy IoMin suppression (respecting NMS score order)
    kept: list[int] = []
    for cand in keep_indices:
        c = int(cand)
        duplicate = False
        for k in kept:
            inter = _intersection(c, k)
            if inter / min(float(areas[c]), float(areas[k])) >= iomin_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(c)

    if len(kept) <= 2:
        return kept

    # Pass 2: drop composite boxes that bridge 2+ distinct smaller/contained detections
    final_kept: list[int] = []
    for i in kept:
        inter_sum = 0.0
        overlapped_others = 0
        for j in kept:
            if i == j:
                continue
            inter = _intersection(i, j)
            if inter / float(areas[j]) >= 0.25 and inter / float(areas[i]) >= 0.15:
                overlapped_others += 1
                inter_sum += inter
        if overlapped_others >= 2 and (inter_sum / float(areas[i])) >= 0.50:
            continue
        final_kept.append(i)

    return final_kept if final_kept else kept
