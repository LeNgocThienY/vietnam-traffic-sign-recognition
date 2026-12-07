"""Bounding-box geometry: format conversion, IoU and one-to-one matching.

Two box formats are used across the project:
    xywh: (x, y, width, height), as returned by OpenCV
    xyxy: (x1, y1, x2, y2), used for IoU and evaluation
"""
from __future__ import annotations

from collections.abc import Sequence

Box = Sequence[float]


def xywh_to_xyxy(box: Box) -> tuple:
    """Convert one (x, y, w, h) box to (x1, y1, x2, y2)."""
    x, y, w, h = box
    return (x, y, x + w, y + h)


def boxes_xywh_to_xyxy(boxes: Sequence[Box]) -> list[tuple]:
    """Convert a list of (x, y, w, h) boxes to (x1, y1, x2, y2)."""
    return [xywh_to_xyxy(b) for b in boxes]


def compute_iou(box_a: Box, box_b: Box) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    x_a, y_a = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x_b, y_b = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0, x_b - x_a) * max(0, y_b - y_a)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compute_iou_xywh(box_a: Box, box_b: Box) -> float:
    """Intersection over union of two (x, y, w, h) boxes."""
    return compute_iou(xywh_to_xyxy(box_a), xywh_to_xyxy(box_b))


def match_boxes(pred_boxes: Sequence[Box], gt_boxes: Sequence[Box],
                iou_threshold: float = 0.3) -> tuple[int, int, int]:
    """Greedily match predictions to ground truth by descending IoU (xyxy boxes).

    Returns (matched ground-truth boxes, ground-truth boxes, predicted boxes).
    """
    pairs = []
    for gi, gt in enumerate(gt_boxes):
        for pi, pred in enumerate(pred_boxes):
            iou = compute_iou(gt, pred)
            if iou >= iou_threshold:
                pairs.append((iou, gi, pi))
    pairs.sort(reverse=True)

    matched_gt, matched_pred = set(), set()
    for _, gi, pi in pairs:
        if gi in matched_gt or pi in matched_pred:
            continue
        matched_gt.add(gi)
        matched_pred.add(pi)

    return len(matched_gt), len(gt_boxes), len(pred_boxes)
