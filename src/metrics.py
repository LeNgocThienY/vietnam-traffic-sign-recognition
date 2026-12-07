"""Evaluation metrics.

- evaluate_boxes(): recall / precision of class-agnostic region proposals,
  used to tune the candidate and shape detectors.
- evaluate_detections(): Pascal VOC mAP@0.5 of final detections, shared by
  the HOG + SVM and YOLO evaluations.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path

import cv2
import numpy as np

from src.boxes import boxes_xywh_to_xyxy, compute_iou, match_boxes
from src.data import read_label_boxes


def evaluate_boxes(eval_paths: Iterable[Path], label_dir: Path, box_fn: Callable,
                   iou_threshold: float = 0.3) -> dict:
    """Class-agnostic recall / precision of box_fn(image) -> [(x, y, w, h)] over images with labels."""
    total_matched = total_gt = total_pred = 0
    n_images_with_gt = 0

    for path in eval_paths:
        img = cv2.imread(str(path))
        if img is None:
            continue
        gt_boxes = read_label_boxes(Path(label_dir) / f"{path.stem}.txt", img.shape)
        if not gt_boxes:
            continue
        n_images_with_gt += 1

        pred_boxes = boxes_xywh_to_xyxy(box_fn(img))
        gt_xyxy = [(g["x1"], g["y1"], g["x2"], g["y2"]) for g in gt_boxes]
        n_matched, n_gt, n_pred = match_boxes(pred_boxes, gt_xyxy, iou_threshold)
        total_matched += n_matched
        total_gt += n_gt
        total_pred += n_pred

    return {
        "recall": total_matched / total_gt if total_gt else 0.0,
        "precision": total_matched / total_pred if total_pred else 0.0,
        "avg_pred": total_pred / n_images_with_gt if n_images_with_gt else 0.0,
        "n_images": n_images_with_gt,
    }


def print_eval_table(results: dict[str, dict], label_width: int = 22) -> None:
    """Print evaluate_boxes() results for several configurations side by side."""
    print(f"{'Configuration':<{label_width}} | {'Recall (IoU>=0.3)':<20} | {'Precision':<12} | "
          f"{'Boxes/image':<14} | Images with GT")
    print("-" * (label_width + 75))
    for label, r in results.items():
        print(f"{label:<{label_width}} | {r['recall']:<20.4f} | {r['precision']:<12.4f} | "
              f"{r['avg_pred']:<14.2f} | {r['n_images']}")


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """All-point interpolated AP (area under the monotone precision envelope)."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detections(predictions: dict, ground_truths: dict, iou_threshold: float = 0.5,
                        score_threshold: float = 0.0) -> dict:
    """Compute per-class AP, mAP, and overall precision / recall.

    predictions:   {image_id: [(class_id, confidence, (x1, y1, x2, y2)), ...]}
    ground_truths: {image_id: [(class_id, (x1, y1, x2, y2)), ...]}
    A prediction is a true positive when it has the same class as an unmatched
    ground-truth box with IoU >= iou_threshold (each ground truth matches once).
    mAP averages AP over classes that appear in the ground truth and uses every
    prediction; precision and recall count only predictions with confidence >= score_threshold.
    """
    gt_by_class = defaultdict(lambda: defaultdict(list))
    n_gt = defaultdict(int)
    for image_id, boxes in ground_truths.items():
        for cls, box in boxes:
            gt_by_class[cls][image_id].append(box)
            n_gt[cls] += 1

    preds_by_class = defaultdict(list)
    for image_id, dets in predictions.items():
        for cls, conf, box in dets:
            preds_by_class[cls].append((conf, image_id, box))

    ap_per_class, total_tp, total_fp = {}, 0, 0
    for cls in sorted(n_gt):
        dets = sorted(preds_by_class.get(cls, []), key=lambda d: -d[0])
        used = {img: [False] * len(b) for img, b in gt_by_class[cls].items()}
        tp = np.zeros(len(dets))
        confs = np.array([d[0] for d in dets])
        for i, (_, image_id, box) in enumerate(dets):
            gts = gt_by_class[cls].get(image_id, [])
            ious = [compute_iou(box, g) for g in gts]
            if ious:
                j = int(np.argmax(ious))
                if ious[j] >= iou_threshold and not used[image_id][j]:
                    used[image_id][j] = True
                    tp[i] = 1
        fp = 1 - tp
        cum_tp, cum_fp = np.cumsum(tp), np.cumsum(fp)
        recall = cum_tp / n_gt[cls]
        precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
        ap_per_class[cls] = average_precision(recall, precision) if len(dets) else 0.0
        keep = confs >= score_threshold if len(dets) else np.zeros(0, dtype=bool)
        total_tp += int(tp[keep].sum())
        total_fp += int(fp[keep].sum())

    # Predictions of classes that never appear in the ground truth are false positives too
    total_fp += sum(1 for c, d in preds_by_class.items() if c not in n_gt for conf, _, _ in d
                    if conf >= score_threshold)
    total_gt = sum(n_gt.values())
    return {
        "mAP50": float(np.mean(list(ap_per_class.values()))) if ap_per_class else 0.0,
        "precision": total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0,
        "recall": total_tp / total_gt if total_gt else 0.0,
        "ap_per_class": ap_per_class,
        "num_gt": total_gt,
        "num_predictions": total_tp + total_fp,
    }
