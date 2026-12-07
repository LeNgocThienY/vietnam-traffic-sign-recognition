"""Detection metrics (Pascal VOC style) shared by the HOG + SVM and YOLO evaluations."""
from collections import defaultdict

import numpy as np

from src.utils import compute_iou


def average_precision(recall, precision):
    """All-point interpolated AP (area under the monotone precision envelope)."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detections(predictions, ground_truths, iou_threshold=0.5, score_threshold=0.0):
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
