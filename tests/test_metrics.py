import pytest

from src.detection_metrics import average_precision, evaluate_detections
from src.utils import compute_iou


def test_iou_identical_and_disjoint():
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert compute_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_perfect_detections_give_map_one():
    gt = {"a": [(1, (0, 0, 10, 10))], "b": [(2, (5, 5, 20, 20))]}
    preds = {"a": [(1, 0.9, (0, 0, 10, 10))], "b": [(2, 0.8, (5, 5, 20, 20))]}
    m = evaluate_detections(preds, gt)
    assert m["mAP50"] == pytest.approx(1.0)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(1.0)


def test_wrong_class_is_false_positive():
    gt = {"a": [(1, (0, 0, 10, 10))]}
    preds = {"a": [(3, 0.9, (0, 0, 10, 10))]}
    m = evaluate_detections(preds, gt)
    assert m["mAP50"] == 0.0
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0


def test_duplicate_detection_counts_once():
    gt = {"a": [(1, (0, 0, 10, 10))]}
    preds = {"a": [(1, 0.9, (0, 0, 10, 10)), (1, 0.8, (0, 0, 10, 10))]}
    m = evaluate_detections(preds, gt)
    assert m["recall"] == pytest.approx(1.0)
    assert m["precision"] == pytest.approx(0.5)
    assert m["mAP50"] == pytest.approx(1.0)  # the duplicate ranks below the true positive


def test_score_threshold_only_affects_precision_recall():
    gt = {"a": [(1, (0, 0, 10, 10))]}
    preds = {"a": [(1, 0.1, (0, 0, 10, 10))]}
    m = evaluate_detections(preds, gt, score_threshold=0.5)
    assert m["mAP50"] == pytest.approx(1.0)
    assert m["recall"] == 0.0


def test_average_precision_half_recall():
    import numpy as np
    assert average_precision(np.array([0.5]), np.array([1.0])) == pytest.approx(0.5)
