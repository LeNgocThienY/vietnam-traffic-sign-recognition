import cv2
import numpy as np
import pytest

from src.boxes import compute_iou_xywh, match_boxes, xywh_to_xyxy
from src.hog_svm.roi import apply_nms, extract_rois, is_valid_roi
from src.hog_svm.shapes import detect_circles, detect_polygons, preprocess_for_hough, preprocess_for_polygon


def test_box_conversion_and_iou():
    assert xywh_to_xyxy((2, 3, 10, 20)) == (2, 3, 12, 23)
    assert compute_iou_xywh((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_match_boxes_is_one_to_one():
    gt = [(0, 0, 10, 10)]
    preds = [(0, 0, 10, 10), (1, 1, 11, 11)]
    assert match_boxes(preds, gt, iou_threshold=0.5) == (1, 1, 2)


def test_nms_keeps_best_of_overlapping_boxes():
    items = [
        {"bounding_box": [0, 0, 20, 20], "confidence": 0.9},
        {"bounding_box": [1, 1, 20, 20], "confidence": 0.5},
        {"bounding_box": [100, 100, 20, 20], "confidence": 0.3},
    ]
    kept = apply_nms(items, iou_threshold=0.5, prioritize_source=False)
    assert [it["confidence"] for it in kept] == [0.9, 0.3]


def test_roi_size_filter():
    assert is_valid_roi(30, 30)[0]
    assert not is_valid_roi(5, 30)[0]
    assert not is_valid_roi(100, 10, min_h=5)[0]  # aspect ratio 10


def test_extract_rois_crops_inside_image():
    img = np.zeros((50, 50, 3), np.uint8)
    rois, rejected = extract_rois(img, [{"bounding_box": [40, 40, 20, 20]}], min_w=5, min_h=5)
    assert not rejected and rois[0]["crop"].shape == (10, 10, 3)


def test_detects_synthetic_red_circle():
    img = np.full((200, 200, 3), 255, np.uint8)
    cv2.circle(img, (100, 100), 40, (0, 0, 255), 8)
    circles = detect_circles(preprocess_for_hough(img), image_bgr=img, param1=100, param2=30)
    assert any(abs(c["x"] - 100) <= 3 and abs(c["y"] - 100) <= 3 and abs(c["radius"] - 40) <= 6
               for c in circles)


def test_detects_synthetic_triangle():
    img = np.full((200, 200, 3), 255, np.uint8)
    pts = np.array([[100, 30], [170, 160], [30, 160]], np.int32)
    cv2.fillPoly(img, [pts], (0, 200, 255))
    cv2.polylines(img, [pts], True, (0, 0, 255), 6)
    triangles = detect_polygons(preprocess_for_polygon(img), image_bgr=img, target_sides=3,
                                approx_eps_ratio=0.05)
    assert triangles and all(t["source"] == "triangle" for t in triangles)
