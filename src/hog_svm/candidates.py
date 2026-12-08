"""Candidate region proposals from three complementary detectors, merged by NMS.

- HSV colour contours: strong for red, blue and yellow signs
- MSER: stable regions, robust to lighting changes
- Canny edges + convex hull: catches signs whose colour is washed out
"""
from __future__ import annotations

import cv2
import numpy as np

from src.boxes import compute_iou_xywh
from src.hog_svm.segmentation import generate_combined_mask, get_hsv_ranges

BoxXYWH = tuple[int, int, int, int]


def hsv_boxes(img_bgr: np.ndarray, set_number: int = 2, min_area: int = 300,
              max_area_ratio: float = 0.3, ar_range: tuple[float, float] = (0.4, 2.5),
              min_extent: float = 0.25) -> list[BoxXYWH]:
    """Bounding boxes of colour-mask contours filtered by area, aspect ratio and extent."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask, _, _, _ = generate_combined_mask(hsv, get_hsv_ranges(set_number))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h_img, w_img = img_bgr.shape[:2]
    boxes = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area > h_img * w_img * max_area_ratio:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w == 0 or h == 0:
            continue
        if not (ar_range[0] <= w / float(h) <= ar_range[1]):
            continue
        if area / float(w * h) < min_extent:
            continue
        boxes.append((int(x), int(y), int(w), int(h)))
    return boxes


def mser_boxes(gray: np.ndarray, delta: int = 5, min_area: int = 60, max_area: int = 14400,
               ar_range: tuple[float, float] = (0.6, 1.6), min_wh: int = 15,
               min_extent: float = 0.2) -> list[BoxXYWH]:
    """Bounding boxes of MSER regions filtered by size, aspect ratio and extent."""
    if gray.dtype != np.uint8:
        gray = gray.astype(np.uint8)

    mser = cv2.MSER_create(delta=delta, min_area=min_area, max_area=max_area)
    regions, bboxes = mser.detectRegions(gray)
    h_img, w_img = gray.shape[:2]

    kept = []
    for region, (x, y, w, h) in zip(regions, bboxes, strict=True):
        if w < min_wh or h < min_wh or w == 0 or h == 0:
            continue
        if w > w_img * 0.5 or h > h_img * 0.5:
            continue
        if not (ar_range[0] <= w / float(h) <= ar_range[1]):
            continue
        if len(region) / float(w * h) < min_extent:
            continue
        kept.append((int(x), int(y), int(w), int(h)))
    return kept


def edge_shape_boxes_hull(gray: np.ndarray, low: int = 50, high: int = 150, min_area: int = 300,
                          max_area_ratio: float = 0.3, circularity_min: float = 0.4) -> list[BoxXYWH]:
    """Bounding boxes of compact convex hulls around Canny edge contours."""
    h_img, w_img = gray.shape[:2]
    edges = cv2.dilate(cv2.Canny(gray, low, high), np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        hull = cv2.convexHull(c)
        area = cv2.contourArea(hull)
        if area < min_area or area > h_img * w_img * max_area_ratio:
            continue
        x, y, w, h = cv2.boundingRect(hull)
        if h == 0 or not (0.6 <= w / float(h) <= 1.6):
            continue
        perimeter = cv2.arcLength(hull, True)
        if perimeter == 0:
            continue
        if 4 * np.pi * area / (perimeter ** 2) < circularity_min:
            continue
        boxes.append((int(x), int(y), int(w), int(h)))
    return boxes


def merge_boxes_nms(box_lists: list[list[BoxXYWH]], iou_thresh: float = 0.4) -> list[BoxXYWH]:
    """Merge several box lists, keeping the larger box when two overlap above iou_thresh."""
    all_boxes = [b for boxes in box_lists for b in boxes]
    all_boxes.sort(key=lambda b: b[2] * b[3], reverse=True)

    merged = []
    for b in all_boxes:
        if all(compute_iou_xywh(b, m) < iou_thresh for m in merged):
            merged.append(b)
    return merged


def propose_candidates(img_bgr: np.ndarray, hsv_set: int = 1, mser_delta: int = 5,
                       canny_low: int = 50, canny_high: int = 150, iou_thresh: float = 0.4,
                       hsv_ar_range: tuple[float, float] = (0.4, 2.5), hsv_min_extent: float = 0.25,
                       mser_ar_range: tuple[float, float] = (0.6, 1.6), mser_min_extent: float = 0.2,
                       hsv_min_area: int = 300, mser_min_wh: int = 15, edge_min_area: int = 300
                       ) -> tuple[list[BoxXYWH], dict[str, list[BoxXYWH]]]:
    """Run the three proposal methods and merge them.

    The minimum sizes decide how small a sign can be and still get a candidate.

    Returns (merged_boxes, {"hsv": ..., "mser": ..., "edge_hull": ...}).
    """
    gray_blur = cv2.GaussianBlur(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 1.0)

    b_hsv = hsv_boxes(img_bgr, set_number=hsv_set, min_area=hsv_min_area, ar_range=hsv_ar_range,
                      min_extent=hsv_min_extent)
    b_mser = mser_boxes(gray_blur, delta=mser_delta, ar_range=mser_ar_range, min_wh=mser_min_wh,
                        min_extent=mser_min_extent)
    b_edge = edge_shape_boxes_hull(gray_blur, low=canny_low, high=canny_high, min_area=edge_min_area)

    merged = merge_boxes_nms([b_hsv, b_mser, b_edge], iou_thresh=iou_thresh)
    return merged, {"hsv": b_hsv, "mser": b_mser, "edge_hull": b_edge}
