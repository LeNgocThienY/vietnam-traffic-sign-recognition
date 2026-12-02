import cv2
import numpy as np

from src.segmentation import get_hsv_ranges, generate_combined_mask


def hsv_boxes(img_bgr, set_number=2, min_area=300, max_area_ratio=0.3,
              ar_range=(0.4, 2.5), min_extent=0.25):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    ranges = get_hsv_ranges(set_number)
    mask, _, _, _ = generate_combined_mask(hsv, ranges)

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
        ar = w / float(h)
        if not (ar_range[0] <= ar <= ar_range[1]):
            continue
        extent = area / float(w * h)
        if extent < min_extent:
            continue
        boxes.append((int(x), int(y), int(w), int(h)))
    return boxes


def mser_boxes(gray, delta=5, min_area=60, max_area=14400,
               ar_range=(0.6, 1.6), min_wh=15, min_extent=0.2):
    if gray.dtype != np.uint8:
        gray = gray.astype(np.uint8)

    mser = cv2.MSER_create(delta=delta, min_area=min_area, max_area=max_area)
    regions, bboxes = mser.detectRegions(gray)
    h_img, w_img = gray.shape[:2]

    kept = []
    for region, (x, y, w, h) in zip(regions, bboxes):
        if w < min_wh or h < min_wh:
            continue
        if w > w_img * 0.5 or h > h_img * 0.5:
            continue
        if h == 0 or w == 0:
            continue
        ar = w / float(h)
        if not (ar_range[0] <= ar <= ar_range[1]):
            continue
        extent = len(region) / float(w * h)
        if extent < min_extent:
            continue
        kept.append((int(x), int(y), int(w), int(h)))
    return kept


def edge_shape_boxes_hull(gray, low=50, high=150, min_area=300,
                           max_area_ratio=0.3, circularity_min=0.4):
    h_img, w_img = gray.shape[:2]
    edges = cv2.Canny(gray, low, high)
    kernel = np.ones((3, 3), np.uint8)
    edges_dilated = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(edges_dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        hull = cv2.convexHull(c)
        area = cv2.contourArea(hull)
        if area < min_area or area > h_img * w_img * max_area_ratio:
            continue
        x, y, w, h = cv2.boundingRect(hull)
        if h == 0:
            continue
        ar = w / float(h)
        if not (0.6 <= ar <= 1.6):
            continue
        perimeter = cv2.arcLength(hull, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter ** 2)
        if circularity < circularity_min:
            continue
        boxes.append((int(x), int(y), int(w), int(h)))
    return boxes


def _iou_xywh(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def merge_boxes_nms(box_lists, iou_thresh=0.4):
    all_boxes = []
    for boxes in box_lists:
        all_boxes.extend(boxes)
    all_boxes.sort(key=lambda b: b[2] * b[3], reverse=True)

    merged = []
    for b in all_boxes:
        if all(_iou_xywh(b, m) < iou_thresh for m in merged):
            merged.append(b)
    return merged


def build_union_boxes(img_bgr, hsv_set=1, mser_delta=5, canny_low=50, canny_high=150,
                       iou_thresh=0.4, hsv_ar_range=(0.4, 2.5), hsv_min_extent=0.25,
                       mser_ar_range=(0.6, 1.6), mser_min_extent=0.2):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 1.0)

    b_hsv = hsv_boxes(img_bgr, set_number=hsv_set,
                       ar_range=hsv_ar_range, min_extent=hsv_min_extent)
    b_mser = mser_boxes(gray_blur, delta=mser_delta,
                         ar_range=mser_ar_range, min_extent=mser_min_extent)
    b_edge = edge_shape_boxes_hull(gray_blur, low=canny_low, high=canny_high)

    union_boxes = merge_boxes_nms([b_hsv, b_mser, b_edge], iou_thresh=iou_thresh)
    return union_boxes, {"hsv": b_hsv, "mser": b_mser, "edge_hull": b_edge}