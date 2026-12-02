import cv2
import numpy as np
from src.utils import compute_iou


def crop_roi(image_bgr, x, y, w, h):
    H, W = image_bgr.shape[:2]
    x0, y0 = max(int(x), 0), max(int(y), 0)
    x1, y1 = min(int(x + w), W), min(int(y + h), H)
    if x1 <= x0 or y1 <= y0:
        return image_bgr[0:0, 0:0]
    return image_bgr[y0:y1, x0:x1]


def _order_triangle_pts(pts):
    top_idx = int(np.argmin(pts[:, 1]))
    return np.roll(pts, -top_idx, axis=0)


def _order_rect_pts(pts):
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def crop_roi_warped(image_bgr, vertices, size):
    pts = np.array(vertices, dtype=np.float32)
    w, h = int(size[0]), int(size[1])
    if w <= 0 or h <= 0 or len(pts) not in (3, 4):
        return None
    try:
        if len(pts) == 3:
            pts = _order_triangle_pts(pts)
            dst = np.array([[w / 2, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
            M = cv2.getAffineTransform(pts, dst)
            return cv2.warpAffine(image_bgr, M, (w, h))
        else:
            pts = _order_rect_pts(pts)
            dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
            M = cv2.getPerspectiveTransform(pts, dst)
            return cv2.warpPerspective(image_bgr, M, (w, h))
    except cv2.error:
        return None


def is_valid_roi(w, h, min_w=10, min_h=10, min_aspect_ratio=0.3, max_aspect_ratio=3.0):
    if w <= 0 or h <= 0:
        return False, "kich thuoc khong hop le"
    if w < min_w or h < min_h:
        return False, f"qua nho ({w}x{h})"
    aspect_ratio = w / h
    if not (min_aspect_ratio <= aspect_ratio <= max_aspect_ratio):
        return False, f"aspect_ratio bat thuong ({aspect_ratio:.2f})"
    return True, "ok"


def resize_roi(crop, size=(64, 64), interpolation=cv2.INTER_AREA):
    return cv2.resize(crop, size, interpolation=interpolation)


def extract_rois(image_bgr, contour_items,
                  min_w=10, min_h=10, min_aspect_ratio=0.3, max_aspect_ratio=3.0):
    valid_rois, rejected = [], []
    for i, item in enumerate(contour_items):
        x, y, w, h = item["bounding_box"]
        ok, reason = is_valid_roi(w, h, min_w, min_h, min_aspect_ratio, max_aspect_ratio)
        if not ok:
            rejected.append({"index": i, "bounding_box": [x, y, w, h], "reason": reason})
            continue

        vertices = item.get("vertices")
        crop = None
        if vertices is not None and len(vertices) in (3, 4):
            # Tam giac/chu nhat: warp theo dinh that de chuan hoa huong/goc
            # nhin, thay vi crop thang bbox lam meo ty le vung quan tam.
            crop = crop_roi_warped(image_bgr, vertices, size=(w, h))
        if crop is None or crop.size == 0:
            # Hinh tron (khong co dinh) hoac warp that bai -> crop thang
            # theo bbox. Hinh tron doi xung xoay hoan toan nen khong can warp.
            crop = crop_roi(image_bgr, x, y, w, h)

        if crop is None or crop.size == 0:
            rejected.append({"index": i, "bounding_box": [x, y, w, h], "reason": "crop rong"})
            continue
        valid_rois.append({**item, "crop": crop})
    return valid_rois, rejected


def draw_rois(image_bgr, rois, color=(0, 255, 0), thickness=2):
    result = image_bgr.copy()
    for r in rois:
        x, y, w, h = r["bounding_box"]
        cv2.rectangle(result, (x, y), (x + w, y + h), color, thickness)
    return result


def merge_candidates(contour_items, circle_items, iou_dedup_threshold=None):
    merged = [{**c, "source": c.get("source", "contour")} for c in contour_items]

    if iou_dedup_threshold is None:
        merged.extend({**c, "source": c.get("source", "circle")} for c in circle_items)
        return merged

    contour_boxes = [(c["bounding_box"][0], c["bounding_box"][1],
                       c["bounding_box"][0] + c["bounding_box"][2],
                       c["bounding_box"][1] + c["bounding_box"][3]) for c in contour_items]
    for circle in circle_items:
        bx = circle["bounding_box"]
        cbox = (bx[0], bx[1], bx[0] + bx[2], bx[1] + bx[3])
        is_duplicate = any(compute_iou(cbox, cb) >= iou_dedup_threshold for cb in contour_boxes)
        if not is_duplicate:
            merged.append({**circle, "source": circle.get("source", "circle")})
    return merged


def apply_nms(items, iou_threshold=0.5, prioritize_source=True):
    if not items:
        return items

    def score_of(it):
        conf = it.get("confidence", 0.0)
        x, y, w, h = it["bounding_box"]
        area = w * h
        aspect_penalty = abs(1.0 - (w / h if h > 0 else 1.0))
        if prioritize_source:
            source_priority = 1 if it.get("source") == "contour" else 0
            return (source_priority, conf, area)
        return (round(conf - 0.15 * aspect_penalty, 4), area)

    scored = []
    for it in items:
        x, y, w, h = it["bounding_box"]
        scored.append((it, (x, y, x + w, y + h), score_of(it)))
    scored.sort(key=lambda t: t[2], reverse=True)

    kept = []
    while scored:
        current_item, current_box, _ = scored.pop(0)
        kept.append(current_item)
        scored = [
            (it, box, s) for (it, box, s) in scored
            if compute_iou(current_box, box) < iou_threshold
        ]
    return kept