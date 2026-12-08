"""ROI extraction: merge candidates, suppress duplicates and crop regions for classification.

augment_roi makes the randomly warped training crops used by scripts/train.py.
"""
from __future__ import annotations

import cv2
import numpy as np

from src.boxes import compute_iou, xywh_to_xyxy


def crop_roi(image_bgr: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    """Axis-aligned crop clipped to the image (empty array if nothing is left)."""
    img_h, img_w = image_bgr.shape[:2]
    x0, y0 = max(int(x), 0), max(int(y), 0)
    x1, y1 = min(int(x + w), img_w), min(int(y + h), img_h)
    if x1 <= x0 or y1 <= y0:
        return image_bgr[0:0, 0:0]
    return image_bgr[y0:y1, x0:x1]


def _order_triangle_pts(pts: np.ndarray) -> np.ndarray:
    """Start from the top vertex."""
    return np.roll(pts, -int(np.argmin(pts[:, 1])), axis=0)


def _order_rect_pts(pts: np.ndarray) -> np.ndarray:
    """Order as top-left, top-right, bottom-right, bottom-left."""
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(diff)], pts[np.argmax(s)], pts[np.argmax(diff)]],
                    dtype=np.float32)


def crop_roi_warped(image_bgr: np.ndarray, vertices: list, size: tuple[int, int]) -> np.ndarray | None:
    """Warp a triangle (affine) or quadrilateral (perspective) onto an upright w x h patch."""
    pts = np.array(vertices, dtype=np.float32)
    w, h = int(size[0]), int(size[1])
    if w <= 0 or h <= 0 or len(pts) not in (3, 4):
        return None
    try:
        if len(pts) == 3:
            dst = np.array([[w / 2, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
            matrix = cv2.getAffineTransform(_order_triangle_pts(pts), dst)
            return cv2.warpAffine(image_bgr, matrix, (w, h))
        dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(_order_rect_pts(pts), dst)
        return cv2.warpPerspective(image_bgr, matrix, (w, h))
    except cv2.error:
        return None


def is_valid_roi(w: int, h: int, min_w: int = 10, min_h: int = 10, min_aspect_ratio: float = 0.3,
                 max_aspect_ratio: float = 3.0) -> tuple[bool, str]:
    """Size and aspect-ratio filter. Returns (ok, reason)."""
    if w <= 0 or h <= 0:
        return False, "invalid size"
    if w < min_w or h < min_h:
        return False, f"too small ({w}x{h})"
    aspect_ratio = w / h
    if not (min_aspect_ratio <= aspect_ratio <= max_aspect_ratio):
        return False, f"unusual aspect ratio ({aspect_ratio:.2f})"
    return True, "ok"


def resize_roi(crop: np.ndarray, size: tuple[int, int] = (64, 64),
               interpolation: int = cv2.INTER_AREA) -> np.ndarray:
    return cv2.resize(crop, size, interpolation=interpolation)


def extract_rois(image_bgr: np.ndarray, items: list[dict], min_w: int = 10, min_h: int = 10,
                 min_aspect_ratio: float = 0.3, max_aspect_ratio: float = 3.0
                 ) -> tuple[list[dict], list[dict]]:
    """Crop every valid candidate. Returns (rois with a "crop" key, rejected candidates).

    Triangles and rectangles are warped by their vertices to normalise the
    viewing angle; circles (rotation invariant) and failed warps use the box.
    """
    valid_rois, rejected = [], []
    for i, item in enumerate(items):
        x, y, w, h = item["bounding_box"]
        ok, reason = is_valid_roi(w, h, min_w, min_h, min_aspect_ratio, max_aspect_ratio)
        if not ok:
            rejected.append({"index": i, "bounding_box": [x, y, w, h], "reason": reason})
            continue

        vertices = item.get("vertices")
        crop = None
        if vertices is not None and len(vertices) in (3, 4):
            crop = crop_roi_warped(image_bgr, vertices, size=(w, h))
        if crop is None or crop.size == 0:
            crop = crop_roi(image_bgr, x, y, w, h)
        if crop is None or crop.size == 0:
            rejected.append({"index": i, "bounding_box": [x, y, w, h], "reason": "empty crop"})
            continue
        valid_rois.append({**item, "crop": crop})
    return valid_rois, rejected


def merge_candidates(contour_items: list[dict], shape_items: list[dict]) -> list[dict]:
    """Concatenate region proposals and shape detections, tagging each with its source.

    Nothing is dropped here; apply_nms() decides which candidates survive.
    """
    return ([{**c, "source": c.get("source", "contour")} for c in contour_items]
            + [{**c, "source": c.get("source", "circle")} for c in shape_items])


def apply_nms(items: list[dict], iou_threshold: float = 0.5, prioritize_source: bool = True) -> list[dict]:
    """Greedy non-maximum suppression on dicts with "bounding_box" (x, y, w, h).

    prioritize_source=True ranks region proposals ("contour") first, then by
    confidence and area. Otherwise items are ranked by confidence, penalised
    for non-square boxes.
    """
    if not items:
        return items

    def score_of(it):
        conf = it.get("confidence", 0.0)
        _, _, w, h = it["bounding_box"]
        if prioritize_source:
            return (1 if it.get("source") == "contour" else 0, conf, w * h)
        aspect_penalty = abs(1.0 - (w / h if h > 0 else 1.0))
        return (round(conf - 0.15 * aspect_penalty, 4), w * h)

    scored = sorted(((it, xywh_to_xyxy(it["bounding_box"]), score_of(it)) for it in items),
                    key=lambda t: t[2], reverse=True)
    kept = []
    while scored:
        current_item, current_box, _ = scored.pop(0)
        kept.append(current_item)
        scored = [t for t in scored if compute_iou(current_box, t[1]) < iou_threshold]
    return kept


def augment_roi(image: np.ndarray, box, size: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Warp a jittered, rotated and tilted version of box onto a size patch.

    The four corners of the box are moved independently (up to 12% of its size)
    and rotated by up to 12 degrees, which mimics signs seen at an angle and
    proposals that are slightly off. Brightness and contrast are also varied.
    """
    x, y, w, h = box
    corners = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)
    corners += rng.uniform(-0.12, 0.12, size=(4, 2)).astype(np.float32) * [w, h]
    angle = np.deg2rad(rng.uniform(-12, 12))
    center = corners.mean(axis=0)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float32)
    corners = (corners - center) @ rot.T + center
    dst = np.array([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]], dtype=np.float32)
    patch = cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, dst), size,
                                flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    return cv2.convertScaleAbs(patch, alpha=rng.uniform(0.75, 1.25), beta=rng.uniform(-20, 20))
