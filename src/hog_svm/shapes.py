"""Shape verification: Hough circles and polygon approximation (triangles, rectangles).

Every detector returns a list of candidate dicts with at least
"bounding_box" (x, y, w, h), "confidence" and "source".
"""
from __future__ import annotations

import cv2
import numpy as np


def _red_blue_masks(hsv_pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, s, v = hsv_pixels[:, 0], hsv_pixels[:, 1], hsv_pixels[:, 2]
    saturated = (s >= 60) & (v >= 60)
    red = ((h <= 10) | (h >= 170)) & saturated
    blue = (h >= 100) & (h <= 130) & saturated
    return red, blue


# ----------------------------------------------------------------------------- circles

def preprocess_for_hough(image_bgr: np.ndarray, blur_ksize: int = 5) -> np.ndarray:
    """Grayscale + median blur, which reduces false circles from texture."""
    return cv2.medianBlur(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY), blur_ksize)


def compute_circle_confidence(edges: np.ndarray, x: int, y: int, r: int, n_samples: int = 72) -> float:
    """Fraction of points sampled on the circle that lie on (or next to) an edge pixel."""
    h, w = edges.shape[:2]
    hits = 0
    for i in range(n_samples):
        theta = 2 * np.pi * i / n_samples
        px = int(x + r * np.cos(theta))
        py = int(y + r * np.sin(theta))
        if 0 <= px < w and 0 <= py < h:
            region = edges[max(py - 1, 0):py + 2, max(px - 1, 0):px + 2]
            if region.size > 0 and region.max() > 0:
                hits += 1
    return hits / n_samples


def _ring_color_ratio(image_bgr: np.ndarray, x: int, y: int, r: int, ring_width: int = 4) -> float:
    """Share of ring pixels that are red (prohibitory) or blue (mandatory), in [0, 1]."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    cv2.circle(mask, (int(x), int(y)), int(r), 255, thickness=ring_width)
    ring_px = hsv[mask == 255]
    if len(ring_px) == 0:
        return 0.0
    red, blue = _red_blue_masks(ring_px)
    return float(max(red.sum(), blue.sum()) / len(ring_px))


def detect_circles(gray: np.ndarray, image_bgr: np.ndarray | None = None, dp: float = 1.2,
                   min_dist: int = 30, param1: int = 100, param2: int = 30, min_radius: int = 10,
                   max_radius: int = 100, min_color_ratio: float | None = None) -> list[dict]:
    """Detect circular signs with the Hough transform.

    Confidence is the edge support of the circle, weighted by the ring colour
    ratio when the colour image is given.
    """
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=dp, minDist=min_dist,
        param1=param1, param2=param2, minRadius=min_radius, maxRadius=max_radius,
    )
    if circles is None:
        return []

    edges = cv2.Canny(gray, param1 // 2, param1)
    results = []
    for x, y, r in np.round(circles[0, :]).astype(int):
        color_ratio = None
        if image_bgr is not None:
            color_ratio = _ring_color_ratio(image_bgr, x, y, r)
            if min_color_ratio is not None and color_ratio < min_color_ratio:
                continue

        confidence = compute_circle_confidence(edges, x, y, r)
        if color_ratio is not None:
            confidence *= 0.5 + 0.5 * min(color_ratio, 1.0)

        results.append({
            "x": int(x), "y": int(y), "radius": int(r),
            "bounding_box": [max(int(x - r), 0), max(int(y - r), 0), int(2 * r), int(2 * r)],
            "confidence": round(float(confidence), 4),
            "source": "circle",
        })
    return results


# ----------------------------------------------------------------------------- polygons

def preprocess_for_polygon(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


def _polygon_interior_angles(approx: np.ndarray) -> list[float]:
    pts = approx.reshape(-1, 2).astype(np.float64)
    n = len(pts)
    angles = []
    for i in range(n):
        v1, v2 = pts[i - 1] - pts[i], pts[(i + 1) % n] - pts[i]
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
        angles.append(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))))
    return angles


def _merge_collinear_vertices(approx: np.ndarray, angle_thresh_deg: float = 160) -> np.ndarray:
    """Drop near-straight vertices (angle >= angle_thresh_deg) left by approxPolyDP."""
    pts = approx.reshape(-1, 2)
    if len(pts) <= 3:
        return approx
    angles = _polygon_interior_angles(approx)
    keep = [pts[i] for i in range(len(pts)) if angles[i] < angle_thresh_deg]
    if len(keep) < 3:
        return approx  # never collapse the polygon below a triangle
    return np.array(keep, dtype=approx.dtype).reshape(-1, 1, 2)


def is_roughly_equilateral(approx: np.ndarray, min_angle_deg: float = 12,
                           max_side_ratio: float = 5.0) -> bool:
    """Reject slivers: very sharp angles or very unequal sides are noise, not signs."""
    pts = approx.reshape(-1, 2).astype(np.float64)
    if len(pts) != 3:
        return False
    if min(_polygon_interior_angles(approx)) < min_angle_deg:
        return False
    sides = [np.linalg.norm(pts[i] - pts[(i + 1) % 3]) for i in range(3)]
    return max(sides) / (min(sides) + 1e-6) <= max_side_ratio


def is_roughly_rectangular(approx: np.ndarray, min_extent: float = 0.70, max_aspect: float = 5.0,
                           angle_tol: float | None = None) -> bool:
    """Check fill ratio against the min-area rectangle, aspect ratio and (optionally) right angles."""
    pts = approx.reshape(-1, 2).astype(np.float32)
    if len(pts) != 4:
        return False
    contour_area = cv2.contourArea(pts)
    if contour_area <= 0:
        return False
    _, (w, h), _ = cv2.minAreaRect(pts)
    if w <= 0 or h <= 0:
        return False
    if contour_area / (w * h) < min_extent:
        return False
    if max(w, h) / min(w, h) > max_aspect:
        return False
    if angle_tol is not None:
        angles = _polygon_interior_angles(approx.reshape(-1, 1, 2))
        if any(abs(a - 90) > angle_tol for a in angles):
            return False
    return True


def _color_plausibility_triangle(image_bgr: np.ndarray, approx: np.ndarray, min_red_ratio: float = 0.15,
                                 min_yellow_fill: float = 0.35, border_thickness: int = 4) -> bool:
    """Vietnamese warning signs have a red border and a yellow interior."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    pts = approx.reshape(-1, 1, 2).astype(np.int32)

    border_mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    cv2.polylines(border_mask, [pts], isClosed=True, color=255, thickness=border_thickness)
    border_px = hsv[border_mask == 255]
    if len(border_px) == 0:
        return False
    red, _ = _red_blue_masks(border_px)
    if red.sum() / len(border_px) < min_red_ratio:
        return False

    fill_mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    cv2.fillPoly(fill_mask, [pts], 255)
    interior_px = hsv[fill_mask == 255]
    if len(interior_px) == 0:
        return False
    hi, si, vi = interior_px[:, 0], interior_px[:, 1], interior_px[:, 2]
    yellow = (hi >= 15) & (hi <= 40) & (si >= 60) & (vi >= 80)
    return yellow.sum() / len(interior_px) >= min_yellow_fill


def detect_polygons(gray: np.ndarray, image_bgr: np.ndarray | None = None, target_sides: int = 3,
                    canny_low: int = 50, canny_high: int = 150, min_area: int = 300,
                    max_area_ratio: float = 0.3, approx_eps_ratio: float = 0.03,
                    min_angle_deg: float = 12, max_side_ratio: float = 5.0, min_extent: float = 0.70,
                    max_aspect: float = 5.0, angle_tol: float | None = None,
                    min_red_ratio: float | None = None, min_yellow_fill: float = 0.35) -> list[dict]:
    """Detect triangles (target_sides=3) or rectangles (target_sides=4) from Canny contours.

    Confidence is the fill ratio of the convex hull inside its bounding box.
    """
    if target_sides not in (3, 4):
        raise ValueError("target_sides must be 3 (triangle) or 4 (rectangle)")
    shape_name = "triangle" if target_sides == 3 else "rectangle"

    h_img, w_img = gray.shape[:2]
    edges = cv2.Canny(gray, canny_low, canny_high)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    results = []
    for c in contours:
        hull = cv2.convexHull(c)
        area = cv2.contourArea(hull)
        if area < min_area or area > h_img * w_img * max_area_ratio:
            continue
        peri = cv2.arcLength(hull, True)
        if peri == 0:
            continue
        approx = _merge_collinear_vertices(cv2.approxPolyDP(hull, approx_eps_ratio * peri, True))
        if len(approx) != target_sides:
            continue

        if target_sides == 3:
            if not is_roughly_equilateral(approx, min_angle_deg, max_side_ratio):
                continue
            if min_red_ratio is not None and image_bgr is not None and \
                    not _color_plausibility_triangle(image_bgr, approx, min_red_ratio, min_yellow_fill):
                continue
        elif not is_roughly_rectangular(approx, min_extent, max_aspect=max_aspect, angle_tol=angle_tol):
            continue

        x, y, w, h = cv2.boundingRect(hull)
        if w == 0 or h == 0:
            continue
        results.append({
            "x": int(x + w / 2), "y": int(y + h / 2),
            "bounding_box": [int(x), int(y), int(w), int(h)],
            "confidence": round(float(area / (w * h)), 4),
            "vertices": approx.reshape(-1, 2).tolist(),
            "source": shape_name,
        })
    return results
