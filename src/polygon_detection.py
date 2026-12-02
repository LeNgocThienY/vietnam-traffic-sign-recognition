import cv2
import numpy as np

def preprocess_for_polygon(image_bgr):
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

def _polygon_interior_angles(approx):
    pts = approx.reshape(-1, 2).astype(np.float64)
    n = len(pts)
    angles = []
    for i in range(n):
        p_prev, p_curr, p_next = pts[i - 1], pts[i], pts[(i + 1) % n]
        v1, v2 = p_prev - p_curr, p_next - p_curr
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
        cos_angle = np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)
        angles.append(np.degrees(np.arccos(cos_angle)))
    return angles


def _merge_collinear_vertices(approx, angle_thresh_deg=160):
    pts = approx.reshape(-1, 2)
    n = len(pts)
    if n <= 3:
        return approx
    angles = _polygon_interior_angles(approx)
    keep = [pts[i] for i in range(n) if angles[i] < angle_thresh_deg]
    if len(keep) < 3:
        return approx  # an toàn: không gộp quá tay làm mất hết đỉnh
    return np.array(keep, dtype=approx.dtype).reshape(-1, 1, 2)


def is_roughly_equilateral(approx, min_angle_deg=12, max_side_ratio=5.0):
    pts = approx.reshape(-1, 2).astype(np.float64)
    if len(pts) != 3:
        return False
    angles = _polygon_interior_angles(approx)
    if min(angles) < min_angle_deg:
        return False  # góc quá nhọn -> hình dẹt do nhiễu, không phải biển thật
    sides = [np.linalg.norm(pts[i] - pts[(i + 1) % 3]) for i in range(3)]
    if max(sides) / (min(sides) + 1e-6) > max_side_ratio:
        return False  # cạnh dài/ngắn chênh lệch quá mức
    return True


def is_roughly_rectangular(approx, min_extent=0.70, max_aspect=5.0, angle_tol=None):
    pts = approx.reshape(-1, 2).astype(np.float32)
    if len(pts) != 4:
        return False
    contour_area = cv2.contourArea(pts)
    if contour_area <= 0:
        return False
    (_, (w, h), _) = cv2.minAreaRect(pts)
    if w <= 0 or h <= 0:
        return False
    rect_area = w * h
    if rect_area <= 0:
        return False
    if (contour_area / rect_area) < min_extent:
        return False

    aspect = max(w, h) / min(w, h)
    if aspect > max_aspect:
        return False

    if angle_tol is not None:
        angles = _polygon_interior_angles(approx.reshape(-1, 1, 2))
        if any(abs(a - 90) > angle_tol for a in angles):
            return False

    return True

def _color_plausibility_triangle(image_bgr, approx, min_red_ratio=0.15,
                                  min_yellow_fill=0.35, border_thickness=4):
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    pts = approx.reshape(-1, 1, 2).astype(np.int32)

    border_mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    cv2.polylines(border_mask, [pts], isClosed=True, color=255, thickness=border_thickness)
    border_px = hsv[border_mask == 255]
    if len(border_px) == 0:
        return False
    h, s, v = border_px[:, 0], border_px[:, 1], border_px[:, 2]
    red = ((h <= 10) | (h >= 170)) & (s >= 60) & (v >= 60)
    if (red.sum() / len(border_px)) < min_red_ratio:
        return False

    fill_mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    cv2.fillPoly(fill_mask, [pts], 255)
    interior_px = hsv[fill_mask == 255]
    if len(interior_px) == 0:
        return False
    hi, si, vi = interior_px[:, 0], interior_px[:, 1], interior_px[:, 2]
    yellow = (hi >= 15) & (hi <= 40) & (si >= 60) & (vi >= 80)
    yellow_fill_ratio = yellow.sum() / len(interior_px)

    return yellow_fill_ratio >= min_yellow_fill


def detect_polygons(gray, image_bgr=None, target_sides=3, canny_low=50, canny_high=150,
                     min_area=300, max_area_ratio=0.3, approx_eps_ratio=0.03,
                     min_angle_deg=12, max_side_ratio=5.0, min_extent=0.70,
                     max_aspect=5.0, angle_tol=None,
                     min_red_ratio=None, min_yellow_fill=0.35):

    assert target_sides in (3, 4), "target_sides chỉ hỗ trợ 3 (tam giác) hoặc 4 (chữ nhật)"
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
        approx = cv2.approxPolyDP(hull, approx_eps_ratio * peri, True)
        approx = _merge_collinear_vertices(approx)
        if len(approx) != target_sides:
            continue

        if target_sides == 3 and not is_roughly_equilateral(approx, min_angle_deg, max_side_ratio):
            continue
        if target_sides == 3 and min_red_ratio is not None and image_bgr is not None:
            if not _color_plausibility_triangle(image_bgr, approx, min_red_ratio, min_yellow_fill):
                continue
        if target_sides == 4 and not is_roughly_rectangular(approx, min_extent, max_aspect=max_aspect, angle_tol=angle_tol):
            continue

        x, y, w, h = cv2.boundingRect(hull)
        if w == 0 or h == 0:
            continue

        confidence = area / (w * h)

        results.append({
            "x": int(x + w / 2), "y": int(y + h / 2),
            "bounding_box": [int(x), int(y), int(w), int(h)],
            "confidence": round(float(confidence), 4),
            "vertices": approx.reshape(-1, 2).tolist(),
            "source": shape_name,
        })

    return results


def draw_polygons(image_bgr, polygons, color=(0, 255, 255), thickness=2):
    result = image_bgr.copy()
    for p in polygons:
        pts = np.array(p["vertices"], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(result, [pts], isClosed=True, color=color, thickness=thickness)
        cv2.circle(result, (p["x"], p["y"]), 2, (0, 0, 255), 3)
    return result