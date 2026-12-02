import cv2
import numpy as np

def preprocess_for_hough(image_bgr, blur_ksize=5):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, blur_ksize)
    return gray


def compute_circle_confidence(edges, x, y, r, n_samples=72):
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


def _ring_color_ratio(image_bgr, x, y, r, ring_width=4):
    """Tỉ lệ pixel viền có màu đỏ (biển cấm) hoặc xanh dương (biển hiệu lệnh).
    Trả về ratio liên tục (0-1), gộp thẳng vào confidence khi build kết quả
    -- không cần một bước ranking/NMS riêng để dùng giá trị này."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    cv2.circle(mask, (int(x), int(y)), int(r), 255, thickness=ring_width)
    ring_px = hsv[mask == 255]
    if len(ring_px) == 0:
        return 0.0
    h, s, v = ring_px[:, 0], ring_px[:, 1], ring_px[:, 2]
    red = ((h <= 10) | (h >= 170)) & (s >= 60) & (v >= 60)
    blue = (h >= 100) & (h <= 130) & (s >= 60) & (v >= 60)
    return float(max(red.sum(), blue.sum()) / len(ring_px))


def detect_circles(gray, image_bgr=None, dp=1.2, min_dist=30, param1=100, param2=30,
                    min_radius=10, max_radius=100, min_color_ratio=None):
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=dp, minDist=min_dist,
        param1=param1, param2=param2,
        minRadius=min_radius, maxRadius=max_radius,
    )
    results = []
    if circles is None:
        return results

    edges = cv2.Canny(gray, param1 // 2, param1)
    circles = np.round(circles[0, :]).astype(int)

    for (x, y, r) in circles:
        color_ratio = None
        if image_bgr is not None:
            color_ratio = _ring_color_ratio(image_bgr, x, y, r)
            if min_color_ratio is not None and color_ratio < min_color_ratio:
                continue

        edge_conf = compute_circle_confidence(edges, x, y, r)
        # Gộp màu thẳng vào confidence -- pipeline NMS (apply_nms) đã ưu tiên
        # theo confidence sẵn, nên không cần bước ranking riêng ở file này.
        confidence = edge_conf * (0.5 + 0.5 * min(color_ratio, 1.0)) if color_ratio is not None else edge_conf

        bbox_x, bbox_y = max(int(x - r), 0), max(int(y - r), 0)
        bbox_w, bbox_h = int(2 * r), int(2 * r)
        results.append({
            "x": int(x), "y": int(y), "radius": int(r),
            "bounding_box": [bbox_x, bbox_y, bbox_w, bbox_h],
            "confidence": round(float(confidence), 4),
            "source": "circle",
        })
    return results

def draw_circles(image_bgr, circles, color=(255, 0, 255), thickness=2):
    result = image_bgr.copy()
    for c in circles:
        cv2.circle(result, (c["x"], c["y"]), c["radius"], color, thickness)
        cv2.circle(result, (c["x"], c["y"]), 2, (0, 0, 255), 3)
    return result