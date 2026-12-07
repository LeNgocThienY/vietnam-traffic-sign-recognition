"""Drawing helpers for notebooks, the CLI and the web demo."""
from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Fonts with Vietnamese glyphs, tried in order (Windows, Linux, macOS)
_FONT_CANDIDATES = (
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)


def show_images(images: Sequence[np.ndarray], titles: Sequence[str], figsize: tuple = (18, 5)) -> None:
    """Show BGR images side by side with matplotlib."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(images), figsize=figsize)
    if len(images) == 1:
        axes = [axes]
    for ax, img, title in zip(axes, images, titles, strict=False):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def draw_boxes(img_bgr: np.ndarray, boxes: Sequence, color: tuple = (0, 255, 0),
               thickness: int = 2) -> np.ndarray:
    """Draw (x, y, w, h) boxes on a copy of the image."""
    vis = img_bgr.copy()
    for x, y, w, h in boxes:
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, thickness)
    return vis


def draw_rois(image_bgr: np.ndarray, rois: Sequence[dict], color: tuple = (0, 255, 0),
              thickness: int = 2) -> np.ndarray:
    """Draw the bounding box of each ROI / candidate dict."""
    return draw_boxes(image_bgr, [r["bounding_box"] for r in rois], color, thickness)


def draw_circles(image_bgr: np.ndarray, circles: Sequence[dict], color: tuple = (255, 0, 255),
                 thickness: int = 2) -> np.ndarray:
    """Draw circles from shapes.detect_circles()."""
    result = image_bgr.copy()
    for c in circles:
        cv2.circle(result, (c["x"], c["y"]), c["radius"], color, thickness)
        cv2.circle(result, (c["x"], c["y"]), 2, (0, 0, 255), 3)
    return result


def draw_polygons(image_bgr: np.ndarray, polygons: Sequence[dict], color: tuple = (0, 255, 255),
                  thickness: int = 2) -> np.ndarray:
    """Draw polygons from shapes.detect_polygons()."""
    result = image_bgr.copy()
    for p in polygons:
        pts = np.array(p["vertices"], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(result, [pts], isClosed=True, color=color, thickness=thickness)
        cv2.circle(result, (p["x"], p["y"]), 2, (0, 0, 255), 3)
    return result


@cache
def _get_font(size: int = 18) -> ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_detections(image_bgr: np.ndarray, detections: Sequence[dict],
                    class_names: Sequence[str] | None = None, color: tuple = (0, 255, 0)) -> np.ndarray:
    """Draw boxes with a filled label (class name and confidence).

    Uses PIL so Vietnamese text renders correctly. Line width and font size
    scale with the image so labels stay readable on large photos.
    """
    pil_img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    img_w, img_h = pil_img.size
    scale = max(img_w, img_h) / 960
    font = _get_font(max(12, round(14 * scale)))
    line_width = max(2, round(2 * scale))
    pad = max(2, round(3 * scale))
    color_rgb = (color[2], color[1], color[0])
    placed: list[tuple[int, int, int, int]] = []

    def overlaps(rect):
        return any(rect[0] < r[2] and r[0] < rect[2] and rect[1] < r[3] and r[1] < rect[3] for r in placed)

    for det in sorted(detections, key=lambda d: d["bounding_box"][1]):
        x, y, w, h = det["bounding_box"]
        cls = det["predicted_class"]
        conf = det.get("confidence")
        name = class_names[cls] if class_names and 0 <= cls < len(class_names) else str(cls)
        label = f"{name} {conf:.2f}" if conf is not None else name

        draw.rectangle([x, y, x + w, y + h], outline=color_rgb, width=line_width)

        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        text_w, text_h = right - left, bottom - top
        box_w, box_h = text_w + 2 * pad, text_h + 2 * pad
        lx = min(max(x, 0), max(img_w - box_w, 0))
        # Try above the box, then below, then further away, so labels do not cover each other
        candidates = ([y - box_h, y + h] + [y - box_h * k for k in range(2, 6)]
                      + [y + h + box_h * k for k in range(1, 5)])
        candidates = [c for c in candidates if 0 <= c <= img_h - box_h] or [max(y - box_h, 0)]
        ly = next((c for c in candidates if not overlaps((lx, c, lx + box_w, c + box_h))), candidates[0])
        placed.append((lx, ly, lx + box_w, ly + box_h))
        draw.rectangle([lx, ly, lx + box_w, ly + box_h], fill=color_rgb)
        draw.text((lx + pad - left, ly + pad - top), label, font=font, fill=(0, 0, 0))

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
