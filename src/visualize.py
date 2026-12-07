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
    """Draw boxes with class name and confidence. Uses PIL so Vietnamese text renders correctly."""
    pil_img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = _get_font(18)
    color_rgb = (color[2], color[1], color[0])

    for det in detections:
        x, y, w, h = det["bounding_box"]
        cls = det["predicted_class"]
        conf = det.get("confidence")
        name = class_names[cls] if class_names and 0 <= cls < len(class_names) else str(cls)
        label = f"{name} {conf:.2f}" if conf is not None else name

        draw.rectangle([x, y, x + w, y + h], outline=color_rgb, width=2)
        draw.text((x, max(y - 22, 0)), label, font=font, fill=color_rgb)

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
