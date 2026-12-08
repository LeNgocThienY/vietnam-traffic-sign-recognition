"""Dataset access: image listing, YOLO label parsing, train / validation split and ROI labelling."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

from src.boxes import compute_iou, xywh_to_xyxy
from src.config import PROJECT_ROOT

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
CLASS_FILES = {"vi": "classes_vie.txt", "en": "classes_en.txt", "code": "classes.txt"}
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def get_image_dirs(cfg: dict, project_root: Path) -> tuple[Path, Path]:
    """Return the raw image and label folders configured in config.yaml."""
    raw = Path(project_root) / cfg["paths"]["data_raw"]
    return raw / "images", raw / "labels"


def load_class_names(lang: str = "vi", raw_dir: str | Path = RAW_DIR) -> list[str]:
    """The 52 class names in Vietnamese ("vi"), English ("en") or as sign codes ("code")."""
    with open(Path(raw_dir) / CLASS_FILES[lang], encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def list_images(image_dir: str | Path, extensions: Iterable[str] = IMAGE_EXTENSIONS) -> list[Path]:
    """Sorted image files in a folder."""
    extensions = {e.lower() for e in extensions}
    return sorted(p for p in Path(image_dir).iterdir() if p.suffix.lower() in extensions)


def load_image(path: str | Path) -> np.ndarray | None:
    """Read an image as BGR, or None if it cannot be decoded."""
    return cv2.imread(str(path))


def read_label_boxes(label_path: str | Path, image_shape: tuple) -> list[dict]:
    """Parse a label file into pixel boxes.

    Accepts YOLO lines (class cx cy w h, normalised to [0, 1]) and absolute
    pixel boxes (x y w h). Returns dicts with keys x1, y1, x2, y2, w, h, area, class.
    """
    label_path = Path(label_path)
    img_h, img_w = image_shape[:2]
    if not label_path.exists():
        return []

    with open(label_path, encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    boxes = []
    for line in lines:
        try:
            nums = [float(v) for v in line.replace(",", " ").split()]
        except ValueError:
            continue

        cls_id = None
        if len(nums) >= 5:
            cls_id = int(nums[0])
            a, b, c, d = nums[1:5]
        elif len(nums) == 4:
            a, b, c, d = nums
        else:
            continue

        if max(a, b, c, d) <= 1.0:
            w, h = c * img_w, d * img_h
            x1, y1 = a * img_w - w / 2, b * img_h - h / 2
        else:
            x1, y1, w, h = a, b, c, d

        x2, y2 = x1 + w, y1 + h
        x1 = int(np.clip(round(x1), 0, img_w - 1))
        y1 = int(np.clip(round(y1), 0, img_h - 1))
        x2 = int(np.clip(round(x2), 0, img_w - 1))
        y2 = int(np.clip(round(y2), 0, img_h - 1))

        boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                      "w": x2 - x1, "h": y2 - y1, "area": (x2 - x1) * (y2 - y1),
                      "class": cls_id})
    return boxes


def load_ground_truth(label_path: str | Path, image_shape: tuple) -> list[tuple[int, tuple]]:
    """Return [(class_id, (x1, y1, x2, y2)), ...] in pixel coordinates."""
    return [
        (b["class"], (b["x1"], b["y1"], b["x2"], b["y2"]))
        for b in read_label_boxes(label_path, image_shape)
        if b.get("class") is not None
    ]


def read_split(split_file: str | Path) -> set[str]:
    """Image stems listed in a split file (one path or file name per line)."""
    with open(split_file, encoding="utf-8") as f:
        return {Path(line.strip()).stem for line in f if line.strip()}


def split_images(image_paths: Iterable[Path], val_stems: set[str]) -> tuple[list[Path], list[Path]]:
    """Split by source image: images listed in val_stems go to validation, the rest to training."""
    image_paths = list(image_paths)
    train = [p for p in image_paths if p.stem not in val_stems]
    val = [p for p in image_paths if p.stem in val_stems]
    return train, val


def label_rois(rois: list[dict], ground_truth: list[tuple[int, tuple]],
               iou_threshold: float = 0.5) -> list[tuple[dict, int, float]]:
    """Give each ROI the class of its best-matching ground-truth box, or -1 for background.

    Returns (roi, class_id, best_iou) for every ROI.
    """
    labelled = []
    for roi in rois:
        box = xywh_to_xyxy(roi["bounding_box"])
        best_iou, best_cls = 0.0, -1
        for cls, gt_box in ground_truth:
            iou = compute_iou(box, gt_box)
            if iou > best_iou:
                best_iou, best_cls = iou, cls
        labelled.append((roi, best_cls if best_iou >= iou_threshold else -1, best_iou))
    return labelled
