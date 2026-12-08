"""YOLOv8n detector: load the fine-tuned weights and return detections in the pipeline's format."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def boxes_to_detections(xyxy: np.ndarray, classes: np.ndarray, scores: np.ndarray) -> list[dict]:
    """Convert YOLO outputs to dicts with bounding_box (x, y, w, h), predicted_class and confidence."""
    return [
        {"bounding_box": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
         "predicted_class": int(c), "confidence": float(s)}
        for (x1, y1, x2, y2), c, s in zip(xyxy, classes, scores, strict=True)
    ]


class YoloDetector:
    """Thin wrapper around an Ultralytics YOLO model, run on the CPU by default."""

    def __init__(self, weights: str | Path, device: str = "cpu"):
        from ultralytics import YOLO  # imported lazily: only needed for this detector

        self.model = YOLO(str(weights))
        self.device = device

    def predict_raw(self, image, conf: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unrounded (x1, y1, x2, y2) boxes, class ids and scores for an image path or BGR array."""
        source = str(image) if isinstance(image, (str, Path)) else image
        boxes = self.model.predict(source, conf=conf, device=self.device, verbose=False)[0].boxes
        return boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy()

    def __call__(self, image, conf: float = 0.25) -> list[dict]:
        """Detect signs in an image path or BGR array; keeps boxes with confidence >= conf."""
        return boxes_to_detections(*self.predict_raw(image, conf))
