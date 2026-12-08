import numpy as np
import pytest

from src.data import load_class_names
from src.weights import get_weights
from src.yolo import boxes_to_detections


def test_class_names_are_aligned():
    names = {lang: load_class_names(lang) for lang in ("vi", "en", "code")}
    assert all(len(n) == 52 for n in names.values())


def test_boxes_to_detections_uses_xywh():
    dets = boxes_to_detections(np.array([[10.0, 20.0, 50.0, 80.0]]), np.array([3.0]), np.array([0.9]))
    expected = {"bounding_box": [10, 20, 40, 60], "predicted_class": 3, "confidence": pytest.approx(0.9)}
    assert dets == [expected]


def test_get_weights_missing_without_download(tmp_path):
    with pytest.raises(FileNotFoundError):
        get_weights("missing.pt", model_dir=tmp_path, download=False)
