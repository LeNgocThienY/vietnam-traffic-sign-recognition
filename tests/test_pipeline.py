from pathlib import Path

import cv2
import numpy as np

from src.config import load_pipeline_config
from src.data import label_rois, list_images, load_ground_truth, split_images
from src.features import extract_hog_features
from src.pipeline import process_image_to_rois
from src.preprocessing import preprocess

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/raw/images/0589.jpg"


def test_preprocessing_keeps_shape():
    img = cv2.imread(str(SAMPLE))
    out = preprocess(img)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_hog_feature_size():
    roi = np.random.default_rng(0).integers(0, 255, (40, 50, 3), dtype=np.uint8)
    feat, _ = extract_hog_features(roi, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
    assert feat.shape == (1764,)


def test_config_loads_and_resolves_model_paths():
    params, _, _ = load_pipeline_config(ROOT)
    assert Path(params["classifier"]["model_bin_path"]).is_absolute()
    assert tuple(params["roi"]["resize"]) == (64, 64)


def test_candidate_generation_recalls_ground_truth():
    """At least one candidate ROI should overlap a real sign in the sample image."""
    params, _, _ = load_pipeline_config(ROOT)
    img = cv2.imread(str(SAMPLE))
    _, _, _, rois, _ = process_image_to_rois(img, params)
    gt = load_ground_truth(ROOT / "data/raw/labels/0589.txt", img.shape)
    assert rois and gt
    labels = [cls for _, cls, _ in label_rois(rois, gt, iou_threshold=0.5)]
    assert any(c != -1 for c in labels)


def test_label_rois_assigns_background():
    rois = [{"bounding_box": [0, 0, 10, 10]}, {"bounding_box": [100, 100, 10, 10]}]
    gt = [(7, (0, 0, 10, 10))]
    labels = [c for _, c, _ in label_rois(rois, gt)]
    assert labels == [7, -1]


def test_split_by_image():
    paths = list_images(ROOT / "data/raw/images")
    train, val = split_images(paths, {"0589"})
    assert [p.stem for p in val] == ["0589"] and len(train) == len(paths) - 1


def test_save_config_round_trip(tmp_path):
    from src.config import load_config, save_config

    cfg, _, config_path = load_config(ROOT)
    out = tmp_path / "config.yaml"
    out.write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
    save_config(cfg, out)
    assert out.read_text(encoding="utf-8") == config_path.read_text(encoding="utf-8")
