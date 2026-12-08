from pathlib import Path

import cv2
import numpy as np

from src.config import load_pipeline_config
from src.data import label_rois, list_images, load_ground_truth, split_images
from src.hog_svm.features import extract_hog_features
from src.hog_svm.pipeline import process_image_to_rois
from src.hog_svm.preprocessing import preprocess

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


def test_hog_without_visualisation_matches():
    roi = np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    full, _ = extract_hog_features(roi)
    fast, vis = extract_hog_features(roi, visualize=False)
    assert vis is None and np.allclose(full, fast)


def test_augment_roi_returns_patch_of_requested_size():
    from src.hog_svm.roi import augment_roi
    img = cv2.imread(str(SAMPLE))
    rng = np.random.default_rng(0)
    patch = augment_roi(img, (100, 100, 40, 40), (64, 64), rng)
    assert patch.shape == (64, 64, 3) and patch.dtype == np.uint8


def test_smaller_min_size_gives_more_proposals():
    from src.hog_svm.candidates import propose_candidates
    img = preprocess(cv2.imread(str(SAMPLE)))
    strict, _ = propose_candidates(img, hsv_min_area=300, mser_min_wh=15, edge_min_area=300)
    loose, _ = propose_candidates(img, hsv_min_area=60, mser_min_wh=8, edge_min_area=80)
    assert len(loose) >= len(strict)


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


def test_tune_svm_returns_grid_values():
    from src.hog_svm.classifier import tune_svm

    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (30, 4)), rng.normal(3, 1, (30, 4))])
    y = np.array([0] * 30 + [1] * 30)
    params, score = tune_svm(X, y, param_grid={"svc__C": [1.0, 5.0], "svc__gamma": ["scale"]}, n_jobs=1)
    assert params["C"] in (1.0, 5.0) and params["gamma"] == "scale" and 0.9 <= score <= 1.0
