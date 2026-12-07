"""Train the two-stage HOG + SVM classifier from raw images and YOLO-format labels.

Runs the same candidate-generation pipeline used at inference time (preprocessing,
HSV / MSER / Canny proposals, shape verification, NMS), labels each ROI against the
ground truth, extracts HOG features and trains:
  - stage 1: binary SVM (sign vs background)
  - stage 2: multi-class SVM (sign type), trained on sign ROIs only

Example:
    python train.py --images data/raw/images --labels data/raw/labels --workers 8
"""
import argparse
import json
import logging
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classifier import evaluate_svm, save_model, train_svm  # noqa: E402
from src.config import load_config, load_pipeline_config  # noqa: E402
from src.data import label_rois, list_images, load_ground_truth, read_split, split_images  # noqa: E402
from src.features import extract_hog_features  # noqa: E402
from src.pipeline import process_image_to_rois  # noqa: E402

log = logging.getLogger("train")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=Path, default=PROJECT_ROOT / "data/raw/images")
    p.add_argument("--labels", type=Path, default=PROJECT_ROOT / "data/raw/labels")
    p.add_argument("--val-split", type=Path, default=PROJECT_ROOT / "data/raw/split_dataset/test_files.txt",
                   help="Images listed here are held out for validation.")
    p.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/models")
    p.add_argument("--iou", type=float, default=0.5, help="IoU for a ROI to count as a sign.")
    p.add_argument("--neg-per-pos", type=int, default=3,
                   help="Background ROIs kept per sign ROI in each image.")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, default=None, help="Use only the first N images (quick test).")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def extract_image_samples(job):
    """Return (features, labels) for one image: all sign ROIs plus a capped number of background ROIs."""
    image_path, label_dir, params, iou, neg_per_pos, seed = job
    image = cv2.imread(str(image_path))
    if image is None:
        return np.empty((0,)), np.empty((0,), dtype=int)

    _, _, _, rois, _ = process_image_to_rois(image, params)
    ground_truth = load_ground_truth(Path(label_dir) / f"{image_path.stem}.txt", image.shape)
    labelled = label_rois(rois, ground_truth, iou_threshold=iou)

    positives = [(r, c) for r, c, _ in labelled if c != -1]
    negatives = [(r, c) for r, c, _ in labelled if c == -1]
    random.Random(f"{seed}-{image_path.stem}").shuffle(negatives)
    kept = positives + negatives[: max(len(positives) * neg_per_pos, 1)]

    resize_to = tuple(params["roi"]["resize"])
    hog_params = params["hog"]["hog_params"]
    feats, labels = [], []
    for roi, cls in kept:
        feat, _ = extract_hog_features(roi["crop"], resize_to=resize_to, **hog_params)
        feats.append(feat)
        labels.append(cls)
    return np.array(feats), np.array(labels, dtype=int)


def build_features(image_paths, args, params):
    jobs = [(p, args.labels, params, args.iou, args.neg_per_pos, args.seed) for p in image_paths]
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(extract_image_samples, jobs, chunksize=4))
    else:
        results = [extract_image_samples(j) for j in jobs]
    X = [x for x, _ in results if len(x)]
    y = [y for x, y in results if len(x)]
    return np.vstack(X), np.concatenate(y)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args()
    params, _, _ = load_pipeline_config(PROJECT_ROOT)
    svm_cfg = load_config(PROJECT_ROOT)[0]["classifier"]["svm_params"]

    images = list_images(args.images)[: args.limit]
    train_paths, val_paths = split_images(images, read_split(args.val_split))
    log.info("Images: %d train, %d validation", len(train_paths), len(val_paths))

    start = time.time()
    X_train, y_train = build_features(train_paths, args, params)
    X_val, y_val = build_features(val_paths, args, params) if val_paths else (None, None)
    log.info("ROIs: %d train (%d signs), %d validation [%.0fs]", len(y_train), (y_train != -1).sum(),
             0 if y_val is None else len(y_val), time.time() - start)

    common = dict(kernel=svm_cfg["kernel"], class_weight=svm_cfg["class_weight"], probability=True)
    clf_bin, scaler_bin = train_svm(X_train, (y_train != -1).astype(int),
                                    C=svm_cfg["C_bin"], gamma=svm_cfg["gamma_bin"], **common)
    sign = y_train != -1
    clf_multi, scaler_multi = train_svm(X_train[sign], y_train[sign],
                                        C=svm_cfg["C_multi"], gamma=svm_cfg["gamma_multi"], **common)

    args.output.mkdir(parents=True, exist_ok=True)
    save_model(clf_bin, scaler_bin, args.output / "svm_binary.joblib")
    save_model(clf_multi, scaler_multi, args.output / "svm_multiclass.joblib")
    log.info("Saved models to %s", args.output)

    if y_val is not None and len(y_val):
        bin_res = evaluate_svm(clf_bin, scaler_bin, X_val, (y_val != -1).astype(int))
        multi_res = evaluate_svm(clf_multi, scaler_multi, X_val[y_val != -1], y_val[y_val != -1])
        metrics = {
            "stage1_accuracy": bin_res["accuracy"], "stage1_f1_macro": bin_res["f1_macro"],
            "stage2_accuracy": multi_res["accuracy"], "stage2_f1_macro": multi_res["f1_macro"],
            "train_rois": int(len(y_train)), "val_rois": int(len(y_val)),
        }
        log.info("Validation metrics:\n%s", json.dumps(metrics, indent=2))
        with open(args.output / "train_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
