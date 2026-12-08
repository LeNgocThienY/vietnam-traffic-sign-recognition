"""Train the two-stage HOG + SVM classifier from raw images and YOLO-format labels.

Runs the same candidate-generation pipeline used at inference time (preprocessing,
HSV / MSER / Canny proposals, shape verification, NMS), labels each ROI against the
ground truth, extracts HOG features and trains:
  - stage 1: binary SVM (sign vs background), linear by default so that scoring
    hundreds of regions per image stays fast
  - stage 2: multi-class RBF-SVM (sign type plus a background class learned from
    the regions stage 1 wrongly accepts)

Each sign ROI is also augmented with random rotation, perspective tilt, box
jitter and brightness changes, so the classifier sees signs at an angle.

Example:
    python train.py --images data/raw/images --labels data/raw/labels --workers 8
"""
import argparse
import json
import logging
import random
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classifier import evaluate_svm, save_model, train_linear_svm, train_svm  # noqa: E402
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
    p.add_argument("--neg-per-pos", type=int, default=8,
                   help="Background ROIs kept per sign ROI in each image.")
    p.add_argument("--augment", type=int, default=2, help="Augmented copies of each sign ROI.")
    p.add_argument("--hard-negatives", type=int, default=10000,
                   help="Background ROIs that stage 1 mistakes for signs, added to stage 2 as a "
                        "background class (0 disables).")
    p.add_argument("--cache", type=Path, default=None,
                   help="Save extracted features here and reuse them on the next run.")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, default=None, help="Use only the first N images (quick test).")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def augment_roi(image: np.ndarray, box, size: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Warp a jittered, rotated and tilted version of box onto a size patch.

    The four corners of the box are moved independently (up to 12% of its size)
    and rotated by up to 12 degrees, which mimics signs seen at an angle and
    proposals that are slightly off. Brightness and contrast are also varied.
    """
    x, y, w, h = box
    corners = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)
    corners += rng.uniform(-0.12, 0.12, size=(4, 2)).astype(np.float32) * [w, h]
    angle = np.deg2rad(rng.uniform(-12, 12))
    center = corners.mean(axis=0)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float32)
    corners = (corners - center) @ rot.T + center
    dst = np.array([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]], dtype=np.float32)
    patch = cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, dst), size,
                                flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    return cv2.convertScaleAbs(patch, alpha=rng.uniform(0.75, 1.25), beta=rng.uniform(-20, 20))


def extract_image_samples(job):
    """Return (features, labels, augmented) for one image.

    Keeps all sign ROIs, their augmented copies and a capped number of
    background ROIs. augmented is True for the synthetic copies.
    """
    image_path, label_dir, params, iou, neg_per_pos, augment, seed = job
    image = cv2.imread(str(image_path))
    if image is None:
        return np.empty((0,)), np.empty((0,), dtype=int), np.empty((0,), dtype=bool)

    enhanced, _, _, rois, _ = process_image_to_rois(image, params)
    ground_truth = load_ground_truth(Path(label_dir) / f"{image_path.stem}.txt", image.shape)
    labelled = label_rois(rois, ground_truth, iou_threshold=iou)

    positives = [(r, c) for r, c, _ in labelled if c != -1]
    negatives = [(r, c) for r, c, _ in labelled if c == -1]
    random.Random(f"{seed}-{image_path.stem}").shuffle(negatives)
    kept = positives + negatives[: max(len(positives) * neg_per_pos, 1)]

    resize_to = tuple(params["roi"]["resize"])
    hog_params = params["hog"]["hog_params"]
    rng = np.random.default_rng(zlib.crc32(f"{seed}-{image_path.stem}".encode()))
    feats, labels, synthetic = [], [], []
    for roi, cls in kept:
        patches = [roi["crop"]]
        if cls != -1:
            patches += [augment_roi(enhanced, roi["bounding_box"], resize_to, rng) for _ in range(augment)]
        for i, patch in enumerate(patches):
            feats.append(extract_hog_features(patch, resize_to=resize_to, visualize=False, **hog_params)[0])
            labels.append(cls)
            synthetic.append(i > 0)
    return np.array(feats, dtype=np.float32), np.array(labels, dtype=int), np.array(synthetic, dtype=bool)


def build_features(image_paths, args, params, augment):
    jobs = [(p, args.labels, params, args.iou, args.neg_per_pos, augment, args.seed) for p in image_paths]
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(extract_image_samples, jobs, chunksize=4))
    else:
        results = [extract_image_samples(j) for j in jobs]
    results = [r for r in results if len(r[0])]
    return tuple(np.concatenate([r[i] for r in results]) for i in range(3))


def cached_features(path, build):
    """Load features from path if it exists, otherwise build and save them."""
    if path is not None and path.exists():
        data = np.load(path)
        return data["X"], data["y"], data["synthetic"]
    X, y, synthetic = build()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, X=X, y=y, synthetic=synthetic)
    return X, y, synthetic


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args()
    params, _, _ = load_pipeline_config(PROJECT_ROOT)
    svm_cfg = load_config(PROJECT_ROOT)[0]["classifier"]["svm_params"]

    images = list_images(args.images)[: args.limit]
    train_paths, val_paths = split_images(images, read_split(args.val_split))
    log.info("Images: %d train, %d validation", len(train_paths), len(val_paths))

    start = time.time()
    cache = args.cache
    X_train, y_train, _ = cached_features(
        cache and cache.with_name(f"{cache.stem}_train.npz"),
        lambda: build_features(train_paths, args, params, args.augment))
    X_val, y_val = None, None
    if val_paths:
        X_val, y_val, _ = cached_features(
            cache and cache.with_name(f"{cache.stem}_val.npz"),
            lambda: build_features(val_paths, args, params, 0))
    log.info("ROIs: %d train (%d signs incl. augmented), %d validation [%.0fs]", len(y_train),
             (y_train != -1).sum(), 0 if y_val is None else len(y_val), time.time() - start)

    start = time.time()
    if svm_cfg.get("stage1", "linear") == "linear":
        clf_bin, scaler_bin = train_linear_svm(X_train, (y_train != -1).astype(int),
                                               C=svm_cfg.get("C_linear", 0.01),
                                               class_weight=svm_cfg["class_weight"])
    else:
        clf_bin, scaler_bin = train_svm(X_train, (y_train != -1).astype(int), kernel="rbf",
                                        C=svm_cfg["C_bin"], gamma=svm_cfg["gamma_bin"],
                                        class_weight=svm_cfg["class_weight"], probability=True)
    log.info("Stage 1 trained [%.0fs]", time.time() - start)
    start = time.time()
    # Stage 2 also learns a background class from the regions stage 1 lets through,
    # so it can reject them (a cascade: cheap linear filter, then RBF verification).
    sign = y_train != -1
    keep = sign.copy()
    if args.hard_negatives > 0:
        neg_idx = np.where(~sign)[0]
        p_sign = clf_bin.predict_proba(scaler_bin.transform(X_train[neg_idx]))[:, 1]
        hard = neg_idx[p_sign >= 0.5]
        hard = np.random.default_rng(args.seed).permutation(hard)[: args.hard_negatives]
        keep[hard] = True
        log.info("Stage 2: %d sign ROIs + %d hard negatives", sign.sum(), len(hard))
    clf_multi, scaler_multi = train_svm(X_train[keep], y_train[keep], kernel=svm_cfg["kernel"],
                                        C=svm_cfg["C_multi"], gamma=svm_cfg["gamma_multi"],
                                        class_weight=svm_cfg["class_weight"], probability=True)
    log.info("Stage 2 trained [%.0fs]", time.time() - start)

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
