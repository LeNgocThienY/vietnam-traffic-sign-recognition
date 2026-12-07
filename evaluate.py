"""Evaluate detectors on full images with the same metric (VOC mAP@0.5) and timing.

Evaluates the HOG + SVM pipeline and, if weights are given, a YOLO model on the
same validation images, so both approaches are compared on equal terms.

Example:
    python evaluate.py --yolo outputs/models/yolov8n_vnst.pt --output outputs/eval
"""
import argparse
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.boxes import xywh_to_xyxy  # noqa: E402
from src.classifier import load_model  # noqa: E402
from src.data import list_images, load_ground_truth, read_split  # noqa: E402
from src.metrics import evaluate_detections  # noqa: E402
from src.pipeline import run_pipeline_on_image  # noqa: E402

log = logging.getLogger("evaluate")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=Path, default=PROJECT_ROOT / "data/raw/images")
    p.add_argument("--labels", type=Path, default=PROJECT_ROOT / "data/raw/labels")
    p.add_argument("--val-split", type=Path, default=PROJECT_ROOT / "data/raw/split_dataset/test_files.txt",
                   help="Evaluate only on images listed here (use --all to ignore).")
    p.add_argument("--all", action="store_true", help="Evaluate on every image in --images.")
    p.add_argument("--models", type=Path, default=PROJECT_ROOT / "outputs/models",
                   help="Folder with svm_binary.joblib and svm_multiclass.joblib.")
    p.add_argument("--yolo", type=Path, default=None, help="Optional YOLO weights to evaluate as well.")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=1,
                   help="Parallel processes for HOG + SVM. Latency is only comparable with --workers 1.")
    p.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/eval")
    return p.parse_args()


_HOG_SVM_MODELS = None


def _load_hog_svm(model_dir):
    global _HOG_SVM_MODELS
    model_bin, scaler_bin = load_model(Path(model_dir) / "svm_binary.joblib")
    model_multi, scaler_multi = load_model(Path(model_dir) / "svm_multiclass.joblib")
    _HOG_SVM_MODELS = dict(model_bin=model_bin, scaler_bin=scaler_bin,
                           model_multi=model_multi, scaler_multi=scaler_multi)


def _hog_svm_detect(image_path):
    _, _, dets = run_pipeline_on_image(image_path, project_root=PROJECT_ROOT, **_HOG_SVM_MODELS)
    return [(d["predicted_class"], d["confidence"], xywh_to_xyxy(d["bounding_box"])) for d in dets]


def _timed(detect, image_path):
    start = time.perf_counter()
    dets = detect(image_path)
    return image_path, dets, time.perf_counter() - start


def _hog_svm_timed(image_path):
    return _timed(_hog_svm_detect, image_path)


def hog_svm_runner(model_dir, workers=1):
    """Yield (image_path, detections, seconds) for each image, optionally in parallel."""
    def run_images(image_paths):
        if workers > 1:
            with ProcessPoolExecutor(workers, initializer=_load_hog_svm, initargs=(model_dir,)) as pool:
                yield from pool.map(_hog_svm_timed, image_paths, chunksize=2)
        else:
            _load_hog_svm(model_dir)
            _hog_svm_detect(image_paths[0])  # warm-up
            for path in image_paths:
                yield _hog_svm_timed(path)
    return run_images


def yolo_runner(weights):
    """Yield (image_path, detections, seconds) for each image, on CPU."""
    from ultralytics import YOLO

    model = YOLO(str(weights))

    def detect(image_path):
        r = model.predict(str(image_path), conf=0.001, verbose=False, device="cpu")[0]
        boxes = r.boxes
        return [(int(c), float(s), tuple(float(v) for v in b))
                for b, c, s in zip(boxes.xyxy.numpy(), boxes.cls.numpy(), boxes.conf.numpy(), strict=True)]

    def run_images(image_paths):
        detect(image_paths[0])  # warm-up
        for path in image_paths:
            yield _timed(detect, path)
    return run_images


def run(name, run_images, image_paths, ground_truths, iou, score_threshold):
    predictions, latencies = {}, []
    for i, (path, dets, seconds) in enumerate(run_images(image_paths), 1):
        predictions[path.stem] = dets
        latencies.append(seconds)
        if i % 50 == 0:
            log.info("  [%s] %d/%d", name, i, len(image_paths))
    metrics = evaluate_detections(predictions, ground_truths, iou_threshold=iou,
                                  score_threshold=score_threshold)
    metrics.update({
        "median_latency_cpu_s": float(np.median(latencies)),
        "mean_latency_cpu_s": float(np.mean(latencies)),
        "images": len(image_paths),
    })
    return metrics


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    images = list_images(args.images)
    if not args.all:
        val = read_split(args.val_split)
        images = [p for p in images if p.stem in val]
    images = images[: args.limit]
    if not images:
        sys.exit("No evaluation images found.")

    ground_truths = {}
    for p in images:
        img = cv2.imread(str(p))
        ground_truths[p.stem] = load_ground_truth(args.labels / f"{p.stem}.txt", img.shape)
    log.info("Evaluating on %d images, %d ground-truth signs",
             len(images), sum(len(g) for g in ground_truths.values()))

    # (detector, confidence threshold for precision / recall). HOG + SVM already applies
    # its own tuned thresholds; YOLO keeps all boxes for mAP and uses 0.25 for P / R.
    svm_files = [args.models / "svm_binary.joblib", args.models / "svm_multiclass.joblib"]
    detectors = {"hog_svm": (hog_svm_runner(args.models, args.workers), 0.0, svm_files)}
    if args.yolo:
        detectors["yolov8n"] = (yolo_runner(args.yolo), 0.25, [args.yolo])

    results = {}
    for name, (run_images, score_thr, files) in detectors.items():
        results[name] = run(name, run_images, images, ground_truths, args.iou, score_thr)
        results[name]["model_size_mb"] = round(sum(f.stat().st_size for f in files) / 1e6, 1)
        results[name]["workers"] = args.workers if name == "hog_svm" else 1

    rows = [f"{'Model':<10} {'mAP@0.5':>8} {'Precision':>10} {'Recall':>8} {'Latency (s)':>12}"]
    rows += [f"{name:<10} {m['mAP50']:>8.3f} {m['precision']:>10.3f} {m['recall']:>8.3f} "
             f"{m['median_latency_cpu_s']:>12.2f}" for name, m in results.items()]
    log.info("\n%s", "\n".join(rows))

    args.output.mkdir(parents=True, exist_ok=True)
    with open(args.output / "eval_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    log.info("Saved %s", args.output / "eval_results.json")


if __name__ == "__main__":
    main()
