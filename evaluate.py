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
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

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
    p.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/eval")
    return p.parse_args()


def hog_svm_detector(model_dir):
    model_bin, scaler_bin = load_model(model_dir / "svm_binary.joblib")
    model_multi, scaler_multi = load_model(model_dir / "svm_multiclass.joblib")

    def detect(image_path):
        _, _, dets = run_pipeline_on_image(
            image_path, project_root=PROJECT_ROOT,
            model_bin=model_bin, scaler_bin=scaler_bin,
            model_multi=model_multi, scaler_multi=scaler_multi,
        )
        return [(d["predicted_class"], d["confidence"],
                 (d["bounding_box"][0], d["bounding_box"][1],
                  d["bounding_box"][0] + d["bounding_box"][2], d["bounding_box"][1] + d["bounding_box"][3]))
                for d in dets]
    return detect


def yolo_detector(weights):
    from ultralytics import YOLO

    model = YOLO(str(weights))

    def detect(image_path):
        r = model.predict(str(image_path), conf=0.001, verbose=False, device="cpu")[0]
        boxes = r.boxes
        return [(int(c), float(s), tuple(float(v) for v in b))
                for b, c, s in zip(boxes.xyxy.numpy(), boxes.cls.numpy(), boxes.conf.numpy(), strict=True)]
    return detect


def run(name, detect, image_paths, ground_truths, iou, score_threshold):
    detect(image_paths[0])  # warm-up
    predictions, latencies = {}, []
    for i, path in enumerate(image_paths, 1):
        start = time.perf_counter()
        predictions[path.stem] = detect(path)
        latencies.append(time.perf_counter() - start)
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
    detectors = {"hog_svm": (hog_svm_detector(args.models), 0.0)}
    if args.yolo:
        detectors["yolov8n"] = (yolo_detector(args.yolo), 0.25)

    results = {}
    for name, (detect, score_thr) in detectors.items():
        results[name] = run(name, detect, images, ground_truths, args.iou, score_thr)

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
