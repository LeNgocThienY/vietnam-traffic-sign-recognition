"""Detect and classify Vietnamese traffic signs from the command line.

Missing model files are downloaded from the latest GitHub Release.

Examples:
    python -m scripts.predict --image path/to/street.jpg
    python -m scripts.predict --image path/to/folder --output results/ --lang en
    python -m scripts.predict --image path/to/street.jpg --model hog-svm
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2

from src.config import PROJECT_ROOT
from src.data import IMAGE_EXTENSIONS, load_class_names
from src.hog_svm.pipeline import HogSvmDetector
from src.visualize import draw_detections
from src.weights import MODEL_DIR, SVM_BINARY, SVM_MULTICLASS, YOLO_WEIGHTS, get_weights
from src.yolo import YoloDetector

log = logging.getLogger("predict")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True, type=Path, help="An image file or a folder of images.")
    parser.add_argument("--model", choices=["yolov8n", "hog-svm"], default="yolov8n",
                        help="Detector to use (default: yolov8n).")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLOv8n confidence threshold.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "predictions",
                        help="Folder for annotated images and detections.json.")
    parser.add_argument("--lang", choices=["vi", "en"], default="vi", help="Language of the sign names.")
    return parser.parse_args()


def collect_images(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if path.is_file():
        return [path]
    raise FileNotFoundError(f"Image or folder not found: {path}")


def build_detector(model: str, conf: float):
    """Return a function image_path -> detections for the chosen model."""
    if model == "yolov8n":
        yolo = YoloDetector(get_weights(YOLO_WEIGHTS))
        return lambda image_path: yolo(image_path, conf=conf)
    get_weights(SVM_BINARY)
    get_weights(SVM_MULTICLASS)
    return HogSvmDetector(model_dir=MODEL_DIR, project_root=PROJECT_ROOT)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    images = collect_images(args.image)
    if not images:
        sys.exit(f"No images found in {args.image}")

    try:
        detect = build_detector(args.model, args.conf)
    except FileNotFoundError as exc:
        sys.exit(str(exc))
    class_names = load_class_names(args.lang)
    args.output.mkdir(parents=True, exist_ok=True)

    report = {}
    for image_path in images:
        start = time.perf_counter()
        detections = detect(image_path)
        elapsed = time.perf_counter() - start

        annotated = draw_detections(cv2.imread(str(image_path)), detections, class_names=class_names)
        out_path = args.output / f"{image_path.stem}_pred.jpg"
        cv2.imwrite(str(out_path), annotated)

        report[image_path.name] = [
            {"class_id": d["predicted_class"], "class_name": class_names[d["predicted_class"]],
             "confidence": round(d["confidence"], 3), "bbox_xywh": [int(v) for v in d["bounding_box"]]}
            for d in detections
        ]
        log.info("%s: %d sign(s) in %.2fs -> %s", image_path.name, len(detections), elapsed, out_path)
        for d in report[image_path.name]:
            log.info("    %-45s conf=%.2f  bbox=%s", d["class_name"], d["confidence"], d["bbox_xywh"])

    with open(args.output / "detections.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    log.info("Saved detections to %s", args.output / "detections.json")


if __name__ == "__main__":
    main()
