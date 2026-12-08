"""Detect and classify Vietnamese traffic signs from the command line.

Examples:
    python predict.py --image path/to/street.jpg
    python predict.py --image path/to/folder --output results/ --lang en
    python predict.py --image path/to/street.jpg --model hog-svm
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classifier import load_model  # noqa: E402
from src.config import load_pipeline_config  # noqa: E402
from src.data import IMAGE_EXTENSIONS  # noqa: E402
from src.pipeline import run_pipeline_on_image  # noqa: E402
from src.visualize import draw_detections  # noqa: E402

log = logging.getLogger("predict")
MODEL_URL = "https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Vietnamese traffic sign detection and recognition (YOLOv8n or HOG + SVM)."
    )
    parser.add_argument("--model", choices=["yolov8n", "hog-svm"], default="yolov8n",
                        help="Detector to use (default: yolov8n).")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLOv8n confidence threshold.")
    parser.add_argument("--image", required=True, type=Path,
                        help="An image file or a folder of images.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "predictions",
                        help="Folder for annotated images and detections.json.")
    parser.add_argument("--lang", choices=["vi", "en"], default="vi",
                        help="Language of the sign names drawn on the image.")
    return parser.parse_args()


def collect_images(path):
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if path.is_file():
        return [path]
    raise FileNotFoundError(f"Image or folder not found: {path}")


def load_class_names(lang):
    filename = "classes_vie.txt" if lang == "vi" else "classes_en.txt"
    with open(PROJECT_ROOT / "data" / "raw" / filename, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_models(params):
    paths = [Path(params["classifier"]["model_bin_path"]), Path(params["classifier"]["model_multi_path"])]
    missing = [p for p in paths if not p.exists()]
    if missing:
        names = ", ".join(p.name for p in missing)
        sys.exit(f"Missing model file(s): {names}\n"
                 f"Download them from {MODEL_URL} and place them in outputs/models/.")
    model_bin, scaler_bin = load_model(paths[0])
    model_multi, scaler_multi = load_model(paths[1])
    return model_bin, scaler_bin, model_multi, scaler_multi


def yolo_detector(conf):
    """Return a function image_path -> (image_bgr, detections) backed by YOLOv8n."""
    weights = PROJECT_ROOT / "outputs" / "models" / "yolov8n_vnst.pt"
    if not weights.exists():
        sys.exit(f"Missing model file: {weights.name}\n"
                 f"Download it from {MODEL_URL} and place it in outputs/models/.")
    from ultralytics import YOLO

    model = YOLO(str(weights))

    def detect(image_path):
        boxes = model.predict(str(image_path), conf=conf, verbose=False)[0].boxes
        detections = [
            {"bounding_box": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
             "predicted_class": int(c), "confidence": float(s)}
            for (x1, y1, x2, y2), c, s in zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(),
                                              boxes.conf.cpu().numpy(), strict=True)
        ]
        return cv2.imread(str(image_path)), detections
    return detect


def hog_svm_detector():
    """Return a function image_path -> (image_bgr, detections) backed by the HOG + SVM pipeline."""
    params, _, _ = load_pipeline_config(PROJECT_ROOT)
    model_bin, scaler_bin, model_multi, scaler_multi = load_models(params)

    def detect(image_path):
        enhanced, _, detections = run_pipeline_on_image(
            image_path, project_root=PROJECT_ROOT, params=params,
            model_bin=model_bin, scaler_bin=scaler_bin,
            model_multi=model_multi, scaler_multi=scaler_multi,
        )
        return enhanced, detections
    return detect


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    images = collect_images(args.image)
    if not images:
        sys.exit(f"No images found in {args.image}")

    detect = yolo_detector(args.conf) if args.model == "yolov8n" else hog_svm_detector()
    class_names = load_class_names(args.lang)
    args.output.mkdir(parents=True, exist_ok=True)

    report = {}
    for image_path in images:
        start = time.perf_counter()
        image_bgr, detections = detect(image_path)
        elapsed = time.perf_counter() - start

        annotated = draw_detections(image_bgr, detections, class_names=class_names)
        out_path = args.output / f"{image_path.stem}_pred.jpg"
        cv2.imwrite(str(out_path), annotated)

        report[image_path.name] = [
            {
                "class_id": d["predicted_class"],
                "class_name": class_names[d["predicted_class"]],
                "confidence": round(d["confidence"], 3),
                "bbox_xywh": [int(v) for v in d["bounding_box"]],
            }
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
