"""Gradio web demo: upload a street photo and compare HOG + SVM with YOLOv8."""
import logging
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import gradio as gr

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classifier import load_model  # noqa: E402
from src.pipeline import run_pipeline_on_image  # noqa: E402
from src.visualize import draw_detections  # noqa: E402

log = logging.getLogger("app")
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
RELEASE_URL = "https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/latest/download"
MODEL_FILES = {
    "svm_binary": "svm_binary.joblib",
    "svm_multiclass": "svm_multiclass.joblib",
    "yolo": "yolov8n_vnst.pt",
}
YOLO = "YOLOv8n (deep learning)"
HOG_SVM = "HOG + SVM (classical baseline)"


def ensure_model(filename):
    """Return the local model path, downloading it from GitHub Releases if needed."""
    path = MODEL_DIR / filename
    if not path.exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(f"{RELEASE_URL}/{filename}", path)
        except Exception as exc:  # noqa: BLE001
            path.unlink(missing_ok=True)
            log.warning("Could not download %s: %s", filename, exc)
            return None
    return path


def load_class_names(lang):
    filename = "classes_vie.txt" if lang == "Tiếng Việt" else "classes_en.txt"
    with open(PROJECT_ROOT / "data" / "raw" / filename, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


SVM_MODELS = None
bin_path, multi_path = ensure_model(MODEL_FILES["svm_binary"]), ensure_model(MODEL_FILES["svm_multiclass"])
if bin_path and multi_path:
    SVM_MODELS = (*load_model(bin_path), *load_model(multi_path))

YOLO_MODEL = None
yolo_path = ensure_model(MODEL_FILES["yolo"])
if yolo_path:
    import ultralytics

    YOLO_MODEL = ultralytics.YOLO(str(yolo_path))

AVAILABLE = [name for name, ok in [(YOLO, YOLO_MODEL), (HOG_SVM, SVM_MODELS)] if ok is not None]


def run_hog_svm(image_path):
    model_bin, scaler_bin, model_multi, scaler_multi = SVM_MODELS
    image_bgr, _, detections = run_pipeline_on_image(
        image_path, project_root=PROJECT_ROOT,
        model_bin=model_bin, scaler_bin=scaler_bin,
        model_multi=model_multi, scaler_multi=scaler_multi,
    )
    return image_bgr, detections


def run_yolo(image_path, conf=0.25):
    result = YOLO_MODEL.predict(str(image_path), conf=conf, verbose=False)[0]
    detections = []
    boxes = result.boxes
    for (x1, y1, x2, y2), cls, score in zip(
        boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy(), strict=True
    ):
        detections.append({
            "bounding_box": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
            "predicted_class": int(cls),
            "confidence": float(score),
        })
    return cv2.imread(str(image_path)), detections


def predict(image_path, method, lang):
    if image_path is None:
        raise gr.Error("Please upload an image.")
    if method not in AVAILABLE:
        raise gr.Error(f"{method} model is not available.")

    start = time.perf_counter()
    image_bgr, detections = run_hog_svm(image_path) if method == HOG_SVM else run_yolo(image_path)
    elapsed = time.perf_counter() - start

    class_names = load_class_names(lang)
    annotated = draw_detections(image_bgr, detections, class_names=class_names)
    rows = [
        [class_names[d["predicted_class"]], round(d["confidence"], 3), d["bounding_box"]]
        for d in sorted(detections, key=lambda d: -d["confidence"])
    ]
    summary = f"**{len(detections)}** sign(s) detected in **{elapsed:.2f} s** with {method}."
    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), rows, summary


examples = sorted(str(p) for p in (PROJECT_ROOT / "data" / "raw" / "images").glob("*.jpg"))

with gr.Blocks(title="Vietnam Traffic Sign Recognition", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 🚦 Vietnam Traffic Sign Recognition\n"
        "Detect and classify 52 Vietnamese traffic sign classes. "
        "Compare a **YOLOv8n** detector with a classical **HOG + SVM** baseline. "
        "[Source code](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition)"
    )
    with gr.Row():
        with gr.Column(scale=1):
            image_in = gr.Image(type="filepath", label="Street image")
            method_in = gr.Radio(AVAILABLE, value=AVAILABLE[0] if AVAILABLE else None, label="Model")
            lang_in = gr.Radio(["Tiếng Việt", "English"], value="Tiếng Việt", label="Sign names")
            run_btn = gr.Button("Detect", variant="primary")
            gr.Examples(examples, inputs=image_in)
        with gr.Column(scale=2):
            image_out = gr.Image(label="Result")
            summary_out = gr.Markdown()
            table_out = gr.Dataframe(headers=["Sign", "Confidence", "Box (x, y, w, h)"], label="Detections")

    run_btn.click(predict, inputs=[image_in, method_in, lang_in], outputs=[image_out, table_out, summary_out])

if __name__ == "__main__":
    demo.launch()
