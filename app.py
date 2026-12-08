"""Gradio web app: upload a street photo and detect traffic signs with YOLOv8n or HOG + SVM.

Missing model files are downloaded from the latest GitHub Release on start-up.
"""
import logging
import time
from pathlib import Path

import cv2
import gradio as gr

from src.data import load_class_names
from src.hog_svm.pipeline import HogSvmDetector
from src.visualize import draw_detections
from src.weights import MODEL_DIR, SVM_BINARY, SVM_MULTICLASS, YOLO_WEIGHTS, get_weights
from src.yolo import YoloDetector

PROJECT_ROOT = Path(__file__).resolve().parent
YOLO = "YOLOv8n (deep learning)"
HOG_SVM = "HOG + SVM (classical baseline)"
LANGUAGES = {"Tiếng Việt": "vi", "English": "en"}
log = logging.getLogger("app")


def load_detectors() -> dict:
    """Load every detector whose model files are available."""
    detectors = {}
    try:
        detectors[YOLO] = YoloDetector(get_weights(YOLO_WEIGHTS))
    except FileNotFoundError as exc:
        log.warning("YOLOv8n disabled: %s", exc)
    try:
        get_weights(SVM_BINARY)
        get_weights(SVM_MULTICLASS)
        detectors[HOG_SVM] = HogSvmDetector(model_dir=MODEL_DIR, project_root=PROJECT_ROOT)
    except FileNotFoundError as exc:
        log.warning("HOG + SVM disabled: %s", exc)
    return detectors


DETECTORS = load_detectors()


def predict(image_path, method, lang):
    if image_path is None:
        raise gr.Error("Please upload an image.")
    if method not in DETECTORS:
        raise gr.Error(f"{method} model is not available.")

    start = time.perf_counter()
    detections = DETECTORS[method](image_path)
    elapsed = time.perf_counter() - start

    class_names = load_class_names(LANGUAGES[lang])
    annotated = draw_detections(cv2.imread(image_path), detections, class_names=class_names)
    rows = [[class_names[d["predicted_class"]], round(d["confidence"], 3), d["bounding_box"]]
            for d in sorted(detections, key=lambda d: -d["confidence"])]
    summary = f"**{len(detections)}** sign(s) detected in **{elapsed:.2f} s** with {method}."
    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), rows, summary


examples = sorted(str(p) for p in (PROJECT_ROOT / "data" / "raw" / "images").glob("*.jpg"))

with gr.Blocks(title="Vietnam Traffic Sign Recognition", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# Vietnam Traffic Sign Recognition\n"
        "Detect and classify 52 Vietnamese traffic sign classes with a **YOLOv8n** detector "
        "or a classical **HOG + SVM** baseline. "
        "[Source code](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition)"
    )
    with gr.Row():
        with gr.Column(scale=1):
            image_in = gr.Image(type="filepath", label="Street image")
            method_in = gr.Radio(list(DETECTORS), value=next(iter(DETECTORS), None), label="Model")
            lang_in = gr.Radio(list(LANGUAGES), value="Tiếng Việt", label="Sign names")
            run_btn = gr.Button("Detect", variant="primary")
            gr.Examples(examples, inputs=image_in)
        with gr.Column(scale=2):
            image_out = gr.Image(label="Result")
            summary_out = gr.Markdown()
            table_out = gr.Dataframe(headers=["Sign", "Confidence", "Box (x, y, w, h)"], label="Detections")

    run_btn.click(predict, inputs=[image_in, method_in, lang_in], outputs=[image_out, table_out, summary_out])

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    demo.launch()
