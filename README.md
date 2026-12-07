<div align="center">

# Vietnam Traffic Sign Recognition

Detection and classification of 52 Vietnamese traffic sign classes with classical computer vision and a two-stage HOG + SVM classifier, benchmarked against a fine-tuned YOLOv8n.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![tests](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml/badge.svg)](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml)

**English** · [Tiếng Việt](README.vi.md)

<img src="docs/images/demo_main.jpg" alt="Detected traffic signs" width="100%">

</div>

## Table of Contents

- [Highlights](#highlights)
- [Method](#method)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Project Structure](#project-structure)

## Highlights

- **No deep learning:** every stage is built from interpretable image processing and classical ML.
- **52 sign classes** with Vietnamese and English names.
- **Benchmarked against YOLOv8n** on the same images and metric, with an error analysis of where the classical pipeline loses accuracy.
- **One-line inference** on a single image or a whole folder via `predict.py`.
- **Config-driven:** all tuned parameters live in a single `config.yaml`.

## Method

```mermaid
flowchart LR
    A[Image] --> B[Preprocessing]
    B --> C[Candidate detection]
    B --> D[Shape verification]
    C & D --> E[ROI extraction]
    E --> F[HOG features]
    F --> G[SVM 1: sign / background]
    G --> H[SVM 2: 52 classes]
```

| Stage | Technique |
|---|---|
| Preprocessing | Median blur, contrast-adaptive CLAHE on the L channel |
| Candidate detection | HSV color thresholds, MSER, Canny + convex hull, merged by NMS |
| Shape verification | Hough circles, polygon approximation (triangles, rectangles) |
| ROI extraction | Size and aspect-ratio filtering, resize to 64×64 |
| Features | HOG: 9 orientations, 8×8 px cells, 2×2 blocks (1,764-dim) |
| Classification | Binary RBF-SVM (sign vs background) → multi-class RBF-SVM (52 classes) |

## Results

### Detection benchmark

The pipeline and a fine-tuned YOLOv8n are scored by the same script (`evaluate.py`) on the same 639 validation images containing 1,645 signs. The metric is Pascal VOC mAP@0.5 on whole images. Timing is CPU only on a 4 vCPU machine.

| Model | mAP@0.5 | Precision | Recall | CPU time / image | Model size |
|---|:---:|:---:|:---:|:---:|:---:|
| HOG + SVM (this pipeline) | 0.489 | 0.558 | 0.581 | ~10 s | 133 MB |
| YOLOv8n, fine-tuned | **0.958** | **0.930** | **0.942** | **0.05 s** | **6.3 MB** |

Precision and recall use each model's default thresholds (confidence 0.25 for YOLOv8n). Per-class AP for both models is in [`outputs/eval_results.json`](outputs/eval_results.json).

### Error analysis

- **Candidate proposals cap recall.** Only 69.3% of the signs are covered by a candidate region (IoU ≥ 0.5), so the classifier never sees the rest. That bound is reached even though the proposal stage already returns about 360 regions per image. Of the signs that are proposed, 84% end up correctly detected.
- **Accuracy depends on the sign family.** Mean AP is 0.61 for prohibitory signs (P.\*, 22 classes), 0.40 for warning signs (W.\*, 18 classes) and 0.29 for mandatory signs (R.\*, 4 classes).
- **Rare classes fail.** The 5 classes with AP 0 have only 1 to 5 validation instances each. On the 23 classes with at least 20 instances, mean AP is 0.57 (YOLOv8n: 0.96).
- **Speed.** About 86% of the run time (~9 s per image) goes to scoring around 360 regions with two RBF-SVMs; preprocessing and proposals take ~1.5 s.

### Classifier on candidate regions

Measured in `06_svm_classifier` on cropped candidate regions rather than whole images. Most regions are background, so these figures are higher than the detection metrics above.

| Stage | Accuracy | Macro F1 |
|---|:---:|:---:|
| Sign vs background | 0.968 | 0.955 |
| Sign classification (52 classes) | 0.891 | 0.802 |
| Both stages | 0.952 | 0.753 |

<img src="docs/images/demo_crossing.jpg" alt="Detection example" width="100%">

## Installation

```bash
git clone https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition.git
cd vietnam-traffic-sign-recognition
pip install -r requirements.txt
```

Download the pre-trained models from [Release v1.0](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/tag/v1.0) and place them in `outputs/models/`:

| File | Description | Size |
|---|---|---|
| [`svm_binary.joblib`](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/download/v1.0/svm_binary.joblib) | Stage 1: sign vs background | 81 MB |
| [`svm_multiclass.joblib`](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/download/v1.0/svm_multiclass.joblib) | Stage 2: 52-class classifier | 52 MB |
| [`yolov8n_vnst.pt`](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/download/v1.0/yolov8n_vnst.pt) | YOLOv8n baseline (optional, for comparison) | 6.3 MB |

`app.py` downloads these files automatically on first run.

## Usage

**Inference**

```bash
python predict.py --image path/to/image.jpg      # single image
python predict.py --image path/to/folder         # all images in a folder
python predict.py --image path/to/image.jpg --lang en   # English class names
```

Annotated images and `detections.json` (class, confidence, bounding box) are written to `outputs/predictions/`.

**Training and evaluation**

Place the dataset in `data/raw/images/` and `data/raw/labels/`, then:

```bash
# Retrain both SVM stages
python train.py --workers 8

# mAP@0.5, precision, recall and latency on the validation images
python evaluate.py

# Same metrics for a YOLOv8 model, for comparison
python evaluate.py --yolo outputs/models/yolov8n_vnst.pt

# Local web demo (Gradio)
python app.py
```

The notebooks document how each parameter was chosen:

| Notebook | Stage |
|---|---|
| `00_dataset_exploration` | Data analysis, near-duplicate removal |
| `01_preprocessing` | Preprocessing |
| `02_candidate_detection` | Candidate detection |
| `03_shape_verification` | Shape verification |
| `04_roi_extraction` | ROI extraction and labelling |
| `05_hog_features` | HOG feature extraction |
| `06_svm_classifier` | SVM training and threshold tuning |
| `07_yolov8_baseline` | YOLOv8n fine-tuning (Colab / Kaggle) |
| `08_pipeline_demo` | End-to-end demo and timing |

## Dataset

VNST Vietnamese traffic sign dataset (Kaggle): 3,216 street images with YOLO-format labels, reduced to 2,532 after near-duplicate removal. Only 5 sample images are included in this repository.

## Project Structure

```
├── config.yaml          # pipeline parameters
├── predict.py           # command-line inference
├── train.py             # train the two-stage SVM
├── evaluate.py          # image-level mAP evaluation (HOG + SVM and YOLO)
├── app.py               # Gradio web demo
├── requirements.txt
├── src/                 # one module per pipeline stage, plus config, data, metrics, visualize
├── tests/               # unit tests (run in GitHub Actions)
├── notebooks/           # experiments and parameter studies, one per stage
├── data/raw/            # sample images, labels, class names, split lists
└── docs/                # images and Vietnamese guide
```
