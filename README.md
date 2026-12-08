<div align="center">

# Vietnam Traffic Sign Recognition

Detection and classification of 52 Vietnamese traffic sign classes. A fine-tuned YOLOv8n is the main detector; a classical HOG + SVM pipeline built from scratch is the baseline, improved through error analysis.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111F68)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![tests](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml/badge.svg)](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml)

**English** · [Tiếng Việt](README.vi.md)

<img src="docs/images/demo_main.jpg" alt="Traffic signs detected by YOLOv8n" width="100%">

</div>

## Table of Contents

- [Highlights](#highlights)
- [Results](#results)
- [Improving the classical baseline](#improving-the-classical-baseline)
- [Method](#method)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Project Structure](#project-structure)

## Highlights

- **Fast and light detector:** YOLOv8n reaches 0.958 mAP@0.5 on 639 held-out images, runs in about 0.03 s per image on a CPU and weighs 6.3 MB.
- **Classical baseline from scratch:** preprocessing, colour / MSER / edge proposals, shape checks, HOG features and an SVM cascade, all in `src/`.
- **Same yardstick for both:** one script (`evaluate.py`) scores both detectors with mAP@0.5 on the same images.
- **Error analysis that changed the model:** measuring where the baseline lost signs raised its mAP from 0.489 to 0.567 and made it 4.6× faster.
- **52 sign classes** with Vietnamese and English names, one-line inference and a Gradio web demo.

## Results

Validation set: 639 images with 1,645 signs, never used for training or for choosing thresholds. mAP@0.5 follows Pascal VOC and uses every detection; precision and recall are measured at each model's operating point (confidence 0.25 for YOLOv8n, thresholds in `config.yaml` for HOG + SVM). CPU time is a single process on a 4 vCPU machine.

| Model | mAP@0.5 | Precision | Recall | CPU time / image | Model size |
|---|:---:|:---:|:---:|:---:|:---:|
| **YOLOv8n, fine-tuned** | **0.958** | **0.930** | **0.942** | **0.03 s** | **6.3 MB** |
| HOG + SVM, improved | 0.567 | 0.704 | 0.500 | 2.2 s | 183 MB |
| HOG + SVM, initial | 0.489 | 0.558 | 0.581 | 10.0 s | 133 MB |

Per-class AP for every model is in [`outputs/eval_results.json`](outputs/eval_results.json).

<img src="docs/images/compare.jpg" alt="YOLOv8n and HOG + SVM on the same image" width="100%">

## Improving the classical baseline

The analysis below comes from the initial pipeline's validation results. The new parameter values and thresholds were then chosen on training images only.

| What the analysis showed | Change | Effect on validation |
|---|---|---|
| 31% of signs never got a candidate region. Almost half of the misses (234 of 505) were smaller than 20 px; tilted signs accounted for only 31. | Lower the minimum region size in every proposal method and suppress fewer overlapping proposals. | Candidate recall 69.3% → 80.4% |
| 86% of the time went to scoring about 360 regions per image with an RBF-SVM. | A linear SVM (82 KB) filters regions first; the RBF-SVM only sees the survivors. | 10.0 s → 2.2 s per image, even with about 750 regions |
| The linear filter lets more background through. | Stage 2 also learns a background class from the regions the filter wrongly accepts. | Precision 0.558 → 0.704 |
| Signs seen at an angle or inside an off-centre box are classified poorly. | Each training sign gets two augmented copies: rotation up to 12°, perspective tilt, box jitter, brightness. | Stage 2 macro F1 on cropped regions 0.80 → 0.86 |

The remaining gap to YOLOv8n is structural. Hand-designed HOG features still miss small and blue signs (AP 0.72 for prohibitory, 0.50 for warning and 0.33 for mandatory signs, against at least 0.93 for YOLOv8n), and the RBF-SVM grows with its support vectors (183 MB). A detector that learns its own features is both more accurate and far smaller.

## Method

**YOLOv8n.** Fine-tuned from COCO-pretrained weights for 50 epochs at 640 px in `notebooks/07_yolov8_baseline.ipynb` (Colab or Kaggle GPU).

**HOG + SVM pipeline.**

```mermaid
flowchart LR
    A[Image] --> B[Preprocessing]
    B --> C[Candidate detection]
    B --> D[Shape verification]
    C & D --> E[ROI extraction]
    E --> F[HOG features]
    F --> G[Linear SVM: sign / background]
    G --> H[RBF-SVM: 52 classes + background]
```

| Stage | Technique |
|---|---|
| Preprocessing | Median blur, contrast-adaptive CLAHE on the L channel |
| Candidate detection | HSV color thresholds, MSER, Canny + convex hull, merged by NMS |
| Shape verification | Hough circles, polygon approximation (triangles, rectangles) |
| ROI extraction | Size and aspect-ratio filtering, resize to 64×64 |
| Features | HOG: 9 orientations, 8×8 px cells, 2×2 blocks (1,764-dim) |
| Classification | Calibrated linear SVM filter → RBF-SVM over 52 classes and background |

## Installation

```bash
git clone https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition.git
cd vietnam-traffic-sign-recognition
pip install -r requirements.txt
```

Download the trained models from [Release v2.0](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/tag/v2.0) and place them in `outputs/models/`:

| File | Description | Size |
|---|---|---|
| [`yolov8n_vnst.pt`](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/download/v2.0/yolov8n_vnst.pt) | YOLOv8n detector (default) | 6.3 MB |
| [`svm_binary.joblib`](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/download/v2.0/svm_binary.joblib) | HOG + SVM stage 1: linear filter | 0.1 MB |
| [`svm_multiclass.joblib`](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/download/v2.0/svm_multiclass.joblib) | HOG + SVM stage 2: 52 classes + background | 182 MB |

`app.py` downloads these files automatically on first run.

## Usage

**Inference**

```bash
python predict.py --image path/to/image.jpg      # single image, YOLOv8n
python predict.py --image path/to/folder         # all images in a folder
python predict.py --image path/to/image.jpg --model hog-svm   # classical pipeline
python predict.py --image path/to/image.jpg --lang en         # English class names
```

Annotated images and `detections.json` (class, confidence, bounding box) are written to `outputs/predictions/`.

**Training and evaluation**

Place the dataset in `data/raw/images/` and `data/raw/labels/`, then:

```bash
# Retrain the HOG + SVM cascade (YOLOv8n: notebooks/07_yolov8_baseline.ipynb)
python train.py --workers 8

# mAP@0.5, precision, recall and latency of both detectors on the validation images
python evaluate.py --yolo outputs/models/yolov8n_vnst.pt

# Local web demo (Gradio)
python app.py
```

The notebooks document how each stage of the classical pipeline was designed:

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
├── config.yaml          # HOG + SVM pipeline parameters
├── predict.py           # command-line inference (YOLOv8n or HOG + SVM)
├── train.py             # train the HOG + SVM cascade
├── evaluate.py          # image-level mAP evaluation of both detectors
├── app.py               # Gradio web demo
├── requirements.txt
├── src/                 # one module per pipeline stage, plus config, data, metrics, visualize
├── tests/               # unit tests (run in GitHub Actions)
├── notebooks/           # experiments and parameter studies, one per stage
├── data/raw/            # sample images, labels, class names, split lists
└── docs/                # images and Vietnamese guide
```
