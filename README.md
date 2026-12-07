<div align="center">

# Vietnam Traffic Sign Recognition

Detection and classification of 52 Vietnamese traffic sign classes with classical computer vision and a two-stage HOG + SVM classifier.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![tests](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml/badge.svg)](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml)

**English** · [Tiếng Việt](README.vi.md)

<img src="docs/images/demo_1.png" alt="Detected traffic signs" width="100%">

</div>

## Table of Contents

- [Highlights](#highlights)
- [Method](#method)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [References](#references)
- [License](#license)

## Highlights

- **No deep learning:** every stage is built from interpretable image processing and classical ML.
- **52 sign classes** with Vietnamese and English names.
- **95.2% end-to-end accuracy** on held-out images.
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

Evaluated on 517 validation images, split by source image to avoid data leakage.

| Stage | Accuracy | Macro F1 |
|---|:---:|:---:|
| Sign vs background | 0.968 | 0.955 |
| Sign classification (52 classes) | 0.891 | 0.802 |
| **End-to-end** | **0.952** | **0.753** |

<p align="center">
  <img src="docs/images/demo_2.png" alt="Example detection" width="100%">
  <img src="docs/images/demo_3.png" alt="Example detection" width="100%">
</p>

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

`app.py` downloads them automatically on first run.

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
python train.py --workers 8                                    # retrain both SVM stages
python evaluate.py                                             # mAP@0.5, precision, recall, latency
python evaluate.py --yolo outputs/models/yolov8n_vnst.pt       # compare with YOLOv8 on the same images
python app.py                                                  # local web demo (Gradio)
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

## References

- L. Vieira, *Comparing Performance of Preprocessing Techniques for Traffic Sign Recognition Using a HOG-SVM*, 2024.
- N. Dalal and B. Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR 2005.

## License

Distributed under the [MIT License](LICENSE). The dataset is subject to its own license.
