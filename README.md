# Vietnam Traffic Sign Recognition

Detection and classification of 52 Vietnamese traffic sign classes: a fine-tuned YOLOv8n detector compared with a classical HOG + SVM pipeline built from scratch.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111F68)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![tests](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml/badge.svg)](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml)
[![Live demo](https://img.shields.io/badge/Live%20demo-Hugging%20Face-FFD21E)](https://huggingface.co/spaces/Lyntxxx/vietnam-traffic-sign-recognition)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**English** · [Tiếng Việt](README.vi.md)

**Live demo:** [huggingface.co/spaces/Lyntxxx/vietnam-traffic-sign-recognition](https://huggingface.co/spaces/Lyntxxx/vietnam-traffic-sign-recognition) (YOLOv8n running in the browser, no install needed)

![Traffic signs detected by YOLOv8n](docs/images/demo_main.jpg)

## Results

Both detectors are scored by the same script (`evaluate.py`) on 639 held-out validation images containing 1,645 signs.

| Model | mAP@0.5 | Precision | Recall | CPU time / image | Model size |
|---|:---:|:---:|:---:|:---:|:---:|
| **YOLOv8n** | **0.958** | **0.930** | **0.942** | **0.03 s** | **6.3 MB** |
| HOG + SVM | 0.567 | 0.704 | 0.500 | 2.2 s | 183 MB |

mAP@0.5 follows Pascal VOC. Precision and recall are taken at each model's operating point (confidence 0.25 for YOLOv8n, thresholds in `config.yaml` for HOG + SVM). Timing is a single CPU process. Per-class AP is in [`outputs/eval_results.json`](outputs/eval_results.json).

<img src="docs/images/compare.jpg" alt="YOLOv8n and HOG + SVM on the same image" width="100%">

### Why HOG + SVM falls behind

- **Candidate regions cap recall.** Only 80.4% of the signs get a candidate region (IoU ≥ 0.5), so the classifier never sees the rest.
- **Blue and warning signs are hard.** Mean AP is 0.72 for prohibitory, 0.50 for warning and 0.33 for mandatory signs, against at least 0.93 for YOLOv8n.
- **Size and speed.** The RBF-SVM stores its support vectors (182 MB), and scoring about 750 regions per image takes seconds on a CPU.

Hand-designed features and a fixed proposal stage limit the classical approach; a detector that learns its own features is more accurate and far smaller.

## How it works

**YOLOv8n** is fine-tuned from COCO weights for 50 epochs at 640 px ([`notebooks/07_yolov8_training.ipynb`](notebooks/07_yolov8_training.ipynb)).

**HOG + SVM** is a cascade of classical stages, one module each in [`src/`](src):

```mermaid
flowchart LR
    A[Image] --> B[Median blur + CLAHE]
    B --> C[HSV / MSER / edge proposals]
    B --> D[Hough circles, polygons]
    C & D --> E[ROI filter, 64×64]
    E --> F[HOG]
    F --> G[Linear SVM: sign / background]
    G --> H[RBF-SVM: 52 classes + background]
```

Training augments every sign region with rotation, perspective tilt, box jitter and brightness changes. The second stage also learns a background class from the regions the linear filter wrongly accepts.

## Quick start

```bash
git clone https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition.git
cd vietnam-traffic-sign-recognition
pip install -r requirements.txt
```

Download `yolov8n_vnst.pt`, `svm_binary.joblib` and `svm_multiclass.joblib` from [Release v2.0](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/tag/v2.0) into `outputs/models/`, then:

```bash
python predict.py --image path/to/image.jpg                  # YOLOv8n
python predict.py --image path/to/folder --model hog-svm     # classical pipeline
python app.py                                                # Gradio web demo
```

Annotated images and `detections.json` are written to `outputs/predictions/`. Add `--lang en` for English sign names.

## Training and evaluation

The dataset is [VNST](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs) (3,216 street images, YOLO labels); only 5 sample images are included here. Place the full set in `data/raw/images/` and `data/raw/labels/`. Images listed in `data/raw/split_dataset/test_files.txt` are held out for validation.

```bash
python train.py --workers 8                                  # HOG + SVM cascade
python evaluate.py --yolo outputs/models/yolov8n_vnst.pt     # both detectors
```

The notebooks in `notebooks/` cover the dataset analysis (`00`), the design of each pipeline stage (`01`–`06`), YOLOv8n training (`07`) and an end-to-end walkthrough (`08`).

## Project structure

```
├── predict.py          # command-line inference
├── train.py            # train the HOG + SVM cascade
├── evaluate.py         # mAP, precision, recall and latency for both detectors
├── app.py              # Gradio web demo
├── config.yaml         # HOG + SVM pipeline parameters
├── src/                # pipeline stages, metrics and drawing helpers
├── notebooks/          # data analysis, stage-by-stage experiments, YOLOv8n training
├── tests/              # unit tests (GitHub Actions)
├── data/raw/           # sample images, labels, class names, train / validation split
├── docs/images/        # README figures
└── outputs/            # evaluation results; models go in outputs/models/
```
