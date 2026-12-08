# Vietnam Traffic Sign Recognition

**Detects and names 52 types of Vietnamese traffic signs in street photos.**

[![tests](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml/badge.svg)](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-Web-005CED?logo=onnx&logoColor=white)
[![Hugging Face](https://img.shields.io/badge/Demo-Hugging_Face_Space-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/Lyntxxx/vietnam-traffic-sign-recognition)

[**Live demo**](https://huggingface.co/spaces/Lyntxxx/vietnam-traffic-sign-recognition) · [Quick start](#quick-start) · [Tiếng Việt](README.vi.md)

<img src=".github/assets/demo.gif" alt="YOLOv8n detecting traffic signs in the browser demo" width="100%">

<table>
  <tr>
    <td><h3>0.958</h3>mAP@0.5 on 639 test photos</td>
    <td><h3>0.03 s</h3>per photo on CPU</td>
    <td><h3>6.3 MB</h3>model size</td>
    <td><h3>52</h3>sign classes</td>
    <td><h3>26</h3>automated tests</td>
  </tr>
</table>

## Contents

- [Problem](#problem)
- [Architecture](#architecture)
- [Results](#results)
- [Quick start](#quick-start)
- [How to run each part](#how-to-run-each-part)
- [Project structure](#project-structure)
- [Limitations](#limitations)

## Problem

Driver-assistance and map systems need to find every traffic sign in a photo and name it. This project trains a small YOLOv8n detector on the [VNST dataset](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs) (3,216 photos, 8,334 signs, 52 classes) and compares it with a classical HOG + SVM pipeline.

| Challenge | Solution |
|---|---|
| Half of the signs are narrower than 3% of the photo. | Train YOLOv8n at 640 px, and let the classical pipeline propose regions down to 8 px. |
| Some classes look almost the same, such as speed limits 40, 50, 60 and 80. | Report average precision for every class, not only the overall score. |
| Signs appear at an angle, in shade or against the sky. | Enhance contrast with CLAHE, and rotate, tilt and re-light training regions. |
| The model must run without a GPU. | Export YOLOv8n to ONNX and run it in the browser. |
| The two methods must be compared fairly. | Score both with the same test split, script and metric. |

## Architecture

<img src=".github/assets/architecture.png" alt="YOLOv8n and HOG + SVM pipelines" width="100%">

| Tool | Role |
|---|---|
| **Ultralytics YOLOv8n** | One network finds and classifies signs; fine-tuned from COCO weights |
| **ONNX Runtime Web** | Runs the model in the browser, so photos stay on the device |
| **OpenCV, scikit-image** | Classical stages: CLAHE, color masks, MSER, edges, Hough circles, HOG |
| **scikit-learn** | Two-stage SVM: a linear filter, then an RBF-SVM for the sign type |
| **Gradio** | Local web app for both detectors |
| **pytest, ruff, GitHub Actions** | Tests and lint on every push |

## Results

Both detectors are scored by `scripts/evaluate.py` on 639 test photos (1,645 signs) that are not used for training.

| Model | mAP@0.5 | Precision | Recall | CPU time per photo | Size |
|---|---:|---:|---:|---:|---:|
| **YOLOv8n** | **0.958** | **0.930** | **0.942** | **0.03 s** | **6.3 MB** |
| HOG + SVM | 0.567 | 0.846 | 0.505 | 2.2 s | 183 MB |

<img src=".github/assets/ap_by_group.png" alt="Average precision by sign group" width="100%">

<img src=".github/assets/compare.jpg" alt="YOLOv8n and HOG + SVM on the same photo" width="100%">

**Key findings**

- **Region proposals limit recall:** only 80.4% of signs get a candidate region, so the SVM never sees the rest.
- **HOG misses blue signs:** HOG + SVM reaches 0.72 AP on red prohibitory signs but 0.33 on blue mandatory signs. YOLOv8n stays above 0.92 for every group.
- **YOLOv8n is smaller and faster:** the RBF-SVM stores 182 MB of support vectors and scores about 750 regions per photo.

<details>
<summary><b>Evaluation setup</b></summary>

- **Metric:** Pascal VOC mAP@0.5, averaged over the classes in the test photos.
- **Operating point:** confidence 0.25 for YOLOv8n; thresholds in `config.yaml` for HOG + SVM, chosen on training photos.
- **Validation:** YOLOv8n uses the test photos to pick its best epoch during training.
- **Timing:** median per photo, one CPU process, 4-vCPU cloud machine.
- **Per-class AP:** [`outputs/eval_results.json`](outputs/eval_results.json).

</details>

## Quick start

```bash
git clone https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition.git
cd vietnam-traffic-sign-recognition
pip install -r requirements.txt
python -m scripts.predict --image data/raw/images/0589.jpg
```

The first run downloads the models from [Release v2.0](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/tag/v2.0) into `outputs/models/`. The annotated photo and `detections.json` are saved in `outputs/predictions/`.

## How to run each part

Run every command from the repository root.

| Part | Command | Output |
|---|---|---|
| 1. Detect signs | `python -m scripts.predict --image <photo or folder>` | YOLOv8n boxes and sign names in `outputs/predictions/` |
| 2. Classical pipeline | `python -m scripts.predict --image <photo> --model hog-svm` | Same output from HOG + SVM |
| 3. Web app | `python -m scripts.app` | Gradio app on http://127.0.0.1:7860 |
| 4. Train YOLOv8n | [`notebooks/07_yolov8_training.ipynb`](notebooks/07_yolov8_training.ipynb) on a Kaggle GPU | `best.pt` and ONNX export |
| 5. Train HOG + SVM | `python -m scripts.train --workers 8` | `outputs/models/svm_*.joblib`, about 45 minutes on 4 CPU cores |
| 6. Evaluate both | `python -m scripts.evaluate --yolo outputs/models/yolov8n_vnst.pt --workers 4` | `outputs/eval/eval_results.json` |
| 7. Tests and lint | `pytest -q` · `ruff check .` | 26 tests, ruff |

Steps 5 and 6 need the full [VNST dataset](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs) in `data/raw/images/` and `data/raw/labels/`. The test photos are listed in `data/raw/split_dataset/test_files.txt`.

<details>
<summary><b>More options</b></summary>

- **`--lang en`:** prints English sign names in `predict`.
- **`--conf 0.4`:** raises the YOLOv8n confidence threshold in `predict`.
- **`--cache <file>.npz`:** saves HOG features in `train` and reuses them on the next run.
- **`--limit 50`:** evaluates only the first 50 test photos.
- **`config.yaml`:** proposal sizes, HOG cells and SVM thresholds.

</details>

<details>
<summary><b>Notebooks</b></summary>

| Notebook | Content |
|---|---|
| `00_dataset_exploration` | Class balance, sign sizes, duplicate photos, train / test split |
| `01_preprocessing` | Median blur and CLAHE settings |
| `02_candidate_detection` | HSV, MSER and edge proposals and their coverage |
| `03_shape_verification` | Hough circles and polygon checks |
| `04_roi_extraction` | Merging proposals and cropping 64×64 regions |
| `05_hog_features` | HOG parameters and visualization |
| `06_svm_classifier` | Two-stage SVM analysis and threshold selection |
| `07_yolov8_training` | YOLOv8n fine-tuning and ONNX export |
| `08_pipeline_demo` | Classical pipeline end to end on sample photos |

</details>

## Project structure

```text
vietnam-traffic-sign-recognition/
├── scripts/
│   ├── predict.py             # detects signs in a photo or folder
│   ├── train.py               # trains the two-stage SVM
│   ├── evaluate.py            # mAP, precision, recall and time for both models
│   └── app.py                 # Gradio web app
├── src/
│   ├── hog_svm/               # classical pipeline, one module per stage
│   │   ├── preprocessing.py   # median blur and CLAHE
│   │   ├── segmentation.py    # HSV masks for red, yellow and blue signs
│   │   ├── candidates.py      # HSV, MSER and edge proposals
│   │   ├── shapes.py          # Hough circles, triangles and rectangles
│   │   ├── roi.py             # merges, crops and augments regions
│   │   ├── features.py        # HOG features
│   │   ├── classifier.py      # SVM training and loading
│   │   └── pipeline.py        # photo to boxes
│   ├── yolo.py                # YOLOv8n detector
│   ├── weights.py             # finds or downloads model files
│   ├── metrics.py             # Pascal VOC AP and mAP
│   └── boxes.py, data.py, config.py, visualize.py
├── notebooks/                 # 00-08, one notebook per stage
├── tests/                     # pytest tests
├── data/raw/                  # 5 sample photos, labels, class names, test split
├── outputs/                   # results and model files
├── config.yaml                # classical pipeline parameters
└── pyproject.toml             # pytest and ruff settings
```

## Limitations

**Intended use:** a study of sign detection on Vietnamese roads, not a safety system.

- **One dataset:** accuracy on other cities, bad weather or night scenes is not measured.
- **Rare classes:** classes with 3 to 20 examples have unstable AP.
- **Demo scope:** the browser demo runs YOLOv8n only; HOG + SVM needs Python.

## License

Code: [MIT](LICENSE). Data: [VNST on Kaggle](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs), downloaded separately; 5 sample photos are included.
