# Vietnam Traffic Sign Recognition

**Detect and classify 52 types of Vietnamese traffic signs in street photos**<br>
A fine-tuned YOLOv8n detector that runs in the browser, benchmarked against a classical HOG + SVM pipeline built from scratch.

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
    <td><h3>0.03 s</h3>per photo on a CPU</td>
    <td><h3>6.3 MB</h3>model size</td>
    <td><h3>52</h3>sign classes</td>
    <td><h3>23</h3>automated tests</td>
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

A driver-assistance or map-updating system has to find every traffic sign in a street photo and name it. The [VNST dataset](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs) has 3,216 photos from Vietnamese roads with 8,334 labelled signs in 52 classes. The goal is a detector that is accurate, light enough for a CPU or a phone browser, and measured fairly against a classical computer vision baseline.

| Challenge in the data | How the project handles it |
|---|---|
| Signs are small: half are narrower than 3% of the photo width | YOLOv8n is trained at 640 px; the classical pipeline proposes regions down to 8 px |
| 52 classes, some nearly identical (speed limits 40/50/60/80), some with only 3 examples | Average precision is reported for every class, not only overall |
| Signs are seen at an angle, in shade or against the sky | Contrast enhancement (CLAHE), and training regions randomly rotated, tilted and re-lit |
| The model has to run without a GPU | YOLOv8n (6.3 MB) exported to ONNX and run in the browser with ONNX Runtime Web |
| Two very different methods must be compared fairly | Same train / test split, same script (`scripts/evaluate.py`), Pascal VOC mAP@0.5 |

## Architecture

<img src=".github/assets/architecture.png" alt="YOLOv8n and HOG + SVM pipelines" width="100%">

| Tool | Why it is used |
|---|---|
| **Ultralytics YOLOv8n** | Smallest YOLOv8 model: one network finds and classifies signs, fine-tuned from COCO weights |
| **ONNX Runtime Web** | Runs the exported model in the browser, so the demo needs no server and photos stay on the device |
| **OpenCV + scikit-image** | Classical stages: CLAHE, colour masks, MSER, edges, Hough circles, HOG features |
| **scikit-learn** | Two-stage SVM: a linear filter for speed, then an RBF-SVM for the sign type |
| **Gradio** | Local web app to try either detector on your own photos |
| **pytest + GitHub Actions** | Tests and lint on every push |

## Results

Both detectors are scored by `scripts/evaluate.py` on the same 639 test photos (1,645 signs), which are held out from training.

| Model | mAP@0.5 | Precision | Recall | CPU time / photo | Size |
|---|---:|---:|---:|---:|---:|
| **YOLOv8n** | **0.958** | **0.930** | **0.942** | **0.03 s** | **6.3 MB** |
| HOG + SVM | 0.567 | 0.846 | 0.505 | 2.2 s | 183 MB |

<img src=".github/assets/ap_by_group.png" alt="Average precision by sign group" width="100%">

<img src=".github/assets/compare.jpg" alt="YOLOv8n and HOG + SVM on the same photo" width="100%">

**Why the classical pipeline falls behind**

- **The proposal stage caps recall.** Only 80.4% of the signs get a candidate region, so the classifier never sees the rest.
- **Hand-designed features miss blue and warning signs.** HOG + SVM reaches 0.72 AP on red prohibitory signs but 0.33 on blue mandatory signs; YOLOv8n stays above 0.92 for every group.
- **Size and speed.** The RBF-SVM keeps its support vectors (182 MB) and scores about 750 regions per photo.

<details>
<summary><b>How the numbers are measured</b></summary>

- mAP@0.5 follows Pascal VOC (all-point interpolation), averaged over the classes present in the test photos.
- Precision and recall are taken at each model's operating point: confidence 0.25 for YOLOv8n, the thresholds in `config.yaml` for HOG + SVM.
- The HOG + SVM thresholds are chosen on training photos. YOLOv8n uses the test photos as its validation set during training, which Ultralytics uses to keep the best epoch.
- Time is the median over test photos in a single CPU process on a 4-vCPU cloud machine.
- Per-class AP for both models is in [`outputs/eval_results.json`](outputs/eval_results.json).

</details>

## Quick start

```bash
git clone https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition.git
cd vietnam-traffic-sign-recognition
pip install -r requirements.txt
```

Run a detector. The model files (`yolov8n_vnst.pt`, `svm_binary.joblib`, `svm_multiclass.joblib`) are downloaded from [Release v2.0](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/tag/v2.0) into `outputs/models/` on the first run:

```bash
python -m scripts.predict --image data/raw/images/0589.jpg
```

The annotated photo and `detections.json` are written to `outputs/predictions/`.

## How to run each part

| Part | Command | Result |
|---|---|---|
| 1. Detect signs | `python -m scripts.predict --image <photo or folder>` | YOLOv8n boxes and sign names in `outputs/predictions/` |
| 2. Classical pipeline | `python -m scripts.predict --image <photo> --model hog-svm` | Same output from HOG + SVM |
| 3. Web app | `python -m scripts.app` | Gradio app on http://127.0.0.1:7860, choose either model |
| 4. Train YOLOv8n | [`notebooks/07_yolov8_training.ipynb`](notebooks/07_yolov8_training.ipynb) on a Kaggle GPU | `best.pt` and the ONNX export |
| 5. Train HOG + SVM | `python -m scripts.train --workers 8` | `outputs/models/svm_*.joblib` (about 45 minutes on 4 CPU cores) |
| 6. Evaluate both | `python -m scripts.evaluate --yolo outputs/models/yolov8n_vnst.pt --workers 4` | mAP, precision, recall and time in `outputs/eval/eval_results.json` |
| 7. Tests / lint | `pytest -q` · `ruff check .` | 26 tests · lint |

Training and evaluation need the full dataset: download [VNST](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs) and put it in `data/raw/images/` and `data/raw/labels/` (5 sample photos are included). Photos listed in `data/raw/split_dataset/test_files.txt` are the test set.

<details>
<summary><b>More options</b></summary>

- `python -m scripts.predict --lang en` prints English sign names; `--conf 0.4` raises the YOLOv8n confidence threshold.
- `python -m scripts.train --cache data/processed/roi_features.npz` saves the extracted features and reuses them on the next run.
- `python -m scripts.evaluate --limit 50` runs on the first 50 test photos for a quick check.
- Pipeline parameters (proposal sizes, HOG cells, SVM thresholds) are in `config.yaml`.

</details>

<details>
<summary><b>Notebooks</b></summary>

| Notebook | Content |
|---|---|
| `00_dataset_exploration` | Class balance, sign sizes, duplicate photos, train / test split |
| `01_preprocessing` | Median blur and CLAHE settings |
| `02_candidate_detection` | HSV, MSER and edge proposals, and how many signs they cover |
| `03_shape_verification` | Hough circles and polygon checks |
| `04_roi_extraction` | Merging proposals and cropping 64×64 regions |
| `05_hog_features` | HOG parameters and visualisation |
| `06_svm_classifier` | Two-stage SVM analysis and threshold selection |
| `07_yolov8_training` | YOLOv8n fine-tuning and ONNX export (Kaggle GPU) |
| `08_pipeline_demo` | Classical pipeline end to end on sample photos |

</details>

## Project structure

```text
vietnam-traffic-sign-recognition/
├── scripts/                   # command-line entry points
│   ├── predict.py             # detect signs in a photo or folder (YOLOv8n or HOG + SVM)
│   ├── train.py               # build training regions and train the two-stage SVM
│   ├── evaluate.py            # mAP, precision, recall and time for both detectors
│   └── app.py                 # Gradio web app
├── src/
│   ├── hog_svm/               # classical pipeline, one module per stage
│   │   ├── preprocessing.py   # median blur + CLAHE
│   │   ├── segmentation.py    # HSV masks for red, yellow and blue signs
│   │   ├── candidates.py      # HSV, MSER and edge proposals, merged by NMS
│   │   ├── shapes.py          # Hough circles, triangles and rectangles
│   │   ├── roi.py             # merge proposals, remove duplicates, crop and augment regions
│   │   ├── features.py        # HOG features
│   │   ├── classifier.py      # SVM training, evaluation, save / load
│   │   └── pipeline.py        # photo -> regions -> HOG -> SVM cascade -> boxes
│   ├── yolo.py                # YOLOv8n detector wrapper
│   ├── weights.py             # find model files, download them from Releases if missing
│   ├── metrics.py             # Pascal VOC AP and mAP
│   ├── boxes.py, data.py      # box geometry, labels, class names, train / test split
│   └── config.py, visualize.py  # settings, drawing
├── notebooks/                 # 00-08: data analysis, one notebook per stage, YOLOv8n training
├── tests/                     # 26 pytest tests
├── data/raw/                  # 5 sample photos, labels, class names, test split
├── outputs/
│   ├── eval_results.json      # results reported above, with per-class AP
│   └── models/                # model files (downloaded on first run)
├── config.yaml                # classical pipeline parameters
├── pyproject.toml             # pytest and ruff settings
└── .github/                   # CI workflow, README images
```

## Limitations

- Training and test photos come from the same dataset; accuracy on other cities, weather or night scenes is not measured.
- Classes with very few examples (3 to 20 signs) have unstable AP.
- The browser demo runs YOLOv8n only; the classical pipeline needs Python.

## License

Code: [MIT](LICENSE). Data: [VNST on Kaggle](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs), downloaded separately; 5 sample photos are included for the examples.
