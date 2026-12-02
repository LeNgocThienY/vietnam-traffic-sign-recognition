<div align="center">

# 🚦 Vietnam Traffic Sign Recognition

### Detecting and classifying 52 Vietnamese traffic signs with classical computer vision, no deep learning

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM-F7931E?logo=scikitlearn&logoColor=white)
![scikit-image](https://img.shields.io/badge/scikit--image-HOG-3E7BB6)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)
![No Deep Learning](https://img.shields.io/badge/Deep%20Learning-none-lightgrey)
![License: MIT](https://img.shields.io/badge/License-MIT-green)
![Personal project](https://img.shields.io/badge/Personal%20project-solo-blueviolet)

<img src="docs/images/demo_1.png" alt="Two prohibition signs detected and named" width="100%">

<sub>Preprocessed image · HSV color mask · final detections with Vietnamese sign name and confidence</sub>

**[Overview](#-overview) · [What I built](#-what-i-built) · [Pipeline](#-pipeline) · [Results](#-results) · [Stage by stage](#-stage-by-stage) · [Design decisions](#-design-decisions) · [Quick start](#-quick-start) · [Structure](#-project-structure) · [References](#-references)**

</div>

---

## 📌 Overview

A personal project in which I designed and built, on my own, a complete **traffic sign detection and recognition system** for Vietnamese roads, using only classical image processing and machine learning.

Vietnamese street scenes are hard: signs are small, faded, partly hidden by trees, or stacked several to a pole. I deliberately chose not to use deep learning, to understand every step of a vision pipeline from the pixels up and to keep each decision explainable and backed by measurements.

Given a street photo, the system finds every traffic sign, draws its bounding box and names it in Vietnamese (for example *"Cấm xe tải"*, *"Đường người đi bộ cắt ngang"*).

| | |
|---|---|
| **Task** | Object detection + 52-class classification |
| **Data** | VNST dataset (Kaggle): 3,216 street images → 2,532 after near-duplicate removal; 19,359 extracted ROIs |
| **Approach** | Color / region / edge detectors → shape verification → HOG → two-stage SVM |
| **Best numbers** | Sign vs background **96.8%** accuracy · sign type **89.1%** accuracy · end-to-end **95.2%** accuracy |
| **Stack** | Python, OpenCV, scikit-image, scikit-learn, NumPy, pandas, Matplotlib, ImageHash |

## 🛠 What I built

I owned the project end to end, from raw data to a runnable tool:

- **Data analysis and cleaning:** explored 3,216 images (resolution clusters, orientation, brightness) and removed 684 near-duplicates with perceptual hashing.
- **Detection pipeline:** implemented and tuned 5 detectors (HSV, MSER, Canny + convex hull, Hough circles, polygon approximation) and the NMS logic that fuses them.
- **Evaluation framework:** wrote IoU-based recall/precision matching and used it to justify every parameter with a sweep instead of guesswork.
- **Dataset construction:** extracted and auto-labelled 19,359 ROIs against ground truth, balanced background samples and split by source image to prevent leakage.
- **Classifier:** HOG feature study, cross-validated two-stage SVM, and a joint sweep of both confidence thresholds for the best end-to-end result.
- **Engineering:** a reusable `src/` package, a single `config.yaml` as the source of truth, and a command-line tool (`predict.py`) for inference.

## 🧭 Pipeline

```mermaid
flowchart LR
    A[Street image] --> B["1 · Preprocessing<br/>Median 3×3 + Dynamic CLAHE"]
    B --> C1["HSV color<br/>red · blue · yellow"]
    B --> C2["MSER regions<br/>delta = 5"]
    B --> C3["Canny 50/150<br/>+ convex hull"]
    C1 & C2 & C3 --> D["2 · Union + NMS<br/>candidate boxes"]
    B --> E["3 · Shape verification<br/>Hough circles · polygon approx"]
    D & E --> F["4 · ROI extraction<br/>merge · NMS · filter · 64×64"]
    F --> G["5 · HOG features<br/>1,764-dim"]
    G --> H{"6 · SVM #1<br/>sign or background?"}
    H -- background --> X[discard]
    H -- sign --> I["SVM #2<br/>52 sign classes"]
    I --> J[Box + sign name]
```

## 📊 Results

Evaluated on a held-out validation set of **517 images (3,901 ROIs)**. The split is made **by source image**, so no crop of a validation photo is ever seen during training.

| Stage | Accuracy | Macro F1 |
|---|:---:|:---:|
| **SVM #1** · sign vs background | **0.968** | **0.955** |
| **SVM #2** · 52-class sign type | **0.891** | **0.802** |
| **End-to-end** · SVM #1 → SVM #2 with confidence thresholds | **0.952** | **0.753** |

**Candidate detection recall** (IoU ≥ 0.3, 100 sampled images): the best single detector (MSER) reaches 0.63, while fusing all three detectors with NMS lifts recall to **0.78**, and adding shape-based candidates brings it to **0.82**.

**Speed:** median **2.35 s per image** on CPU, over 32 unseen web images.

<details>
<summary><b>Confusion matrix of the 52-class SVM</b></summary>
<br>
<img src="docs/images/06_confusion_matrix.png" alt="Confusion matrix" width="80%">
</details>

### More detections

<img src="docs/images/demo_2.png" alt="Truck prohibition signs" width="100%">
<img src="docs/images/demo_3.png" alt="Many signs on a busy road" width="100%">

## 🔍 Stage by stage

<details open>
<summary><b>1 · Preprocessing: Median blur + Dynamic CLAHE</b></summary>
<br>

A 3×3 median filter removes sensor and compression noise while keeping the sharp red/white sign borders that later stages depend on. CLAHE then equalises contrast on the L channel of LAB, with `clipLimit` chosen **per image** from the spread of brightness (std < 50 → 4.0, 50–100 → 2.0, ≥ 100 → 1.0).

<img src="docs/images/01_preprocessing.png" alt="Before and after preprocessing" width="100%">
<img src="docs/images/01_clahe_histogram.png" alt="L-channel histogram before and after CLAHE" width="70%">
</details>

<details>
<summary><b>2 · Candidate boxes: HSV + MSER + Canny/convex hull, fused by NMS</b></summary>
<br>

Three independent detectors look for signs in different ways: **color** (HSV thresholds for red, blue and yellow), **stable regions** (MSER) and **closed edges** (Canny + dilation + convex hull). Each one misses signs the others catch, so their boxes are combined and de-duplicated with Non-Maximum Suppression. Every threshold was picked from a recall/precision sweep.

<img src="docs/images/02_candidate_boxes.png" alt="Boxes from each detector and their union" width="100%">
</details>

<details>
<summary><b>3 · Shape verification: Hough circles and polygon approximation</b></summary>
<br>

Vietnamese signs have regular shapes tied to their meaning: **circles** for prohibitory (P.*) and mandatory (R.*) signs, **triangles** for warnings (W.*), **rectangles** for information (I.*, S.*). Hough Circle Transform and `approxPolyDP` with angle, side-ratio and fill filters add candidates that color alone misses, such as white or black signs.
</details>

<details>
<summary><b>4 · ROI extraction and labelling</b></summary>
<br>

Candidates from steps 2 and 3 are merged, filtered by size (≥ 12 px) and aspect ratio (0.4–1.9), cropped from the preprocessed image and resized to 64×64. A ROI is labelled as a sign when it overlaps a ground-truth box with IoU ≥ 0.5, giving 4,733 positive and 14,626 background crops.
</details>

<details>
<summary><b>5 · HOG features</b></summary>
<br>

Histogram of Oriented Gradients describes each ROI by the direction of its edges, which captures both the outer shape and the symbol inside. Parameters (9 orientations, 8×8 pixels per cell, 2×2 cells per block) were chosen by comparing alternatives visually and by score.

<img src="docs/images/05_hog_positive.png" alt="HOG of a sign" width="48%"> <img src="docs/images/05_hog_negative.png" alt="HOG of background" width="48%">
</details>

<details>
<summary><b>6 · Two-stage SVM classifier</b></summary>
<br>

**SVM #1** (RBF, C = 5, balanced class weights) decides whether a ROI is a sign at all. **SVM #2** (RBF, C = 5) is trained only on real signs and names one of 52 classes. The two confidence thresholds (0.5 and 0.3) were tuned together on the validation set to maximise end-to-end F1.
</details>

## 💡 Key design decisions

The choices I made, and the evidence behind them:

- **Recall first, precision later.** A sign missed by the candidate stage can never be recovered, so I tuned detection for recall and made the SVMs responsible for rejecting false positives.
- **Several weak detectors beat one strong one.** Fusing HSV, MSER and edges raised recall from 0.63 to 0.78 compared with the best single method.
- **Perceptual hashing for data cleaning.** I removed 684 near-duplicate images with pHash, which (unlike MD5) still matches images that were resized or re-compressed.
- **No data leakage.** I split train and validation by original photo, not by crop.
- **Two stages instead of one 53-class model.** Background crops outnumber signs about 3 to 1; separating "is it a sign?" from "which sign?" keeps the multi-class model focused on fine differences between signs.
- **One source of truth for parameters.** Every tuned value is saved to `config.yaml` by its notebook and read back by the end-to-end pipeline.

## 🎓 What I learned

- How to break a vision problem into stages and measure each one separately, so I always knew where errors came from.
- That in a cascade the first stage's recall is the ceiling for the whole system, which shaped how I tuned every threshold.
- How class imbalance and rare classes distort accuracy, and why I report macro F1 next to it.
- Writing research-style notebooks: hypothesis, parameter sweep, numbers, conclusion.

## ⚠️ Limitations and next steps

- About 11% of real-sign ROIs are rejected by SVM #1, which caps end-to-end recall. A cascade with a lower first-stage threshold or hard-negative mining could help.
- Rare classes with few examples pull macro F1 down. Data augmentation or merging visually identical classes are natural next steps.
- Running three detectors plus shape checks costs speed; a lighter candidate stage or parallel processing would bring it closer to real time.

## 🚀 Quick start

```bash
git clone https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition.git
cd vietnam-traffic-sign-recognition
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**1. Get the pre-trained models**

Download `svm_binary.joblib` (81 MB) and `svm_multiclass.joblib` (52 MB) from the [latest release](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/latest) (mirror: [Google Drive](https://drive.google.com/drive/folders/1M7t15tlBiaW2yPIPrH99wrzfbEpIRdEZ)) and put them in `outputs/models/`.

**2. Run on your own images**

```bash
python predict.py --image path/to/street.jpg            # one image
python predict.py --image path/to/folder --lang en      # a whole folder, English sign names
```

For each image the script prints the signs found, saves an annotated copy and writes all results (class name, confidence, bounding box) to `outputs/predictions/detections.json`.

**Interactive demo:** put photos in a `test/` folder and run `notebooks/run_pipeline.ipynb` to see each stage side by side and measure speed.

**Retrain from scratch:** download the VNST dataset into `data/raw/images/` and `data/raw/labels/` (YOLO format), then run notebooks `00` → `06` in order. Each notebook writes its outputs to `data/processed/` and saves its chosen parameters to `config.yaml`. A step-by-step guide in Vietnamese is in [docs/HUONG_DAN_CHAY.md](docs/HUONG_DAN_CHAY.md).

## 🗂 Project structure

```
.
├── predict.py                 # command-line inference on images or folders
├── config.yaml                # all tuned parameters, read by the pipeline
├── requirements.txt
├── src/
│   ├── preprocessing.py       # 1 · median blur + dynamic CLAHE
│   ├── segmentation.py        # HSV masks
│   ├── task2_union.py         # 2 · HSV / MSER / Canny-hull boxes + NMS
│   ├── hough_detection.py     # 3 · Hough circles
│   ├── polygon_detection.py   # 3 · triangles and rectangles
│   ├── roi_extraction.py      # 4 · merge, NMS, crop ROIs
│   ├── feature_extraction.py  # 5 · HOG
│   ├── classifier.py          # 6 · two-stage SVM: train, evaluate, predict
│   ├── pipeline.py            # end-to-end detection on one image
│   └── data_loader.py, utils.py
├── notebooks/
│   ├── 00_dataset_exploration.ipynb
│   ├── 01_task1_preprocessing.ipynb … 06_task6_svm.ipynb
│   └── run_pipeline.ipynb     # end-to-end demo and timing
├── data/raw/                  # 5 sample images + labels, 52 class names (EN/VI), split lists
├── docs/                      # Vietnamese guide and README images
└── outputs/models/            # place the .joblib models here
```

Each notebook documents one stage: the goal, parameter sweeps with tables and figures, and a short written conclusion explaining the choice.

## 📚 References

- **Dataset:** VNST, Vietnamese traffic sign dataset, Kaggle. Only 5 sample images are included in this repository; please download the full dataset from its original source and follow its license.
- **Dynamic CLAHE:** Vieira, L. (2024). *Comparing Performance of Preprocessing Techniques for Traffic Sign Recognition Using a HOG-SVM*, section 3.5.
- **HOG:** Dalal, N. & Triggs, B. (2005). *Histograms of Oriented Gradients for Human Detection*. CVPR.

## 📄 License

The code is released under the [MIT License](LICENSE). The dataset is not covered by this license.

## 👤 Author

**Lê Ngọc Thiên Ý**: designed, implemented and evaluated this project on my own.

I'm interested in computer vision and machine learning roles. Feel free to reach out or open an issue with questions about the project.

[![GitHub](https://img.shields.io/badge/GitHub-LeNgocThienY-181717?logo=github)](https://github.com/LeNgocThienY)
