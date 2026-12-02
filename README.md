<div align="center">

# 🚦 Vietnam Traffic Sign Recognition

Detection and classification of 52 Vietnamese traffic signs using classical computer vision (no deep learning)

**English · [Tiếng Việt](README.vi.md)**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM-F7931E?logo=scikitlearn&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

<img src="docs/images/demo_1.png" alt="Detection result" width="100%">

</div>

## Overview

Given a street photo, the system locates every traffic sign, draws its bounding box and names it in Vietnamese. The whole pipeline is built with classical image processing and machine learning: color, region and edge detection, shape verification, HOG features and a two-stage SVM.

- **Dataset:** VNST (Kaggle), 3,216 images, 52 sign classes
- **Stack:** Python, OpenCV, scikit-image, scikit-learn

## Pipeline

```mermaid
flowchart LR
    A[Image] --> B[Preprocessing<br/>Median + CLAHE]
    B --> C[Candidate boxes<br/>HSV · MSER · Canny + NMS]
    B --> D[Shape check<br/>Hough · polygon]
    C & D --> E[ROI 64×64]
    E --> F[HOG features]
    F --> G[SVM 1<br/>sign / background]
    G --> H[SVM 2<br/>52 classes]
```

1. **Preprocessing:** median blur and contrast-adaptive CLAHE.
2. **Candidate detection:** HSV color thresholds, MSER and Canny + convex hull, merged with NMS.
3. **Shape verification:** Hough circles for round signs, polygon approximation for triangles and rectangles.
4. **ROI extraction:** merge candidates, filter by size and aspect ratio, resize to 64×64.
5. **Features:** HOG (9 orientations, 8×8 cells, 2×2 blocks).
6. **Classification:** a binary SVM rejects background, then a multi-class SVM predicts the sign type.

## Results

Validation set: 517 images, split by source image.

| Stage | Accuracy | Macro F1 |
|---|:---:|:---:|
| Sign vs background | 0.968 | 0.955 |
| Sign type (52 classes) | 0.891 | 0.802 |
| End-to-end | 0.952 | 0.753 |

<img src="docs/images/demo_2.png" alt="Detection result" width="100%">
<img src="docs/images/demo_3.png" alt="Detection result" width="100%">

## Getting started

```bash
git clone https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition.git
cd vietnam-traffic-sign-recognition
pip install -r requirements.txt
```

Download `svm_binary.joblib` and `svm_multiclass.joblib` from [Releases](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/latest) (or [Google Drive](https://drive.google.com/drive/folders/1M7t15tlBiaW2yPIPrH99wrzfbEpIRdEZ)) into `outputs/models/`, then run:

```bash
python predict.py --image path/to/image.jpg
```

Results are saved to `outputs/predictions/`. To retrain, place the VNST dataset in `data/raw/` and run notebooks `00` → `06` in order (see [docs/HUONG_DAN_CHAY.md](docs/HUONG_DAN_CHAY.md)).

## Project structure

```
├── predict.py        # command-line inference
├── config.yaml       # pipeline parameters
├── src/              # preprocessing, detection, features, classifier, pipeline
├── notebooks/        # one notebook per stage + end-to-end demo
├── data/raw/         # sample images, labels and class names
└── docs/             # guide and images
```

## References

- VNST – Vietnamese traffic sign dataset, Kaggle.
- Vieira, L. (2024). *Comparing Performance of Preprocessing Techniques for Traffic Sign Recognition Using a HOG-SVM.*
- Dalal, N. & Triggs, B. (2005). *Histograms of Oriented Gradients for Human Detection.* CVPR.

## License

[MIT](LICENSE). The dataset is not covered by this license.

## Author

**Lê Ngọc Thiên Ý** · [GitHub](https://github.com/LeNgocThienY)
