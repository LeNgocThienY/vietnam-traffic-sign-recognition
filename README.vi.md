<div align="center">

# Nhận diện biển báo giao thông Việt Nam

Phát hiện và phân loại 52 lớp biển báo giao thông Việt Nam bằng Computer Vision cổ điển và bộ phân loại HOG + SVM hai tầng.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![tests](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml/badge.svg)](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml)

[English](README.md) · **Tiếng Việt**

<img src="docs/images/demo_1.png" alt="Kết quả nhận diện biển báo" width="100%">

</div>

## Mục lục

- [Điểm nổi bật](#điểm-nổi-bật)
- [Phương pháp](#phương-pháp)
- [Kết quả](#kết-quả)
- [Cài đặt](#cài-đặt)
- [Sử dụng](#sử-dụng)
- [Dữ liệu](#dữ-liệu)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Tài liệu tham khảo](#tài-liệu-tham-khảo)
- [Giấy phép](#giấy-phép)

## Điểm nổi bật

- **Không dùng deep learning:** mọi bước đều dựa trên xử lý ảnh và học máy cổ điển, dễ giải thích.
- **52 lớp biển báo**, có tên tiếng Việt và tiếng Anh.
- **Độ chính xác end-to-end 95,2%** trên tập ảnh kiểm định.
- **Chạy nhận diện bằng một dòng lệnh** cho một ảnh hoặc cả thư mục qua `predict.py`.
- **Quản lý tham số tập trung** trong một file `config.yaml`.

## Phương pháp

```mermaid
flowchart LR
    A[Ảnh] --> B[Tiền xử lý]
    B --> C[Phát hiện vùng ứng viên]
    B --> D[Kiểm tra hình dạng]
    C & D --> E[Trích xuất ROI]
    E --> F[Đặc trưng HOG]
    F --> G[SVM 1: biển báo / nền]
    G --> H[SVM 2: 52 lớp]
```

| Bước | Kỹ thuật |
|---|---|
| Tiền xử lý | Lọc median, CLAHE thích ứng theo độ tương phản trên kênh L |
| Phát hiện vùng ứng viên | Ngưỡng màu HSV, MSER, Canny + convex hull, hợp nhất bằng NMS |
| Kiểm tra hình dạng | Hough circle, xấp xỉ đa giác (tam giác, chữ nhật) |
| Trích xuất ROI | Lọc theo kích thước và tỷ lệ khung, resize về 64×64 |
| Đặc trưng | HOG: 9 hướng, cell 8×8 px, block 2×2 (1.764 chiều) |
| Phân loại | SVM RBF nhị phân (biển báo / nền) → SVM RBF đa lớp (52 lớp) |

## Kết quả

Đánh giá trên 517 ảnh kiểm định, chia theo ảnh gốc để tránh rò rỉ dữ liệu.

| Tầng | Accuracy | Macro F1 |
|---|:---:|:---:|
| Biển báo / nền | 0,968 | 0,955 |
| Phân loại biển báo (52 lớp) | 0,891 | 0,802 |
| **End-to-end** | **0,952** | **0,753** |

<p align="center">
  <img src="docs/images/demo_2.png" alt="Ví dụ nhận diện" width="100%">
  <img src="docs/images/demo_3.png" alt="Ví dụ nhận diện" width="100%">
</p>

## Cài đặt

```bash
git clone https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition.git
cd vietnam-traffic-sign-recognition
pip install -r requirements.txt
```

Tải các model đã huấn luyện từ [Release v1.0](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/tag/v1.0) và đặt vào `outputs/models/`:

| File | Mô tả | Dung lượng |
|---|---|---|
| [`svm_binary.joblib`](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/download/v1.0/svm_binary.joblib) | Tầng 1: biển báo / nền | 81 MB |
| [`svm_multiclass.joblib`](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/download/v1.0/svm_multiclass.joblib) | Tầng 2: phân loại 52 lớp | 52 MB |

`app.py` tự tải hai file này ở lần chạy đầu tiên.

## Sử dụng

**Nhận diện**

```bash
python predict.py --image duong/dan/anh.jpg          # một ảnh
python predict.py --image duong/dan/thu_muc          # cả thư mục
python predict.py --image duong/dan/anh.jpg --lang en   # tên lớp tiếng Anh
```

Ảnh kết quả và file `detections.json` (lớp, độ tin cậy, khung bao) được lưu vào `outputs/predictions/`.

**Huấn luyện và đánh giá**

Đặt bộ dữ liệu vào `data/raw/images/` và `data/raw/labels/`, sau đó:

```bash
python train.py --workers 8                                    # huấn luyện lại hai tầng SVM
python evaluate.py                                             # mAP@0.5, precision, recall, tốc độ
python evaluate.py --yolo outputs/models/yolov8n_vnst.pt       # so sánh với YOLOv8 trên cùng tập ảnh
python app.py                                                  # web demo chạy cục bộ (Gradio)
```

Các notebook trình bày quá trình khảo sát và lựa chọn tham số cho từng bước:

| Notebook | Bước |
|---|---|
| `00_dataset_exploration` | Phân tích dữ liệu, loại ảnh trùng |
| `01_preprocessing` | Tiền xử lý |
| `02_candidate_detection` | Phát hiện vùng ứng viên |
| `03_shape_verification` | Kiểm tra hình dạng |
| `04_roi_extraction` | Trích xuất và gán nhãn ROI |
| `05_hog_features` | Trích xuất đặc trưng HOG |
| `06_svm_classifier` | Huấn luyện SVM và chọn ngưỡng |
| `07_yolov8_baseline` | Fine-tune YOLOv8n (Colab / Kaggle) |
| `08_pipeline_demo` | Demo end-to-end và đo thời gian |

Hướng dẫn chi tiết: [docs/HUONG_DAN_CHAY.md](docs/HUONG_DAN_CHAY.md).

## Dữ liệu

Bộ dữ liệu biển báo giao thông Việt Nam VNST (Kaggle): 3.216 ảnh đường phố, nhãn định dạng YOLO, còn 2.532 ảnh sau khi loại ảnh gần trùng. Repo chỉ kèm 5 ảnh mẫu.

## Cấu trúc thư mục

```
├── config.yaml          # tham số pipeline
├── predict.py           # nhận diện bằng dòng lệnh
├── train.py             # huấn luyện SVM hai tầng
├── evaluate.py          # đánh giá mAP trên ảnh (HOG + SVM và YOLO)
├── app.py               # web demo Gradio
├── requirements.txt
├── src/                 # mỗi bước pipeline một module, cùng config, data, metrics, visualize
├── tests/               # unit test (chạy tự động bằng GitHub Actions)
├── notebooks/           # thí nghiệm và khảo sát tham số, mỗi bước một notebook
├── data/raw/            # ảnh mẫu, nhãn, tên lớp, danh sách chia tập
└── docs/                # hình ảnh và hướng dẫn tiếng Việt
```

## Tài liệu tham khảo

- L. Vieira, *Comparing Performance of Preprocessing Techniques for Traffic Sign Recognition Using a HOG-SVM*, 2024.
- N. Dalal and B. Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR 2005.

## Giấy phép

Phát hành theo [giấy phép MIT](LICENSE). Bộ dữ liệu tuân theo giấy phép riêng của nó.
