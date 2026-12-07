<div align="center">

# Nhận diện biển báo giao thông Việt Nam

Phát hiện và phân loại 52 lớp biển báo giao thông Việt Nam bằng Computer Vision cổ điển và bộ phân loại HOG + SVM hai tầng, có so sánh với YOLOv8n đã fine-tune.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![tests](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml/badge.svg)](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml)

[English](README.md) · **Tiếng Việt**

<img src="docs/images/demo_main.jpg" alt="Kết quả nhận diện biển báo" width="100%">

</div>

## Mục lục

- [Điểm nổi bật](#điểm-nổi-bật)
- [Phương pháp](#phương-pháp)
- [Kết quả](#kết-quả)
- [Cài đặt](#cài-đặt)
- [Sử dụng](#sử-dụng)
- [Dữ liệu](#dữ-liệu)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)

## Điểm nổi bật

- **Không dùng deep learning:** mọi bước đều dựa trên xử lý ảnh và học máy cổ điển, dễ giải thích.
- **52 lớp biển báo**, có tên tiếng Việt và tiếng Anh.
- **So sánh với YOLOv8n** trên cùng tập ảnh và cùng thước đo, kèm phân tích pipeline cổ điển mất độ chính xác ở đâu.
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

### So sánh khả năng phát hiện

Pipeline và một mô hình YOLOv8n đã fine-tune được chấm bằng cùng một script (`evaluate.py`) trên cùng 639 ảnh kiểm định, chứa 1.645 biển báo. Thước đo là mAP@0.5 theo chuẩn Pascal VOC trên toàn ảnh. Thời gian đo chỉ bằng CPU trên máy 4 vCPU.

| Mô hình | mAP@0.5 | Precision | Recall | Thời gian CPU / ảnh | Dung lượng |
|---|:---:|:---:|:---:|:---:|:---:|
| HOG + SVM (pipeline này) | 0,489 | 0,558 | 0,581 | ~10 s | 133 MB |
| YOLOv8n, đã fine-tune | **0,958** | **0,930** | **0,942** | **0,05 s** | **6,3 MB** |

Precision và recall dùng ngưỡng mặc định của từng mô hình (độ tin cậy 0,25 với YOLOv8n). AP của từng lớp cho cả hai mô hình nằm trong [`outputs/eval_results.json`](outputs/eval_results.json).

### Phân tích lỗi

- **Bước tìm vùng ứng viên giới hạn recall.** Chỉ 69,3% số biển báo được một vùng ứng viên bao trúng (IoU ≥ 0,5), phần còn lại bộ phân loại không bao giờ nhìn thấy. Giới hạn này vẫn xảy ra dù bước đề xuất đã trả về khoảng 360 vùng mỗi ảnh. Trong số biển báo được đề xuất, 84% được nhận diện đúng.
- **Độ chính xác phụ thuộc nhóm biển.** AP trung bình là 0,61 với biển cấm (P.\*, 22 lớp), 0,40 với biển cảnh báo (W.\*, 18 lớp) và 0,29 với biển hiệu lệnh (R.\*, 4 lớp).
- **Lớp hiếm bị bỏ sót.** 5 lớp có AP bằng 0 chỉ có từ 1 đến 5 mẫu kiểm định mỗi lớp. Trên 23 lớp có từ 20 mẫu trở lên, AP trung bình là 0,57 (YOLOv8n: 0,96).
- **Tốc độ.** Khoảng 86% thời gian chạy (~9 s mỗi ảnh) dành cho việc chấm khoảng 360 vùng bằng hai SVM RBF; tiền xử lý và đề xuất vùng chỉ mất ~1,5 s.

### Bộ phân loại trên vùng ứng viên

Đo trong `06_svm_classifier` trên các vùng ứng viên đã cắt, không phải trên toàn ảnh. Phần lớn các vùng là nền nên các con số này cao hơn kết quả phát hiện ở trên.

| Tầng | Accuracy | Macro F1 |
|---|:---:|:---:|
| Biển báo / nền | 0,968 | 0,955 |
| Phân loại biển báo (52 lớp) | 0,891 | 0,802 |
| Cả hai tầng | 0,952 | 0,753 |

<img src="docs/images/demo_crossing.jpg" alt="Ví dụ nhận diện" width="100%">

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
| [`yolov8n_vnst.pt`](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/download/v1.0/yolov8n_vnst.pt) | Mô hình YOLOv8n để so sánh (không bắt buộc) | 6,3 MB |

`app.py` tự tải các file này ở lần chạy đầu tiên.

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
# Huấn luyện lại hai tầng SVM
python train.py --workers 8

# mAP@0.5, precision, recall và tốc độ trên tập kiểm định
python evaluate.py

# Các chỉ số tương tự cho model YOLOv8 để so sánh
python evaluate.py --yolo outputs/models/yolov8n_vnst.pt

# Web demo chạy cục bộ (Gradio)
python app.py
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
