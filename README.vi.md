<div align="center">

# Nhận diện biển báo giao thông Việt Nam

Phát hiện và phân loại 52 lớp biển báo giao thông Việt Nam. Mô hình chính là YOLOv8n đã fine-tune; pipeline HOG + SVM cổ điển tự xây dựng đóng vai trò baseline và được cải thiện dựa trên phân tích lỗi.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111F68)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![tests](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml/badge.svg)](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml)

[English](README.md) · **Tiếng Việt**

<img src="docs/images/demo_main.jpg" alt="Biển báo được YOLOv8n nhận diện" width="100%">

</div>

## Mục lục

- [Điểm nổi bật](#điểm-nổi-bật)
- [Kết quả](#kết-quả)
- [Cải thiện baseline cổ điển](#cải-thiện-baseline-cổ-điển)
- [Phương pháp](#phương-pháp)
- [Cài đặt](#cài-đặt)
- [Sử dụng](#sử-dụng)
- [Dữ liệu](#dữ-liệu)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)

## Điểm nổi bật

- **Mô hình nhanh và nhẹ:** YOLOv8n đạt mAP@0.5 0,958 trên 639 ảnh kiểm định, chạy khoảng 0,03 s mỗi ảnh trên CPU, dung lượng 6,3 MB.
- **Baseline cổ điển tự xây dựng:** tiền xử lý, đề xuất vùng bằng màu / MSER / cạnh, kiểm tra hình dạng, đặc trưng HOG và chuỗi SVM, toàn bộ nằm trong `src/`.
- **Cùng một thước đo:** một script (`evaluate.py`) chấm cả hai mô hình bằng mAP@0.5 trên cùng tập ảnh.
- **Phân tích lỗi dẫn tới cải tiến thật:** đo xem baseline bỏ sót biển ở đâu đã nâng mAP từ 0,489 lên 0,567 và giúp nó chạy nhanh hơn 4,6 lần.
- **52 lớp biển báo**, có tên tiếng Việt và tiếng Anh, chạy nhận diện bằng một dòng lệnh và có web demo Gradio.

## Kết quả

Tập kiểm định gồm 639 ảnh với 1.645 biển báo, không dùng để train hay chọn ngưỡng. mAP@0.5 theo chuẩn Pascal VOC và dùng mọi kết quả phát hiện; precision và recall đo tại ngưỡng hoạt động của từng mô hình (độ tin cậy 0,25 với YOLOv8n, các ngưỡng trong `config.yaml` với HOG + SVM). Thời gian CPU đo bằng một tiến trình trên máy 4 vCPU.

| Mô hình | mAP@0.5 | Precision | Recall | Thời gian CPU / ảnh | Dung lượng |
|---|:---:|:---:|:---:|:---:|:---:|
| **YOLOv8n, đã fine-tune** | **0,958** | **0,930** | **0,942** | **0,03 s** | **6,3 MB** |
| HOG + SVM, bản cải tiến | 0,567 | 0,704 | 0,500 | 2,2 s | 183 MB |
| HOG + SVM, bản đầu | 0,489 | 0,558 | 0,581 | 10,0 s | 133 MB |

AP của từng lớp cho mọi mô hình nằm trong [`outputs/eval_results.json`](outputs/eval_results.json).

<img src="docs/images/compare.jpg" alt="YOLOv8n và HOG + SVM trên cùng một ảnh" width="100%">

## Cải thiện baseline cổ điển

Phần phân tích dưới đây dựa trên kết quả kiểm định của pipeline bản đầu. Các tham số mới và ngưỡng tin cậy sau đó chỉ được chọn trên ảnh train.

| Phân tích cho thấy | Thay đổi | Kết quả trên tập kiểm định |
|---|---|---|
| 31% số biển không có vùng ứng viên nào. Gần một nửa số ca bỏ sót (234/505) là biển nhỏ hơn 20 px; biển bị nghiêng chỉ chiếm 31 ca. | Giảm kích thước vùng tối thiểu ở mọi phương pháp đề xuất và nới NMS giữa các vùng đề xuất. | Tỉ lệ biển có vùng ứng viên 69,3% → 80,4% |
| 86% thời gian dành cho việc chấm khoảng 360 vùng mỗi ảnh bằng SVM RBF. | Một SVM tuyến tính (82 KB) lọc vùng trước; SVM RBF chỉ chấm các vùng còn lại. | 10,0 s → 2,2 s mỗi ảnh, dù số vùng tăng lên khoảng 750 |
| Bộ lọc tuyến tính để lọt nhiều nền hơn. | Tầng 2 học thêm một lớp "nền" từ các vùng mà bộ lọc nhận nhầm. | Precision 0,558 → 0,704 |
| Biển nhìn xiên hoặc nằm lệch trong khung bị phân loại kém. | Mỗi biển trong tập train có thêm hai bản tăng cường: xoay tới 12°, biến đổi phối cảnh, lệch khung, đổi độ sáng. | Macro F1 tầng 2 trên vùng đã cắt 0,80 → 0,86 |

Khoảng cách còn lại với YOLOv8n nằm ở bản chất phương pháp. Đặc trưng HOG thiết kế tay vẫn bỏ sót biển nhỏ và biển xanh (AP 0,72 với biển cấm, 0,50 với biển cảnh báo và 0,33 với biển hiệu lệnh, so với tối thiểu 0,93 của YOLOv8n), còn SVM RBF phình to theo số support vector (183 MB). Một mô hình tự học đặc trưng vừa chính xác hơn vừa nhỏ hơn nhiều.

## Phương pháp

**YOLOv8n.** Fine-tune từ trọng số pretrained trên COCO trong 50 epoch, ảnh 640 px, ở `notebooks/07_yolov8_baseline.ipynb` (GPU Colab hoặc Kaggle).

**Pipeline HOG + SVM.**

```mermaid
flowchart LR
    A[Ảnh] --> B[Tiền xử lý]
    B --> C[Phát hiện vùng ứng viên]
    B --> D[Kiểm tra hình dạng]
    C & D --> E[Trích xuất ROI]
    E --> F[Đặc trưng HOG]
    F --> G[SVM tuyến tính: biển báo / nền]
    G --> H[SVM RBF: 52 lớp + nền]
```

| Bước | Kỹ thuật |
|---|---|
| Tiền xử lý | Lọc median, CLAHE thích ứng theo độ tương phản trên kênh L |
| Phát hiện vùng ứng viên | Ngưỡng màu HSV, MSER, Canny + convex hull, hợp nhất bằng NMS |
| Kiểm tra hình dạng | Hough circle, xấp xỉ đa giác (tam giác, chữ nhật) |
| Trích xuất ROI | Lọc theo kích thước và tỷ lệ khung, resize về 64×64 |
| Đặc trưng | HOG: 9 hướng, cell 8×8 px, block 2×2 (1.764 chiều) |
| Phân loại | Bộ lọc SVM tuyến tính đã hiệu chỉnh xác suất → SVM RBF trên 52 lớp và lớp nền |

## Cài đặt

```bash
git clone https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition.git
cd vietnam-traffic-sign-recognition
pip install -r requirements.txt
```

Tải các model đã huấn luyện từ [Release v2.0](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/tag/v2.0) và đặt vào `outputs/models/`:

| File | Mô tả | Dung lượng |
|---|---|---|
| [`yolov8n_vnst.pt`](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/download/v2.0/yolov8n_vnst.pt) | Mô hình YOLOv8n (mặc định) | 6,3 MB |
| [`svm_binary.joblib`](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/download/v2.0/svm_binary.joblib) | HOG + SVM tầng 1: bộ lọc tuyến tính | 0,1 MB |
| [`svm_multiclass.joblib`](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/download/v2.0/svm_multiclass.joblib) | HOG + SVM tầng 2: 52 lớp + nền | 182 MB |

`app.py` tự tải các file này ở lần chạy đầu tiên.

## Sử dụng

**Nhận diện**

```bash
python predict.py --image duong/dan/anh.jpg          # một ảnh, dùng YOLOv8n
python predict.py --image duong/dan/thu_muc          # cả thư mục
python predict.py --image duong/dan/anh.jpg --model hog-svm   # pipeline cổ điển
python predict.py --image duong/dan/anh.jpg --lang en         # tên lớp tiếng Anh
```

Ảnh kết quả và file `detections.json` (lớp, độ tin cậy, khung bao) được lưu vào `outputs/predictions/`.

**Huấn luyện và đánh giá**

Đặt dữ liệu vào `data/raw/images/` và `data/raw/labels/`, sau đó:

```bash
# Huấn luyện lại chuỗi HOG + SVM (YOLOv8n: notebooks/07_yolov8_baseline.ipynb)
python train.py --workers 8

# mAP@0.5, precision, recall và thời gian chạy của cả hai mô hình trên tập kiểm định
python evaluate.py --yolo outputs/models/yolov8n_vnst.pt

# Web demo chạy cục bộ (Gradio)
python app.py
```

Các notebook ghi lại quá trình thiết kế từng bước của pipeline cổ điển:

| Notebook | Bước |
|---|---|
| `00_dataset_exploration` | Phân tích dữ liệu, loại ảnh gần trùng |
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

Bộ dữ liệu biển báo giao thông Việt Nam VNST (Kaggle): 3.216 ảnh đường phố với nhãn định dạng YOLO, còn 2.532 ảnh sau khi loại ảnh gần trùng. Repo chỉ kèm 5 ảnh mẫu.

## Cấu trúc thư mục

```
├── config.yaml          # tham số pipeline HOG + SVM
├── predict.py           # nhận diện bằng dòng lệnh (YOLOv8n hoặc HOG + SVM)
├── train.py             # huấn luyện chuỗi HOG + SVM
├── evaluate.py          # đánh giá mAP trên toàn ảnh cho cả hai mô hình
├── app.py               # web demo Gradio
├── requirements.txt
├── src/                 # mỗi bước một module, kèm config, data, metrics, visualize
├── tests/               # unit test (chạy trên GitHub Actions)
├── notebooks/           # thí nghiệm và khảo sát tham số, mỗi bước một notebook
├── data/raw/            # ảnh mẫu, nhãn, tên lớp, danh sách chia tập
└── docs/                # hình ảnh và hướng dẫn tiếng Việt
```
