<div align="center">

# Nhận diện biển báo giao thông Việt Nam

Phát hiện và phân loại 52 lớp biển báo giao thông Việt Nam. Mô hình chính là YOLOv8n đã fine-tune; pipeline HOG + SVM cổ điển tự xây dựng đóng vai trò baseline.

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
- [Phân tích lỗi](#phân-tích-lỗi)
- [Phương pháp](#phương-pháp)
- [Cài đặt](#cài-đặt)
- [Sử dụng](#sử-dụng)
- [Dữ liệu](#dữ-liệu)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)

## Điểm nổi bật

- **Mô hình nhanh và nhẹ:** YOLOv8n đạt mAP@0.5 0,958 trên 639 ảnh kiểm định, chạy khoảng 0,03 s mỗi ảnh trên CPU, dung lượng 6,3 MB.
- **Baseline cổ điển tự xây dựng:** tiền xử lý, đề xuất vùng bằng màu / MSER / cạnh, kiểm tra hình dạng, đặc trưng HOG và chuỗi SVM, toàn bộ nằm trong `src/`.
- **Cùng một thước đo:** một script (`evaluate.py`) chấm cả hai mô hình bằng mAP@0.5 trên cùng tập ảnh.
- **Phân tích lỗi:** pipeline cổ điển kém YOLOv8n ở đâu và vì sao, đo theo từng bước.
- **52 lớp biển báo**, có tên tiếng Việt và tiếng Anh, chạy nhận diện bằng một dòng lệnh và có web demo Gradio.

## Kết quả

Tập kiểm định gồm 639 ảnh với 1.645 biển báo, không dùng để train hay chọn ngưỡng. mAP@0.5 theo chuẩn Pascal VOC và dùng mọi kết quả phát hiện; precision và recall đo tại ngưỡng hoạt động của từng mô hình (độ tin cậy 0,25 với YOLOv8n, các ngưỡng trong `config.yaml` với HOG + SVM). Thời gian CPU đo bằng một tiến trình trên máy 4 vCPU.

| Mô hình | mAP@0.5 | Precision | Recall | Thời gian CPU / ảnh | Dung lượng |
|---|:---:|:---:|:---:|:---:|:---:|
| **YOLOv8n, đã fine-tune** | **0,958** | **0,930** | **0,942** | **0,03 s** | **6,3 MB** |
| HOG + SVM | 0,567 | 0,704 | 0,500 | 2,2 s | 183 MB |

AP của từng lớp cho cả hai mô hình nằm trong [`outputs/eval_results.json`](outputs/eval_results.json).

<img src="docs/images/compare.jpg" alt="YOLOv8n và HOG + SVM trên cùng một ảnh" width="100%">

## Phân tích lỗi

Những điểm pipeline HOG + SVM kém YOLOv8n trên tập kiểm định:

- **Bước tìm vùng ứng viên giới hạn recall.** 80,4% số biển báo được một vùng ứng viên bao trúng (IoU ≥ 0,5). Phần còn lại bộ phân loại không bao giờ nhìn thấy, nên recall không thể cao hơn, dù đã có khoảng 750 vùng mỗi ảnh.
- **Độ chính xác phụ thuộc nhóm biển.** AP trung bình là 0,72 với biển cấm (P.\*), 0,50 với biển cảnh báo (W.\*) và 0,33 với biển hiệu lệnh (R.\*), so với tối thiểu 0,93 của YOLOv8n. Biển màu xanh khó nhất, như trong ảnh ở trên.
- **Tốc độ.** Tiền xử lý và đề xuất vùng mất khoảng 1,4 s mỗi ảnh, phân loại khoảng 1,0 s. Một SVM tuyến tính (82 KB) loại phần lớn các vùng trước, nên SVM RBF chậm hơn chỉ phải chấm vài vùng trông giống biển báo.
- **Dung lượng.** SVM RBF phải lưu các support vector nên nặng 182 MB, trong khi toàn bộ YOLOv8n chỉ 6,3 MB.

Đặc trưng HOG thiết kế tay và bước đề xuất vùng cố định là giới hạn của hướng cổ điển. Một mô hình tự học đặc trưng vừa chính xác hơn vừa nhỏ hơn nhiều.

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
| Huấn luyện | Tăng cường các vùng biển báo bằng xoay, biến đổi phối cảnh, lệch khung và đổi độ sáng; tầng 2 học thêm lớp "nền" từ các vùng mà bộ lọc tuyến tính nhận nhầm |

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
