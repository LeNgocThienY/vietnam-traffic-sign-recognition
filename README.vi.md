# Nhận diện biển báo giao thông Việt Nam

Phát hiện và phân loại 52 lớp biển báo giao thông Việt Nam: mô hình YOLOv8n đã fine-tune, so sánh với pipeline HOG + SVM cổ điển tự xây dựng.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111F68)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![tests](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml/badge.svg)](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml)
[![Live demo](https://img.shields.io/badge/Live%20demo-Hugging%20Face-FFD21E)](https://huggingface.co/spaces/Lyntxxx/vietnam-traffic-sign-recognition)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[English](README.md) · **Tiếng Việt**

**Demo trực tuyến:** [huggingface.co/spaces/Lyntxxx/vietnam-traffic-sign-recognition](https://huggingface.co/spaces/Lyntxxx/vietnam-traffic-sign-recognition) (YOLOv8n chạy ngay trên trình duyệt, không cần cài đặt)

![Biển báo được YOLOv8n nhận diện](docs/images/demo_main.jpg)

## Kết quả

Hai mô hình được chấm bằng cùng một script (`evaluate.py`) trên 639 ảnh kiểm định không dùng khi train, chứa 1.645 biển báo.

| Mô hình | mAP@0.5 | Precision | Recall | Thời gian CPU / ảnh | Dung lượng |
|---|:---:|:---:|:---:|:---:|:---:|
| **YOLOv8n** | **0,958** | **0,930** | **0,942** | **0,03 s** | **6,3 MB** |
| HOG + SVM | 0,567 | 0,704 | 0,500 | 2,2 s | 183 MB |

mAP@0.5 theo chuẩn Pascal VOC. Precision và recall đo tại ngưỡng hoạt động của từng mô hình (độ tin cậy 0,25 với YOLOv8n, các ngưỡng trong `config.yaml` với HOG + SVM). Thời gian đo bằng một tiến trình CPU. AP của từng lớp nằm trong [`outputs/eval_results.json`](outputs/eval_results.json).

<img src="docs/images/compare.jpg" alt="YOLOv8n và HOG + SVM trên cùng một ảnh" width="100%">

### Vì sao HOG + SVM kém hơn

- **Bước tìm vùng ứng viên giới hạn recall.** Chỉ 80,4% số biển báo có vùng ứng viên bao trúng (IoU ≥ 0,5), phần còn lại bộ phân loại không bao giờ nhìn thấy.
- **Biển xanh và biển cảnh báo khó.** AP trung bình là 0,72 với biển cấm, 0,50 với biển cảnh báo và 0,33 với biển hiệu lệnh, so với tối thiểu 0,93 của YOLOv8n.
- **Dung lượng và tốc độ.** SVM RBF phải lưu các support vector (182 MB), và chấm khoảng 750 vùng mỗi ảnh mất vài giây trên CPU.

Đặc trưng thiết kế tay và bước đề xuất vùng cố định là giới hạn của hướng cổ điển; một mô hình tự học đặc trưng vừa chính xác hơn vừa nhỏ hơn nhiều.

## Cách hoạt động

**YOLOv8n** được fine-tune từ trọng số COCO trong 50 epoch, ảnh 640 px ([`notebooks/07_yolov8_training.ipynb`](notebooks/07_yolov8_training.ipynb)).

**HOG + SVM** là chuỗi các bước cổ điển, mỗi bước một module trong [`src/`](src):

```mermaid
flowchart LR
    A[Ảnh] --> B[Lọc median + CLAHE]
    B --> C[Đề xuất vùng HSV / MSER / cạnh]
    B --> D[Hough circle, đa giác]
    C & D --> E[Lọc ROI, 64×64]
    E --> F[HOG]
    F --> G[SVM tuyến tính: biển / nền]
    G --> H[SVM RBF: 52 lớp + nền]
```

Khi train, mỗi vùng biển báo được tăng cường bằng xoay, biến đổi phối cảnh, lệch khung và đổi độ sáng. Tầng 2 học thêm một lớp "nền" từ các vùng mà bộ lọc tuyến tính nhận nhầm.

## Chạy nhanh

```bash
git clone https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition.git
cd vietnam-traffic-sign-recognition
pip install -r requirements.txt
```

Tải `yolov8n_vnst.pt`, `svm_binary.joblib` và `svm_multiclass.joblib` từ [Release v2.0](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/tag/v2.0) vào `outputs/models/`, sau đó:

```bash
python predict.py --image duong/dan/anh.jpg                  # YOLOv8n
python predict.py --image duong/dan/thu_muc --model hog-svm  # pipeline cổ điển
python app.py                                                # web demo Gradio
```

Ảnh kết quả và `detections.json` được lưu vào `outputs/predictions/`. Thêm `--lang en` để hiện tên biển bằng tiếng Anh.

## Huấn luyện và đánh giá

Dữ liệu là bộ [VNST](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs) (3.216 ảnh đường phố, nhãn YOLO); repo chỉ kèm 5 ảnh mẫu. Đặt toàn bộ dữ liệu vào `data/raw/images/` và `data/raw/labels/`. Các ảnh có tên trong `data/raw/split_dataset/test_files.txt` được giữ lại để kiểm định.

```bash
python train.py --workers 8                                  # chuỗi HOG + SVM
python evaluate.py --yolo outputs/models/yolov8n_vnst.pt     # cả hai mô hình
```

Các notebook trong `notebooks/` gồm phân tích dữ liệu (`00`), thiết kế từng bước của pipeline (`01`–`06`), train YOLOv8n (`07`) và chạy thử toàn bộ pipeline (`08`).

## Cấu trúc thư mục

```
├── predict.py          # nhận diện bằng dòng lệnh
├── train.py            # train chuỗi HOG + SVM
├── evaluate.py         # mAP, precision, recall và thời gian của cả hai mô hình
├── app.py              # web demo Gradio
├── config.yaml         # tham số pipeline HOG + SVM
├── src/                # các bước pipeline, metrics và hàm vẽ
├── notebooks/          # phân tích dữ liệu, thí nghiệm từng bước, train YOLOv8n
├── tests/              # unit test (GitHub Actions)
├── data/raw/           # ảnh mẫu, nhãn, tên lớp, danh sách chia tập
├── docs/images/        # hình cho README
└── outputs/            # kết quả đánh giá; model đặt trong outputs/models/
```
