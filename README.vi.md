# Nhận diện biển báo giao thông Việt Nam

**Phát hiện và gọi tên 52 loại biển báo giao thông Việt Nam trong ảnh đường phố.**

[![tests](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml/badge.svg)](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-Web-005CED?logo=onnx&logoColor=white)
[![Hugging Face](https://img.shields.io/badge/Demo-Hugging_Face_Space-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/Lyntxxx/vietnam-traffic-sign-recognition)

[**Demo trực tuyến**](https://huggingface.co/spaces/Lyntxxx/vietnam-traffic-sign-recognition) · [Chạy nhanh](#chạy-nhanh) · [English](README.md)

<img src=".github/assets/demo.gif" alt="YOLOv8n nhận diện biển báo trên bản demo chạy trong trình duyệt" width="100%">

<table>
  <tr>
    <td><h3>0.958</h3>mAP@0.5 trên 639 ảnh kiểm tra</td>
    <td><h3>0.03 s</h3>mỗi ảnh trên CPU</td>
    <td><h3>6.3 MB</h3>kích thước mô hình</td>
    <td><h3>52</h3>lớp biển báo</td>
    <td><h3>26</h3>bài kiểm thử tự động</td>
  </tr>
</table>

## Mục lục

- [Bài toán](#bài-toán)
- [Kiến trúc](#kiến-trúc)
- [Kết quả](#kết-quả)
- [Chạy nhanh](#chạy-nhanh)
- [Cách chạy từng phần](#cách-chạy-từng-phần)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Hạn chế](#hạn-chế)

## Bài toán

Hệ thống hỗ trợ lái xe và bản đồ cần tìm mọi biển báo trong ảnh và gọi đúng tên. Dự án huấn luyện mô hình YOLOv8n nhỏ gọn trên bộ dữ liệu [VNST](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs) (3.216 ảnh, 8.334 biển, 52 lớp) và so sánh với pipeline HOG + SVM cổ điển.

| Khó khăn | Cách xử lý |
|---|---|
| Một nửa số biển hẹp hơn 3% chiều rộng ảnh. | Huấn luyện YOLOv8n ở 640 px, và cho pipeline cổ điển đề xuất vùng nhỏ tới 8 px. |
| Nhiều lớp trông gần như giống nhau, ví dụ biển giới hạn tốc độ 40, 50, 60 và 80. | Báo cáo AP cho từng lớp, không chỉ con số tổng. |
| Biển bị chụp nghiêng, trong bóng râm hoặc ngược sáng. | Tăng tương phản bằng CLAHE, đồng thời xoay, nghiêng và đổi độ sáng vùng huấn luyện. |
| Mô hình phải chạy được khi không có GPU. | Xuất YOLOv8n sang ONNX và chạy ngay trong trình duyệt. |
| Hai phương pháp cần được so sánh công bằng. | Chấm cả hai trên cùng tập kiểm tra, cùng script và cùng thước đo. |

## Kiến trúc

<img src=".github/assets/architecture.png" alt="Hai pipeline YOLOv8n và HOG + SVM" width="100%">

| Công cụ | Vai trò |
|---|---|
| **Ultralytics YOLOv8n** | Một mạng vừa tìm vừa phân loại biển, fine-tune từ trọng số COCO |
| **ONNX Runtime Web** | Chạy mô hình trong trình duyệt, ảnh không rời khỏi máy |
| **OpenCV, scikit-image** | Các bước cổ điển: CLAHE, mặt nạ màu, MSER, biên cạnh, Hough circle, HOG |
| **scikit-learn** | SVM 2 tầng: bộ lọc tuyến tính, sau đó RBF-SVM xác định loại biển |
| **Gradio** | Ứng dụng web chạy cục bộ cho cả hai mô hình |
| **pytest, ruff, GitHub Actions** | Kiểm thử và lint sau mỗi lần push |

## Kết quả

Hai mô hình được chấm bằng `scripts/evaluate.py` trên 639 ảnh kiểm tra (1.645 biển) không dùng để huấn luyện.

| Mô hình | mAP@0.5 | Precision | Recall | Thời gian CPU mỗi ảnh | Kích thước |
|---|---:|---:|---:|---:|---:|
| **YOLOv8n** | **0.958** | **0.930** | **0.942** | **0.03 s** | **6.3 MB** |
| HOG + SVM | 0.567 | 0.846 | 0.505 | 2.2 s | 183 MB |

<img src=".github/assets/ap_by_group.png" alt="AP theo nhóm biển báo" width="100%">

<img src=".github/assets/compare.jpg" alt="YOLOv8n và HOG + SVM trên cùng một ảnh" width="100%">

**Phát hiện chính**

- **Bước đề xuất vùng giới hạn recall:** chỉ 80,4% biển có vùng ứng viên, phần còn lại SVM không bao giờ nhìn thấy.
- **HOG khó nhận biển xanh:** HOG + SVM đạt AP 0.72 với biển cấm màu đỏ nhưng chỉ 0.33 với biển hiệu lệnh màu xanh. YOLOv8n đạt trên 0.92 ở mọi nhóm.
- **YOLOv8n nhỏ và nhanh hơn:** RBF-SVM phải lưu 182 MB support vector và chấm khoảng 750 vùng trên mỗi ảnh.

<details>
<summary><b>Cách đánh giá</b></summary>

- **Thước đo:** mAP@0.5 theo Pascal VOC, lấy trung bình trên các lớp có trong ảnh kiểm tra.
- **Ngưỡng vận hành:** confidence 0.25 cho YOLOv8n; ngưỡng trong `config.yaml` cho HOG + SVM, chọn trên ảnh train.
- **Validation:** YOLOv8n dùng ảnh kiểm tra để chọn epoch tốt nhất khi huấn luyện.
- **Thời gian:** trung vị mỗi ảnh, một tiến trình CPU, máy cloud 4 vCPU.
- **AP từng lớp:** [`outputs/eval_results.json`](outputs/eval_results.json).

</details>

## Chạy nhanh

```bash
git clone https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition.git
cd vietnam-traffic-sign-recognition
pip install -r requirements.txt
python -m scripts.predict --image data/raw/images/0589.jpg
```

Lần chạy đầu tự tải mô hình từ [Release v2.0](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/tag/v2.0) vào `outputs/models/`. Ảnh đã vẽ khung và `detections.json` được lưu trong `outputs/predictions/`.

## Cách chạy từng phần

Chạy mọi lệnh từ thư mục gốc của repo.

| Phần | Lệnh | Kết quả |
|---|---|---|
| 1. Nhận diện biển báo | `python -m scripts.predict --image <ảnh hoặc thư mục>` | Khung và tên biển của YOLOv8n trong `outputs/predictions/` |
| 2. Pipeline cổ điển | `python -m scripts.predict --image <ảnh> --model hog-svm` | Kết quả tương tự từ HOG + SVM |
| 3. Ứng dụng web | `python -m scripts.app` | Ứng dụng Gradio tại http://127.0.0.1:7860 |
| 4. Huấn luyện YOLOv8n | [`notebooks/07_yolov8_training.ipynb`](notebooks/07_yolov8_training.ipynb) trên GPU Kaggle | `best.pt` và bản ONNX |
| 5. Huấn luyện HOG + SVM | `python -m scripts.train --workers 8` | `outputs/models/svm_*.joblib`, khoảng 45 phút trên 4 nhân CPU |
| 6. Đánh giá cả hai | `python -m scripts.evaluate --yolo outputs/models/yolov8n_vnst.pt --workers 4` | `outputs/eval/eval_results.json` |
| 7. Kiểm thử và lint | `pytest -q` · `ruff check .` | 26 bài kiểm thử, ruff |

Bước 5 và 6 cần toàn bộ bộ dữ liệu [VNST](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs) trong `data/raw/images/` và `data/raw/labels/`. Danh sách ảnh kiểm tra nằm ở `data/raw/split_dataset/test_files.txt`.

<details>
<summary><b>Tùy chọn khác</b></summary>

- **`--lang en`:** in tên biển bằng tiếng Anh trong `predict`.
- **`--conf 0.4`:** nâng ngưỡng confidence của YOLOv8n trong `predict`.
- **`--cache <file>.npz`:** lưu đặc trưng HOG trong `train` để lần sau dùng lại.
- **`--limit 50`:** chỉ đánh giá 50 ảnh kiểm tra đầu tiên.
- **`config.yaml`:** kích thước vùng đề xuất, ô HOG và ngưỡng SVM.

</details>

<details>
<summary><b>Notebook</b></summary>

| Notebook | Nội dung |
|---|---|
| `00_dataset_exploration` | Phân bố lớp, kích thước biển, ảnh trùng, chia train / test |
| `01_preprocessing` | Thiết lập median blur và CLAHE |
| `02_candidate_detection` | Đề xuất vùng bằng HSV, MSER, biên cạnh và độ bao phủ |
| `03_shape_verification` | Hough circle và kiểm tra đa giác |
| `04_roi_extraction` | Gộp vùng đề xuất và cắt vùng 64×64 |
| `05_hog_features` | Tham số HOG và trực quan hóa |
| `06_svm_classifier` | Phân tích SVM 2 tầng và chọn ngưỡng |
| `07_yolov8_training` | Fine-tune YOLOv8n và xuất ONNX |
| `08_pipeline_demo` | Chạy trọn pipeline cổ điển trên ảnh mẫu |

</details>

## Cấu trúc thư mục

```text
vietnam-traffic-sign-recognition/
├── scripts/
│   ├── predict.py             # nhận diện biển trên một ảnh hoặc thư mục
│   ├── train.py               # huấn luyện SVM 2 tầng
│   ├── evaluate.py            # mAP, precision, recall và thời gian của hai mô hình
│   └── app.py                 # ứng dụng web Gradio
├── src/
│   ├── hog_svm/               # pipeline cổ điển, mỗi bước một module
│   │   ├── preprocessing.py   # median blur và CLAHE
│   │   ├── segmentation.py    # mặt nạ HSV cho biển đỏ, vàng, xanh
│   │   ├── candidates.py      # đề xuất vùng bằng HSV, MSER, biên cạnh
│   │   ├── shapes.py          # Hough circle, tam giác, hình chữ nhật
│   │   ├── roi.py             # gộp, cắt và tăng cường vùng
│   │   ├── features.py        # đặc trưng HOG
│   │   ├── classifier.py      # huấn luyện và tải SVM
│   │   └── pipeline.py        # từ ảnh ra khung biển báo
│   ├── yolo.py                # mô hình YOLOv8n
│   ├── weights.py             # tìm hoặc tải file mô hình
│   ├── metrics.py             # AP và mAP theo Pascal VOC
│   └── boxes.py, data.py, config.py, visualize.py
├── notebooks/                 # 00-08, mỗi bước một notebook
├── tests/                     # kiểm thử pytest
├── data/raw/                  # 5 ảnh mẫu, nhãn, tên lớp, danh sách ảnh kiểm tra
├── outputs/                   # kết quả và file mô hình
├── config.yaml                # tham số pipeline cổ điển
└── pyproject.toml             # cấu hình pytest và ruff
```

## Hạn chế

**Mục đích sử dụng:** nghiên cứu nhận diện biển báo trên đường phố Việt Nam, không phải hệ thống an toàn.

- **Một bộ dữ liệu:** chưa đo độ chính xác ở thành phố khác, thời tiết xấu hoặc ban đêm.
- **Lớp hiếm:** các lớp chỉ có 3 đến 20 mẫu có AP không ổn định.
- **Phạm vi demo:** demo trên trình duyệt chỉ chạy YOLOv8n; HOG + SVM cần Python.

## Giấy phép

Mã nguồn: [MIT](LICENSE). Dữ liệu: [VNST trên Kaggle](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs), tải riêng; repo kèm 5 ảnh mẫu.
