# Nhận diện biển báo giao thông Việt Nam

**Phát hiện và phân loại 52 loại biển báo giao thông Việt Nam trong ảnh đường phố**<br>
Mô hình YOLOv8n đã fine-tune, chạy ngay trên trình duyệt, được so sánh với pipeline HOG + SVM cổ điển tự xây dựng.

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
    <td><h3>23</h3>bài kiểm thử tự động</td>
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

Một hệ thống hỗ trợ lái xe hay cập nhật bản đồ cần tìm được mọi biển báo trong ảnh đường phố và gọi đúng tên. Bộ dữ liệu [VNST](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs) có 3.216 ảnh chụp trên đường phố Việt Nam với 8.334 biển báo được gán nhãn, thuộc 52 lớp. Mục tiêu là một mô hình chính xác, đủ nhẹ để chạy trên CPU hoặc trình duyệt điện thoại, và được so sánh công bằng với một pipeline thị giác máy tính cổ điển.

| Khó khăn của dữ liệu | Cách dự án xử lý |
|---|---|
| Biển báo rất nhỏ: một nửa số biển hẹp hơn 3% chiều rộng ảnh | YOLOv8n huấn luyện ở 640 px; pipeline cổ điển đề xuất vùng nhỏ tới 8 px |
| 52 lớp, có lớp gần như giống hệt nhau (giới hạn tốc độ 40/50/60/80), có lớp chỉ có 3 mẫu | Báo cáo AP cho từng lớp, không chỉ con số tổng |
| Biển bị chụp nghiêng, trong bóng râm hoặc ngược sáng | Tăng tương phản (CLAHE), vùng huấn luyện được xoay, nghiêng và đổi độ sáng ngẫu nhiên |
| Mô hình phải chạy được khi không có GPU | YOLOv8n (6.3 MB) xuất sang ONNX, chạy trong trình duyệt bằng ONNX Runtime Web |
| Hai phương pháp rất khác nhau cần so sánh công bằng | Cùng cách chia train / test, cùng script (`scripts/evaluate.py`), cùng thước đo Pascal VOC mAP@0.5 |

## Kiến trúc

<img src=".github/assets/architecture.png" alt="Hai pipeline YOLOv8n và HOG + SVM" width="100%">

| Công cụ | Vai trò |
|---|---|
| **Ultralytics YOLOv8n** | Bản nhỏ nhất của YOLOv8: một mạng vừa tìm vừa phân loại biển, fine-tune từ trọng số COCO |
| **ONNX Runtime Web** | Chạy mô hình đã xuất ngay trong trình duyệt, demo không cần server và ảnh không rời khỏi máy |
| **OpenCV + scikit-image** | Các bước cổ điển: CLAHE, mặt nạ màu, MSER, biên cạnh, Hough circle, đặc trưng HOG |
| **scikit-learn** | SVM 2 tầng: bộ lọc tuyến tính cho tốc độ, sau đó RBF-SVM xác định loại biển |
| **Gradio** | Ứng dụng web chạy cục bộ để thử từng mô hình với ảnh của bạn |
| **pytest + GitHub Actions** | Kiểm thử và lint sau mỗi lần push |

## Kết quả

Hai mô hình được chấm bằng cùng script `scripts/evaluate.py` trên 639 ảnh kiểm tra (1.645 biển báo), không dùng để huấn luyện.

| Mô hình | mAP@0.5 | Precision | Recall | Thời gian CPU / ảnh | Kích thước |
|---|---:|---:|---:|---:|---:|
| **YOLOv8n** | **0.958** | **0.930** | **0.942** | **0.03 s** | **6.3 MB** |
| HOG + SVM | 0.567 | 0.846 | 0.505 | 2.2 s | 183 MB |

<img src=".github/assets/ap_by_group.png" alt="AP theo nhóm biển báo" width="100%">

<img src=".github/assets/compare.jpg" alt="YOLOv8n và HOG + SVM trên cùng một ảnh" width="100%">

**Vì sao pipeline cổ điển kém hơn**

- **Bước đề xuất vùng giới hạn recall.** Chỉ 80,4% biển báo có vùng ứng viên phù hợp, phần còn lại bộ phân loại không bao giờ nhìn thấy.
- **Đặc trưng thiết kế thủ công khó nhận biển xanh và biển cảnh báo.** HOG + SVM đạt AP 0.72 với biển cấm màu đỏ nhưng chỉ 0.33 với biển hiệu lệnh màu xanh; YOLOv8n đạt trên 0.92 ở mọi nhóm.
- **Kích thước và tốc độ.** RBF-SVM phải lưu các support vector (182 MB) và chấm khoảng 750 vùng trên mỗi ảnh.

<details>
<summary><b>Cách đo các con số</b></summary>

- mAP@0.5 theo chuẩn Pascal VOC (nội suy mọi điểm), lấy trung bình trên các lớp có trong ảnh kiểm tra.
- Precision và recall lấy tại ngưỡng vận hành của từng mô hình: confidence 0.25 cho YOLOv8n, ngưỡng trong `config.yaml` cho HOG + SVM.
- Ngưỡng của HOG + SVM được chọn trên ảnh train. YOLOv8n dùng ảnh kiểm tra làm tập validation khi huấn luyện, và Ultralytics dựa vào đó để giữ epoch tốt nhất.
- Thời gian là trung vị trên ảnh kiểm tra, chạy một tiến trình CPU trên máy cloud 4 vCPU.
- AP từng lớp của cả hai mô hình nằm trong [`outputs/eval_results.json`](outputs/eval_results.json).

</details>

## Chạy nhanh

```bash
git clone https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition.git
cd vietnam-traffic-sign-recognition
pip install -r requirements.txt
```

Chạy mô hình. Các file mô hình (`yolov8n_vnst.pt`, `svm_binary.joblib`, `svm_multiclass.joblib`) được tự tải từ [Release v2.0](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/tag/v2.0) vào `outputs/models/` ở lần chạy đầu:

```bash
python -m scripts.predict --image data/raw/images/0589.jpg
```

Ảnh đã vẽ khung và `detections.json` được lưu trong `outputs/predictions/`.

## Cách chạy từng phần

| Phần | Lệnh | Kết quả |
|---|---|---|
| 1. Nhận diện biển báo | `python -m scripts.predict --image <ảnh hoặc thư mục>` | Khung và tên biển của YOLOv8n trong `outputs/predictions/` |
| 2. Pipeline cổ điển | `python -m scripts.predict --image <ảnh> --model hog-svm` | Kết quả tương tự từ HOG + SVM |
| 3. Ứng dụng web | `python -m scripts.app` | Ứng dụng Gradio tại http://127.0.0.1:7860, chọn một trong hai mô hình |
| 4. Huấn luyện YOLOv8n | [`notebooks/07_yolov8_training.ipynb`](notebooks/07_yolov8_training.ipynb) trên GPU Kaggle | `best.pt` và bản xuất ONNX |
| 5. Huấn luyện HOG + SVM | `python -m scripts.train --workers 8` | `outputs/models/svm_*.joblib` (khoảng 45 phút trên 4 nhân CPU) |
| 6. Đánh giá cả hai | `python -m scripts.evaluate --yolo outputs/models/yolov8n_vnst.pt --workers 4` | mAP, precision, recall và thời gian trong `outputs/eval/eval_results.json` |
| 7. Kiểm thử / lint | `pytest -q` · `ruff check .` | 26 bài kiểm thử · lint |

Huấn luyện và đánh giá cần bộ dữ liệu đầy đủ: tải [VNST](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs) và đặt vào `data/raw/images/` và `data/raw/labels/` (repo chỉ kèm 5 ảnh mẫu). Các ảnh có tên trong `data/raw/split_dataset/test_files.txt` là tập kiểm tra.

<details>
<summary><b>Tuỳ chọn khác</b></summary>

- `python -m scripts.predict --lang en` in tên biển bằng tiếng Anh; `--conf 0.4` nâng ngưỡng confidence của YOLOv8n.
- `python -m scripts.train --cache data/processed/roi_features.npz` lưu đặc trưng đã trích để lần chạy sau dùng lại.
- `python -m scripts.evaluate --limit 50` chỉ chạy trên 50 ảnh kiểm tra đầu tiên để thử nhanh.
- Tham số của pipeline (kích thước vùng đề xuất, ô HOG, ngưỡng SVM) nằm trong `config.yaml`.

</details>

<details>
<summary><b>Notebook</b></summary>

| Notebook | Nội dung |
|---|---|
| `00_dataset_exploration` | Phân bố lớp, kích thước biển, ảnh trùng lặp, chia train / test |
| `01_preprocessing` | Thiết lập median blur và CLAHE |
| `02_candidate_detection` | Đề xuất vùng bằng HSV, MSER, biên cạnh và tỉ lệ biển được bao phủ |
| `03_shape_verification` | Kiểm tra hình tròn (Hough) và đa giác |
| `04_roi_extraction` | Gộp vùng đề xuất và cắt vùng 64×64 |
| `05_hog_features` | Tham số HOG và trực quan hoá |
| `06_svm_classifier` | Phân tích SVM 2 tầng và chọn ngưỡng |
| `07_yolov8_training` | Fine-tune YOLOv8n và xuất ONNX (GPU Kaggle) |
| `08_pipeline_demo` | Chạy pipeline cổ điển từ đầu đến cuối trên ảnh mẫu |

</details>

## Cấu trúc thư mục

```text
vietnam-traffic-sign-recognition/
├── scripts/                   # các lệnh chạy chính
│   ├── predict.py             # nhận diện biển trên một ảnh hoặc thư mục (YOLOv8n hoặc HOG + SVM)
│   ├── train.py               # tạo dữ liệu vùng và huấn luyện SVM 2 tầng
│   ├── evaluate.py            # mAP, precision, recall và thời gian của hai mô hình
│   └── app.py                 # ứng dụng web Gradio
├── src/
│   ├── hog_svm/               # pipeline cổ điển, mỗi bước một module
│   │   ├── preprocessing.py   # median blur + CLAHE
│   │   ├── segmentation.py    # mặt nạ HSV cho biển đỏ, vàng, xanh
│   │   ├── candidates.py      # đề xuất vùng bằng HSV, MSER, biên cạnh, gộp bằng NMS
│   │   ├── shapes.py          # Hough circle, tam giác, hình chữ nhật
│   │   ├── roi.py             # gộp vùng đề xuất, bỏ trùng, cắt và tăng cường vùng
│   │   ├── features.py        # đặc trưng HOG
│   │   ├── classifier.py      # huấn luyện, đánh giá, lưu / tải SVM
│   │   └── pipeline.py        # ảnh -> vùng -> HOG -> SVM 2 tầng -> khung
│   ├── yolo.py                # lớp bọc mô hình YOLOv8n
│   ├── weights.py             # tìm file mô hình, tự tải từ Releases nếu thiếu
│   ├── metrics.py             # AP và mAP theo Pascal VOC
│   ├── boxes.py, data.py      # hình học khung, nhãn, tên lớp, chia train / test
│   └── config.py, visualize.py  # cấu hình, vẽ kết quả
├── notebooks/                 # 00-08: phân tích dữ liệu, mỗi bước một notebook, huấn luyện YOLOv8n
├── tests/                     # 26 bài kiểm thử pytest
├── data/raw/                  # 5 ảnh mẫu, nhãn, tên lớp, danh sách ảnh kiểm tra
├── outputs/
│   ├── eval_results.json      # kết quả báo cáo ở trên, kèm AP từng lớp
│   └── models/                # file mô hình (tự tải ở lần chạy đầu)
├── config.yaml                # tham số pipeline cổ điển
├── pyproject.toml             # cấu hình pytest và ruff
└── .github/                   # CI, hình ảnh cho README
```

## Hạn chế

- Ảnh train và ảnh kiểm tra đến từ cùng một bộ dữ liệu; độ chính xác ở thành phố khác, thời tiết khác hoặc ban đêm chưa được đo.
- Các lớp có rất ít mẫu (3 đến 20 biển) có AP không ổn định.
- Demo trên trình duyệt chỉ chạy YOLOv8n; pipeline cổ điển cần Python.

## Giấy phép

Mã nguồn: [MIT](LICENSE). Dữ liệu: [VNST trên Kaggle](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs), tải riêng; repo kèm 5 ảnh mẫu cho các ví dụ.
