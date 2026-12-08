# Hướng dẫn chạy

## 1. Chạy nhanh với model có sẵn

`config.yaml` đã chứa toàn bộ tham số đã khảo sát. `src/config.py::load_pipeline_config()` đọc file này để chạy pipeline trên ảnh mới với đúng tham số đã chốt.

Model đã huấn luyện không nằm trong repo mà được đăng ở mục Releases:

> https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/latest

1. Tải `yolov8n_vnst.pt`, `svm_binary.joblib` và `svm_multiclass.joblib`, đặt vào `outputs/models/`.
2. Chạy `python predict.py --image duong/dan/anh.jpg` (hoặc truyền cả thư mục). Mặc định dùng YOLOv8n; thêm `--model hog-svm` để chạy pipeline cổ điển. Ảnh kết quả và `detections.json` được lưu vào `outputs/predictions/`.
3. Hoặc chạy `python app.py` để mở web demo, hay mở `notebooks/08_pipeline_demo.ipynb` để xem kết quả từng bước và thời gian xử lý.

## 2. Kiến trúc pipeline

```
Ảnh gốc
  │
  ▼
Tiền xử lý          src/preprocessing.py   Median Blur 3×3 + Dynamic CLAHE trên kênh L (LAB)
  │
  ▼
Vùng ứng viên       src/candidates.py      Ngưỡng HSV + MSER + Canny/Convex Hull, hợp nhất bằng NMS
  │
  ▼
Kiểm tra hình dạng  src/shapes.py          Hough Circle (biển tròn P.*, R.*),
  │                                        xấp xỉ đa giác (tam giác W.*, chữ nhật I.*, S.*)
  ▼
Trích xuất ROI      src/roi.py             Gộp hai nguồn, NMS, lọc kích thước và tỷ lệ khung
  │
  ▼
Đặc trưng HOG       src/features.py        9 hướng, cell 8×8, block 2×2 (1.764 chiều)
  │
  ▼
Phân loại           src/classifier.py      SVM tuyến tính (biển / nền) → SVM RBF (52 lớp + nền)
  │
  ▼
Bounding box + lớp biển báo                src/pipeline.py ghép toàn bộ các bước
```

## 3. Cấu trúc thư mục

```
.
├── config.yaml                    <- tham số pipeline, mỗi bước một mục
├── predict.py                     <- nhận diện bằng dòng lệnh
├── train.py                       <- huấn luyện SVM hai tầng từ ảnh và nhãn YOLO
├── evaluate.py                    <- mAP@0.5 trên ảnh, so sánh với YOLOv8
├── app.py                         <- web demo Gradio
│
├── src/
│   ├── config.py                  #  đọc / ghi config.yaml, dựng tham số pipeline
│   ├── data.py                    #  liệt kê ảnh, đọc nhãn YOLO, chia tập, gán nhãn ROI
│   ├── preprocessing.py           #  Median Blur + Dynamic CLAHE
│   ├── segmentation.py            #  mask màu HSV
│   ├── candidates.py              #  vùng ứng viên HSV / MSER / Canny-Hull + NMS
│   ├── shapes.py                  #  Hough Circle, tam giác, chữ nhật
│   ├── roi.py                     #  crop / warp ROI, merge_candidates, apply_nms
│   ├── features.py                #  HOG
│   ├── classifier.py              #  train / tune / đánh giá / lưu SVM
│   ├── pipeline.py                #  ghép các bước thành pipeline end-to-end
│   ├── boxes.py                   #  IoU, chuyển định dạng box, ghép box
│   ├── metrics.py                 #  recall vùng ứng viên, mAP@0.5
│   └── visualize.py               #  vẽ box, hình dạng, kết quả nhận diện
│
├── notebooks/
│   ├── 00_dataset_exploration.ipynb
│   ├── 01_preprocessing.ipynb
│   ├── 02_candidate_detection.ipynb
│   ├── 03_shape_verification.ipynb
│   ├── 04_roi_extraction.ipynb
│   ├── 05_hog_features.ipynb
│   ├── 06_svm_classifier.ipynb
│   ├── 07_yolov8_baseline.ipynb   <- fine-tune YOLOv8n trên Colab / Kaggle
│   └── 08_pipeline_demo.ipynb     <- demo end-to-end và đo thời gian
│
├── tests/                         <- unit test (pytest)
├── data/raw/                      <- 5 ảnh mẫu, nhãn, tên lớp, danh sách chia tập
└── outputs/models/                <- đặt model tải về ở đây
```

`data/processed/` (ảnh đã tiền xử lý, box JSON, ROI, đặc trưng HOG) không có trong repo và được sinh lại khi chạy các notebook theo thứ tự ở mục 5.

## 4. Cài đặt

Yêu cầu Python ≥ 3.10.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
pytest                          # kiểm tra cài đặt
```

## 5. Huấn luyện lại

**Cách nhanh:** đặt toàn bộ ảnh vào `data/raw/images/` và nhãn vào `data/raw/labels/`, rồi chạy `python train.py --workers 8`. Script dùng đúng pipeline lúc suy luận để sinh ROI, gán nhãn theo ground truth, tăng cường dữ liệu cho các ROI biển báo (xoay, phối cảnh, lệch khung, độ sáng), trích HOG và huấn luyện hai tầng SVM. Thêm `--cache data/processed/features.npz` để lưu đặc trưng và bỏ qua bước trích xuất ở lần chạy sau.

**Khảo sát lại tham số:** chạy các notebook theo thứ tự. Mỗi notebook đọc output của notebook trước trong `data/processed/` và ghi tham số đã chọn vào mục tương ứng của `config.yaml`. Lưu ý: một số giá trị hiện tại trong `config.yaml` (kích thước vùng tối thiểu, ngưỡng NMS, ngưỡng tin cậy) được chọn lại bằng `train.py` sau khi khảo sát, nên chạy lại notebook 02, 04 hoặc 06 có thể ghi đè chúng.

| Notebook | Đầu vào | Đầu ra chính | Mục config |
|---|---|---|---|
| `00_dataset_exploration` | `data/raw/images` | thống kê, danh sách ảnh trùng | `dataset` |
| `01_preprocessing` | `data/raw/images` | `data/processed/preprocessed/images` | `preprocessing` |
| `02_candidate_detection` | output 01 | `data/processed/candidates/boxes/*.json` | `color_mask`, `candidates` |
| `03_shape_verification` | output 01 | `data/processed/shapes/merged/*.json` | `shapes` |
| `04_roi_extraction` | output 02 và 03 | `data/processed/rois/images`, `rois/meta/roi_manifest.json` | `roi` |
| `05_hog_features` | output 04 | `data/processed/hog_features/X_*.npy`, `y_*.npy` | `hog` |
| `06_svm_classifier` | output 05 | `outputs/models/svm_*.joblib`, `outputs/metrics.json` | `classifier` |
| `08_pipeline_demo` | model ở bước 6 hoặc model tải về | demo, thời gian xử lý | |

Mỗi notebook tự xác định thư mục gốc của dự án khi chạy từ `notebooks/`, không cần sửa đường dẫn.
