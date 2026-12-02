# Nhận diện biển báo giao thông Việt Nam bằng Computer Vision cổ điển

## 1. Cách chạy nhanh nhất — chỉ xem demo, không khảo sát lại tham số

`config.yaml` trong repo đã chứa đầy đủ tham số của cả 6 Task (kết quả sau khi khảo sát/tuning). `run_pipeline.ipynb` đọc trực tiếp file này qua `src/pipeline.py::load_pipeline_config()` để chạy lại Task 1–6 (candidate box, shape verification, ROI, HOG) trên ảnh mới bằng đúng tham số đã chốt, không cần tự khảo sát lại từ đầu.

Vì `outputs/models/*.joblib` có dung lượng lớn (81 MB và 52 MB) nên không nằm trong repo. Model đã train sẵn (Task 6) được đăng ở mục Releases:

> **Tải model:** https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/latest (bản dự phòng: https://drive.google.com/drive/folders/1M7t15tlBiaW2yPIPrH99wrzfbEpIRdEZ)

Các bước để chạy demo end-to-end:

1. Tải 2 file `svm_binary.joblib` và `svm_multiclass.joblib` từ link ở trên, đặt vào thư mục `outputs/models/`.
2. Chạy bằng dòng lệnh: `python predict.py --image duong/dan/anh.jpg` (hoặc truyền cả một thư mục ảnh). Ảnh kết quả và file `detections.json` được lưu vào `outputs/predictions/`.
3. Hoặc chạy notebook: đặt vài ảnh vào thư mục `test/`, mở `notebooks/run_pipeline.ipynb` và chạy toàn bộ. Notebook này nạp 2 model cùng tham số trong `config.yaml`, hiển thị kết quả từng bước, in bounding box, lớp biển báo và thời gian xử lý trung bình.

Nếu muốn chạy lại toàn bộ pipeline từ đầu, tự khảo sát tham số và train lại model thay vì dùng model có sẵn, xem mục 5.

## 2. Kiến trúc pipeline

```
Ảnh gốc
  │
  ▼
Task 1 — Tiền xử lý (Median Blur 3×3 + Dynamic CLAHE trên kênh L/LAB)
  │
  ▼
Task 2 — Candidate box: HSV threshold + MSER + Canny/Convex Hull → NMS hợp nhất
  │
  ▼
Task 3 — Shape verification: Hough Circle (biển tròn P.*/R.*) +
         Polygon Approx (tam giác W.*, chữ nhật I.*/S.*)
  │
  ▼
Task 4 — ROI extraction: hợp nhất Task 2 + Task 3, NMS, lọc kích thước/tỷ lệ khung,
         gán nhãn theo GT, chia train/val theo ảnh gốc
  │
  ▼
Task 5 — Trích xuất đặc trưng HOG (orientations=9, pixels_per_cell=8×8, cells_per_block=2×2)
  │
  ▼
Task 6 — SVM 2 tầng: Tầng 1 nhị phân (biển/nền) -> Tầng 2 đa lớp (52 lớp biển báo)
  │
  ▼
Kết quả: bounding box + lớp biển báo
```

## 3. Cấu trúc thư mục

```
.
├── README.md
├── predict.py                     <- chạy nhận diện bằng dòng lệnh
├── requirements.txt
├── config.yaml
│
├── src/                           <- module xử lý (import từ notebook)
│   ├── data_loader.py             #  đọc config, liệt kê ảnh/nhãn
│   ├── preprocessing.py           #  Task 1: Median Blur + Dynamic CLAHE
│   ├── segmentation.py            #  HSV mask (dùng trong Task 2 + debug overlay)
│   ├── task2_union.py             #  Task 2: HSV/MSER/Canny-Hull boxes + NMS union
│   ├── hough_detection.py         #  Task 3: Hough Circle
│   ├── polygon_detection.py       #  Task 3: Polygon Approx (tam giác/chữ nhật)
│   ├── roi_extraction.py          #  Task 4: crop ROI, merge_candidates, apply_nms
│   ├── feature_extraction.py      #  Task 5: HOG
│   ├── classifier.py              #  Task 6: train/evaluate/predict SVM 2 tầng
│   ├── pipeline.py                #  Ghép toàn bộ Task 1->6 thành 1 hàm end-to-end
│   └── utils.py                   #  IoU, đọc GT box, evaluate_boxes, vẽ ảnh
│
├── notebooks/
│   ├── 00_dataset_exploration.ipynb
│   ├── 01_task1_preprocessing.ipynb
│   ├── 02_task2_candidate_boxes.ipynb
│   ├── 03_task3_shape_verification.ipynb
│   ├── 04_task4_roi.ipynb
│   ├── 05_task5_hog.ipynb
│   ├── 06_task6_svm.ipynb
│   └── run_pipeline.ipynb         <- demo end-to-end + đo thời gian xử lý
│
├── data/
│   ├── raw/
│   │   ├── images/, labels/       <- TẬP MẪU
│   │   ├── classes.txt, classes_vie.txt
│   │   └── split_dataset/train_files.txt, test_files.txt
│   └── interim/
│       └── qualitative_check_images.json   <- 5 ảnh mẫu cố định dùng xuyên suốt các Task
│
├── outputs/
│   ├── models/svm_binary.joblib, svm_multiclass.joblib   <- KHÔNG có sẵn, xem mục 1
│   └── figures/                                          <- ảnh minh hoạ đã xuất
│
└── test/                          <- ảnh demo cho run_pipeline.ipynb
```

`data/processed/` (output trung gian: ảnh Task 1, box JSON Task 2/3, ROI crop Task 4, đặc trưng HOG Task 5) **không có sẵn trong repo** — sẽ tự sinh lại khi chạy các notebook theo đúng thứ tự ở mục 5.

## 4. Cài đặt môi trường

Yêu cầu Python ≥ 3.10.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## 5. Chạy lại toàn bộ pipeline từ đầu (kể cả train lại model)

Chạy **tuần tự** theo đúng thứ tự dưới đây (mỗi notebook đọc output do notebook
trước ghi ra `data/processed/` và cập nhật `config.yaml`):

**0. `00_dataset_exploration.ipynb`**
- Input: `data/raw/images`
- Output chính: Thống kê dataset, danh sách ảnh lỗi/trùng

**1. `01_task1_preprocessing.ipynb`**
- Input: `data/raw/images`
- Output chính: `data/processed/task1_preprocessing/images`

**2. `02_task2_candidate_boxes.ipynb`**
- Input: Task 1 output
- Output chính: `data/processed/task2_union_boxes/boxes/*.json`

**3. `03_task3_shape_verification.ipynb`**
- Input: Task 1 output
- Output chính: `data/processed/task3_shape/merged/*.json`

**4. `04_task4_roi.ipynb`**
- Input: Task 2 + Task 3 output
- Output chính: `data/processed/task4_roi/images` và `data/processed/task4_roi/meta/roi_manifest.json`

**5. `05_task5_hog.ipynb`**
- Input: Task 4 output
- Output chính: `data/processed/task5_hog/X_train.npy`, `y_train.npy`, `X_val.npy`, `y_val.npy`

**6. `06_task6_svm.ipynb`**
- Input: Task 5 output
- Output chính: `outputs/models/svm_binary.joblib`, `outputs/models/svm_multiclass.joblib`
  (bước này tự train lại model, không cần tải model có sẵn nữa)

**7. `run_pipeline.ipynb`**
- Input: model vừa train ở bước 6 (hoặc model tải về theo mục 1)
- Output chính: Demo end-to-end, thời gian xử lý trung bình

Mỗi notebook tự phát hiện `PROJECT_ROOT` (đứng từ thư mục `notebooks/` chạy lên 1
cấp), không cần sửa đường dẫn thủ công.

## 6. Cấu hình (`config.yaml`)

Toàn bộ tham số đã khảo sát và chốt qua các Task được lưu tập trung tại `config.yaml` (Task 1: median kernel, CLAHE; Task 2: HSV set, MSER delta, Canny threshold, NMS IoU; Task 3: Hough param1/param2, polygon eps/tolerance; Task 4: NMS threshold, kích thước ROI tối thiểu; Task 5: HOG params; Task 6/7: C/gamma SVM, ngưỡng confidence 2 tầng). `src/pipeline.py::load_pipeline_config()` đọc trực tiếp từ file này — không có tham số quan trọng nào hard-code rời rạc trong code.

## 7. Model đã train sẵn

- `svm_binary.joblib` — Tầng 1: SVM nhị phân (biển báo / nền).
- `svm_multiclass.joblib` — Tầng 2: SVM đa lớp (52 lớp biển báo).

Cả 2 file được đăng ở mục Releases của repo (xem link ở mục 1) do dung lượng lớn, không nằm trong thư mục `outputs/models/` của repo. Sau khi tải về và đặt đúng vị trí `outputs/models/`, nạp bằng `src.classifier.load_model(path)`, dùng trực tiếp trong `predict.py` hoặc `run_pipeline.ipynb` mà không cần train lại.