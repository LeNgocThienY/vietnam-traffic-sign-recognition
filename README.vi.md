<div align="center">

# 🚦 Nhận diện biển báo giao thông Việt Nam

Phát hiện và phân loại 52 loại biển báo giao thông Việt Nam bằng Computer Vision cổ điển (không dùng deep learning)

**[English](README.md) · Tiếng Việt**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM-F7931E?logo=scikitlearn&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

<img src="docs/images/demo_1.png" alt="Kết quả nhận diện" width="100%">

</div>

## Giới thiệu

Với một ảnh đường phố đầu vào, hệ thống xác định vị trí các biển báo, vẽ khung bao và gọi tên biển bằng tiếng Việt. Toàn bộ pipeline được xây dựng bằng xử lý ảnh và học máy cổ điển: phát hiện theo màu sắc, vùng và biên, kiểm tra hình dạng, đặc trưng HOG và SVM 2 tầng.

- **Dữ liệu:** VNST (Kaggle), 3.216 ảnh, 52 lớp biển báo
- **Công nghệ:** Python, OpenCV, scikit-image, scikit-learn

## Pipeline

```mermaid
flowchart LR
    A[Ảnh] --> B[Tiền xử lý<br/>Median + CLAHE]
    B --> C[Vùng ứng viên<br/>HSV · MSER · Canny + NMS]
    B --> D[Kiểm tra hình dạng<br/>Hough · đa giác]
    C & D --> E[ROI 64×64]
    E --> F[Đặc trưng HOG]
    F --> G[SVM 1<br/>biển báo / nền]
    G --> H[SVM 2<br/>52 lớp]
```

1. **Tiền xử lý:** lọc median và CLAHE thích ứng theo độ tương phản.
2. **Phát hiện vùng ứng viên:** ngưỡng màu HSV, MSER và Canny + convex hull, hợp nhất bằng NMS.
3. **Kiểm tra hình dạng:** Hough circle cho biển tròn, xấp xỉ đa giác cho biển tam giác và chữ nhật.
4. **Trích xuất ROI:** gộp ứng viên, lọc theo kích thước và tỷ lệ khung, resize về 64×64.
5. **Đặc trưng:** HOG (9 hướng, cell 8×8, block 2×2).
6. **Phân loại:** SVM nhị phân loại bỏ vùng nền, sau đó SVM đa lớp xác định loại biển.

## Kết quả

Tập validation: 517 ảnh, chia theo ảnh gốc.

| Tầng | Accuracy | Macro F1 |
|---|:---:|:---:|
| Biển báo / nền | 0,968 | 0,955 |
| Loại biển (52 lớp) | 0,891 | 0,802 |
| End-to-end | 0,952 | 0,753 |

<img src="docs/images/demo_2.png" alt="Kết quả nhận diện" width="100%">
<img src="docs/images/demo_3.png" alt="Kết quả nhận diện" width="100%">

## Cài đặt và chạy

```bash
git clone https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition.git
cd vietnam-traffic-sign-recognition
pip install -r requirements.txt
```

Tải `svm_binary.joblib` và `svm_multiclass.joblib` từ [Releases](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/latest) (hoặc [Google Drive](https://drive.google.com/drive/folders/1M7t15tlBiaW2yPIPrH99wrzfbEpIRdEZ)) vào `outputs/models/`, sau đó chạy:

```bash
python predict.py --image duong/dan/anh.jpg
```

Kết quả được lưu vào `outputs/predictions/`. Để huấn luyện lại, đặt bộ dữ liệu VNST vào `data/raw/` và chạy lần lượt các notebook `00` → `06` (xem [docs/HUONG_DAN_CHAY.md](docs/HUONG_DAN_CHAY.md)).

## Cấu trúc thư mục

```
├── predict.py        # chạy nhận diện bằng dòng lệnh
├── config.yaml       # tham số pipeline
├── src/              # tiền xử lý, phát hiện, đặc trưng, phân loại, pipeline
├── notebooks/        # mỗi bước một notebook + demo end-to-end
├── data/raw/         # ảnh mẫu, nhãn và tên lớp
└── docs/             # hướng dẫn và hình ảnh
```

## Tài liệu tham khảo

- VNST – bộ dữ liệu biển báo giao thông Việt Nam, Kaggle.
- Vieira, L. (2024). *Comparing Performance of Preprocessing Techniques for Traffic Sign Recognition Using a HOG-SVM.*
- Dalal, N. & Triggs, B. (2005). *Histograms of Oriented Gradients for Human Detection.* CVPR.

## Giấy phép

[MIT](LICENSE). Bộ dữ liệu không thuộc phạm vi giấy phép này.

## Tác giả

**Lê Ngọc Thiên Ý** · [GitHub](https://github.com/LeNgocThienY)
