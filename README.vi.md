<div align="center">

# 🚦 Nhận diện biển báo giao thông Việt Nam

### Phát hiện và phân loại 52 loại biển báo giao thông Việt Nam bằng Computer Vision cổ điển, không dùng deep learning

**[English](README.md) · Tiếng Việt**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM-F7931E?logo=scikitlearn&logoColor=white)
![scikit-image](https://img.shields.io/badge/scikit--image-HOG-3E7BB6)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)
![No Deep Learning](https://img.shields.io/badge/Deep%20Learning-none-lightgrey)
![License: MIT](https://img.shields.io/badge/License-MIT-green)
![Personal project](https://img.shields.io/badge/D%E1%BB%B1%20%C3%A1n%20c%C3%A1%20nh%C3%A2n-solo-blueviolet)

<img src="docs/images/demo_1.png" alt="Phát hiện và gọi tên hai biển cấm" width="100%">

<sub>Ảnh sau tiền xử lý · mask màu HSV · kết quả cuối kèm tên biển báo tiếng Việt và độ tin cậy</sub>

**[Tổng quan](#-tổng-quan) · [Tôi đã làm gì](#-tôi-đã-làm-gì) · [Pipeline](#-pipeline) · [Kết quả](#-kết-quả) · [Từng bước](#-từng-bước-xử-lý) · [Quyết định thiết kế](#-các-quyết-định-thiết-kế-chính) · [Chạy thử](#-chạy-thử) · [Cấu trúc](#-cấu-trúc-thư-mục) · [Tài liệu tham khảo](#-tài-liệu-tham-khảo)**

</div>

---

## 📌 Tổng quan

Đây là dự án cá nhân, trong đó tôi tự thiết kế và xây dựng toàn bộ một **hệ thống phát hiện và nhận diện biển báo giao thông** cho đường phố Việt Nam, chỉ dùng xử lý ảnh và học máy cổ điển.

Ảnh đường phố Việt Nam là bài toán khó: biển báo nhỏ, bạc màu, bị cây che khuất, hoặc nhiều biển gắn chung một cột. Tôi chủ động không dùng deep learning để hiểu rõ từng bước của một pipeline thị giác máy tính từ mức pixel, và để mọi quyết định đều giải thích được, có số liệu đo đạc đi kèm.

Với một ảnh đường phố đầu vào, hệ thống tìm tất cả biển báo, vẽ khung bao và gọi tên biển bằng tiếng Việt (ví dụ *"Cấm xe tải"*, *"Đường người đi bộ cắt ngang"*).

| | |
|---|---|
| **Bài toán** | Phát hiện đối tượng + phân loại 52 lớp |
| **Dữ liệu** | Bộ VNST (Kaggle): 3.216 ảnh đường phố → 2.532 ảnh sau khi lọc trùng; 19.359 ROI được trích xuất |
| **Phương pháp** | Bộ phát hiện theo màu / vùng / biên → kiểm tra hình dạng → HOG → SVM 2 tầng |
| **Kết quả nổi bật** | Biển/nền đạt **96,8%** accuracy · loại biển đạt **89,1%** accuracy · end-to-end đạt **95,2%** accuracy |
| **Công nghệ** | Python, OpenCV, scikit-image, scikit-learn, NumPy, pandas, Matplotlib, ImageHash |

## 🛠 Tôi đã làm gì

Tôi tự làm toàn bộ dự án, từ dữ liệu thô tới một công cụ chạy được:

- **Phân tích và làm sạch dữ liệu:** khảo sát 3.216 ảnh (cụm độ phân giải, hướng ảnh, độ sáng), loại 684 ảnh gần trùng bằng perceptual hashing.
- **Pipeline phát hiện:** cài đặt và tinh chỉnh 5 bộ phát hiện (HSV, MSER, Canny + convex hull, Hough circle, xấp xỉ đa giác) cùng logic NMS để hợp nhất chúng.
- **Khung đánh giá:** viết hàm ghép cặp theo IoU để tính recall/precision, dùng nó để chọn mọi tham số bằng khảo sát có số liệu thay vì đoán.
- **Xây dựng tập huấn luyện:** trích xuất và tự gán nhãn 19.359 ROI theo ground truth, cân bằng mẫu nền, chia train/val theo ảnh gốc để tránh rò rỉ dữ liệu.
- **Bộ phân loại:** khảo sát tham số HOG, SVM 2 tầng có cross-validation, và quét đồng thời hai ngưỡng confidence để tối ưu kết quả end-to-end.
- **Kỹ thuật phần mềm:** đóng gói code thành package `src/`, dùng một file `config.yaml` duy nhất làm nguồn tham số, và viết công cụ dòng lệnh `predict.py` để chạy nhận diện.

## 🧭 Pipeline

```mermaid
flowchart LR
    A[Ảnh đường phố] --> B["1 · Tiền xử lý<br/>Median 3×3 + Dynamic CLAHE"]
    B --> C1["Màu HSV<br/>đỏ · xanh · vàng"]
    B --> C2["Vùng MSER<br/>delta = 5"]
    B --> C3["Canny 50/150<br/>+ convex hull"]
    C1 & C2 & C3 --> D["2 · Hợp nhất + NMS<br/>box ứng viên"]
    B --> E["3 · Kiểm tra hình dạng<br/>Hough circle · xấp xỉ đa giác"]
    D & E --> F["4 · Trích xuất ROI<br/>gộp · NMS · lọc · 64×64"]
    F --> G["5 · Đặc trưng HOG<br/>1.764 chiều"]
    G --> H{"6 · SVM #1<br/>biển báo hay nền?"}
    H -- nền --> X[loại bỏ]
    H -- biển báo --> I["SVM #2<br/>52 loại biển"]
    I --> J[Khung + tên biển báo]
```

## 📊 Kết quả

Đánh giá trên tập validation gồm **517 ảnh (3.901 ROI)** không dùng khi huấn luyện. Tập được chia **theo ảnh gốc**, nên không có vùng cắt nào từ ảnh validation xuất hiện lúc train.

| Tầng | Accuracy | Macro F1 |
|---|:---:|:---:|
| **SVM #1** · biển báo / nền | **0,968** | **0,955** |
| **SVM #2** · phân loại 52 loại biển | **0,891** | **0,802** |
| **End-to-end** · SVM #1 → SVM #2 kèm ngưỡng confidence | **0,952** | **0,753** |

**Recall của bước phát hiện ứng viên** (IoU ≥ 0,3, trên 100 ảnh mẫu): bộ phát hiện đơn lẻ tốt nhất (MSER) đạt 0,63; gộp cả ba bộ bằng NMS nâng recall lên **0,78**; thêm ứng viên theo hình dạng nâng tiếp lên **0,82**.

**Tốc độ:** trung vị **2,35 giây/ảnh** trên CPU, đo trên 32 ảnh lấy từ internet chưa từng thấy.

<details>
<summary><b>Ma trận nhầm lẫn của SVM 52 lớp</b></summary>
<br>
<img src="docs/images/06_confusion_matrix.png" alt="Ma trận nhầm lẫn" width="80%">
</details>

### Thêm kết quả nhận diện

<img src="docs/images/demo_2.png" alt="Biển cấm xe tải" width="100%">
<img src="docs/images/demo_3.png" alt="Nhiều biển báo trên đường đông xe" width="100%">

## 🔍 Từng bước xử lý

<details open>
<summary><b>1 · Tiền xử lý: Median blur + Dynamic CLAHE</b></summary>
<br>

Bộ lọc median 3×3 khử nhiễu cảm biến và nhiễu nén nhưng vẫn giữ sắc nét viền đỏ/trắng của biển báo, thứ mà các bước sau cần. Sau đó CLAHE cân bằng tương phản trên kênh L của không gian LAB, với `clipLimit` được chọn **riêng cho từng ảnh** theo độ phân tán độ sáng (std < 50 → 4,0; 50–100 → 2,0; ≥ 100 → 1,0).

<img src="docs/images/01_preprocessing.png" alt="Trước và sau tiền xử lý" width="100%">
<img src="docs/images/01_clahe_histogram.png" alt="Histogram kênh L trước và sau CLAHE" width="70%">
</details>

<details>
<summary><b>2 · Box ứng viên: HSV + MSER + Canny/convex hull, hợp nhất bằng NMS</b></summary>
<br>

Ba bộ phát hiện độc lập tìm biển báo theo ba cách khác nhau: **màu sắc** (ngưỡng HSV cho đỏ, xanh, vàng), **vùng ổn định** (MSER) và **biên khép kín** (Canny + dilate + convex hull). Mỗi bộ bắt được những biển mà bộ khác bỏ sót, nên box của cả ba được gộp lại và khử trùng bằng Non-Maximum Suppression. Mọi ngưỡng đều được chọn qua khảo sát recall/precision.

<img src="docs/images/02_candidate_boxes.png" alt="Box từ từng bộ phát hiện và kết quả gộp" width="100%">
</details>

<details>
<summary><b>3 · Kiểm tra hình dạng: Hough circle và xấp xỉ đa giác</b></summary>
<br>

Biển báo Việt Nam có hình dạng gắn với ý nghĩa: **tròn** cho biển cấm (P.*) và biển hiệu lệnh (R.*), **tam giác** cho biển cảnh báo (W.*), **chữ nhật** cho biển chỉ dẫn và biển phụ (I.*, S.*). Hough Circle Transform và `approxPolyDP`, kèm bộ lọc góc, tỷ lệ cạnh và độ lấp đầy, bổ sung những ứng viên mà riêng màu sắc bỏ sót, chẳng hạn biển nền trắng hoặc đen.
</details>

<details>
<summary><b>4 · Trích xuất và gán nhãn ROI</b></summary>
<br>

Ứng viên từ bước 2 và 3 được gộp lại, lọc theo kích thước (≥ 12 px) và tỷ lệ khung (0,4–1,9), cắt từ ảnh đã tiền xử lý rồi resize về 64×64. Một ROI được gán nhãn là biển báo khi IoU với một box ground truth ≥ 0,5. Kết quả gồm 4.733 mẫu biển báo và 14.626 mẫu nền.
</details>

<details>
<summary><b>5 · Đặc trưng HOG</b></summary>
<br>

Histogram of Oriented Gradients mô tả mỗi ROI bằng hướng của các cạnh, nên nắm được cả hình dạng viền ngoài lẫn ký hiệu bên trong. Tham số (9 hướng, cell 8×8 pixel, block 2×2 cell) được chọn bằng cách so sánh các phương án cả bằng mắt lẫn bằng điểm số.

<img src="docs/images/05_hog_positive.png" alt="HOG của biển báo" width="48%"> <img src="docs/images/05_hog_negative.png" alt="HOG của nền" width="48%">
</details>

<details>
<summary><b>6 · Bộ phân loại SVM 2 tầng</b></summary>
<br>

**SVM #1** (RBF, C = 5, cân bằng trọng số lớp) quyết định ROI có phải biển báo hay không. **SVM #2** (RBF, C = 5) chỉ học trên các biển báo thật và gọi tên một trong 52 lớp. Hai ngưỡng confidence (0,5 và 0,3) được tinh chỉnh đồng thời trên tập validation để F1 end-to-end cao nhất.
</details>

## 💡 Các quyết định thiết kế chính

Những lựa chọn tôi đã đưa ra, và bằng chứng đằng sau:

- **Ưu tiên recall trước, precision sau.** Biển báo bị bỏ sót ở bước tìm ứng viên thì không bao giờ lấy lại được, nên tôi tinh chỉnh bước phát hiện theo recall và để SVM lo việc loại bỏ dương tính giả.
- **Nhiều bộ phát hiện yếu tốt hơn một bộ mạnh.** Gộp HSV, MSER và biên nâng recall từ 0,63 lên 0,78 so với phương pháp đơn lẻ tốt nhất.
- **Perceptual hashing để làm sạch dữ liệu.** Tôi loại 684 ảnh gần trùng bằng pHash. Khác với MD5, pHash vẫn nhận ra ảnh trùng dù đã bị resize hoặc nén lại.
- **Không rò rỉ dữ liệu.** Tôi chia train và validation theo ảnh gốc, không theo từng vùng cắt.
- **Hai tầng thay vì một mô hình 53 lớp.** Số mẫu nền nhiều gấp khoảng 3 lần số mẫu biển báo. Tách câu hỏi "có phải biển báo không?" khỏi "là biển gì?" giúp mô hình đa lớp tập trung vào khác biệt nhỏ giữa các biển.
- **Một nguồn tham số duy nhất.** Mọi giá trị đã tinh chỉnh được notebook lưu vào `config.yaml` và pipeline end-to-end đọc lại từ đó.

## 🎓 Tôi học được gì

- Cách chia một bài toán thị giác máy tính thành nhiều bước và đo riêng từng bước, nhờ đó luôn biết lỗi đến từ đâu.
- Trong kiến trúc nối tiếp, recall của tầng đầu là trần cho cả hệ thống. Điều này quyết định cách tôi chỉnh mọi ngưỡng.
- Mất cân bằng lớp và các lớp hiếm làm accuracy trông đẹp hơn thực tế, vì vậy tôi luôn báo cáo kèm macro F1.
- Viết notebook theo phong cách nghiên cứu: giả thuyết, khảo sát tham số, số liệu, kết luận.

## ⚠️ Hạn chế và hướng phát triển

- Khoảng 11% ROI là biển báo thật bị SVM #1 loại nhầm, làm giới hạn recall end-to-end. Có thể cải thiện bằng ngưỡng tầng đầu thấp hơn hoặc hard-negative mining.
- Các lớp hiếm, ít mẫu kéo macro F1 xuống. Hướng tiếp theo là tăng cường dữ liệu hoặc gộp các lớp giống nhau về hình ảnh.
- Chạy ba bộ phát hiện cộng kiểm tra hình dạng tốn thời gian. Một bước tìm ứng viên gọn hơn hoặc xử lý song song sẽ đưa hệ thống gần thời gian thực hơn.

## 🚀 Chạy thử

```bash
git clone https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition.git
cd vietnam-traffic-sign-recognition
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**1. Tải model đã huấn luyện**

Tải `svm_binary.joblib` (81 MB) và `svm_multiclass.joblib` (52 MB) từ [bản release mới nhất](https://github.com/LeNgocThienY/vietnam-traffic-sign-recognition/releases/latest) (bản dự phòng: [Google Drive](https://drive.google.com/drive/folders/1M7t15tlBiaW2yPIPrH99wrzfbEpIRdEZ)) rồi đặt vào `outputs/models/`.

**2. Chạy trên ảnh của bạn**

```bash
python predict.py --image duong/dan/anh.jpg               # một ảnh
python predict.py --image duong/dan/thu_muc --lang en     # cả thư mục, tên biển tiếng Anh
```

Với mỗi ảnh, script in ra các biển báo tìm được, lưu một bản ảnh có vẽ khung và ghi toàn bộ kết quả (tên lớp, độ tin cậy, khung bao) vào `outputs/predictions/detections.json`.

**Demo tương tác:** đặt ảnh vào thư mục `test/` rồi chạy `notebooks/run_pipeline.ipynb` để xem từng bước cạnh nhau và đo tốc độ.

**Huấn luyện lại từ đầu:** tải bộ dữ liệu VNST vào `data/raw/images/` và `data/raw/labels/` (định dạng YOLO), sau đó chạy lần lượt các notebook `00` → `06`. Mỗi notebook ghi kết quả vào `data/processed/` và lưu tham số đã chọn vào `config.yaml`. Hướng dẫn chi tiết từng bước có trong [docs/HUONG_DAN_CHAY.md](docs/HUONG_DAN_CHAY.md).

## 🗂 Cấu trúc thư mục

```
.
├── predict.py                 # nhận diện bằng dòng lệnh trên ảnh hoặc thư mục
├── config.yaml                # toàn bộ tham số đã tinh chỉnh, pipeline đọc từ đây
├── requirements.txt
├── src/
│   ├── preprocessing.py       # 1 · median blur + dynamic CLAHE
│   ├── segmentation.py        # mask HSV
│   ├── task2_union.py         # 2 · box HSV / MSER / Canny-hull + NMS
│   ├── hough_detection.py     # 3 · Hough circle
│   ├── polygon_detection.py   # 3 · tam giác và chữ nhật
│   ├── roi_extraction.py      # 4 · gộp, NMS, cắt ROI
│   ├── feature_extraction.py  # 5 · HOG
│   ├── classifier.py          # 6 · SVM 2 tầng: huấn luyện, đánh giá, dự đoán
│   ├── pipeline.py            # nhận diện end-to-end trên một ảnh
│   └── data_loader.py, utils.py
├── notebooks/
│   ├── 00_dataset_exploration.ipynb
│   ├── 01_task1_preprocessing.ipynb … 06_task6_svm.ipynb
│   └── run_pipeline.ipynb     # demo end-to-end và đo thời gian
├── data/raw/                  # 5 ảnh mẫu + nhãn, tên 52 lớp (Anh/Việt), danh sách chia tập
├── docs/                      # hướng dẫn tiếng Việt và ảnh minh hoạ cho README
└── outputs/models/            # đặt các file model .joblib vào đây
```

Mỗi notebook trình bày một bước: mục tiêu, khảo sát tham số kèm bảng và hình, và phần kết luận giải thích lựa chọn.

## 📚 Tài liệu tham khảo

- **Dữ liệu:** VNST, bộ dữ liệu biển báo giao thông Việt Nam trên Kaggle. Repo chỉ kèm 5 ảnh mẫu; vui lòng tải bộ dữ liệu đầy đủ từ nguồn gốc và tuân theo giấy phép của bộ dữ liệu.
- **Dynamic CLAHE:** Vieira, L. (2024). *Comparing Performance of Preprocessing Techniques for Traffic Sign Recognition Using a HOG-SVM*, mục 3.5.
- **HOG:** Dalal, N. & Triggs, B. (2005). *Histograms of Oriented Gradients for Human Detection*. CVPR.

## 📄 Giấy phép

Mã nguồn được phát hành theo [giấy phép MIT](LICENSE). Bộ dữ liệu không thuộc phạm vi giấy phép này.

## 👤 Tác giả

**Lê Ngọc Thiên Ý**

[![GitHub](https://img.shields.io/badge/GitHub-LeNgocThienY-181717?logo=github)](https://github.com/LeNgocThienY)
