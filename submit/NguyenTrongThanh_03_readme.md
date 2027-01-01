# Nhóm 03 – Ứng dụng theo vết đa đối tượng trong bài toán quản lý giao thông

- **Học phần:** Thị giác máy tính nâng cao (Computer Vision Advance)
- **Lớp:** K68A4 – Khoa Toán – Cơ – Tin học, Trường Đại học Khoa học Tự nhiên (ĐHQGHN)
- **Giảng viên hướng dẫn:** TS. Cao Văn Chung
- **Tóm tắt:** Nghiên cứu và đối chiếu 3 họ mô hình phát hiện đối tượng (**YOLO11m**, **Faster R-CNN R50-FPN v2**, **RF-DETR Medium**) kết hợp 5 thuật toán theo vết đa đối tượng (**SORT**, **DeepSORT**, **ByteTrack**, **OC-SORT**, **BoT-SORT**) trên VisDrone2019-MOT và dữ liệu camera giao thông thực tế, đồng thời xây dựng ứng dụng desktop giám sát giao thông thời gian thực (`tracking_app`) chạy bằng **ONNX Runtime**.

---

## Danh sách tệp nộp

| Tệp | Nội dung |
|---|---|
| `NguyenTrongThanh_03_report.pdf` | Báo cáo đồ án môn học (PDF), gồm ba chương và hai phụ lục |
| `NguyenTrongThanh_03_presentation.pdf` | Slide trình chiếu (PDF) |
| `NguyenTrongThanh_03_presentation.pptx` | Slide trình chiếu (PowerPoint) |
| `NguyenTrongThanh_03_readme.md` | Tệp hướng dẫn này |
| `NguyenTrongThanh_03_readme.docx` | Bản Word của tệp hướng dẫn, trình bày theo mẫu báo cáo phân công |

---

## 1. Thành viên nhóm

| STT | Họ và tên | MSSV | Vai trò | Phần việc phụ trách | Nhận xét |
|---:|---|---|---|---|---|
| 1 | Nguyễn Trọng Thành | 23001934 | Nhóm trưởng | Thu thập, xây dựng tập dữ liệu; thực nghiệm, đánh giá và tinh chỉnh mô hình RF-DETR; thực hiện báo cáo và slide. | Hoàn thành đầy đủ công việc được giao — **Tốt**. |
| 2 | Đinh Bá Thi | 23001942 | Thành viên | Xây dựng tập dữ liệu; thực nghiệm, đánh giá mô hình YOLO11; thực hiện báo cáo. | Chưa hoàn thành đầy đủ công việc được giao, thiếu tính chủ động trong công việc — **Khá**. |
| 3 | Đinh Quang Tiến | 23001943 | Thành viên | Thu thập, xây dựng tập dữ liệu; thực nghiệm, đánh giá và tinh chỉnh mô hình Faster R-CNN; thực hiện báo cáo và slide. | Hoàn thành đầy đủ công việc được giao — **Tốt**. |

---

## 2. Đường dẫn mã nguồn và dữ liệu

| Tài nguyên | Đường dẫn | Ghi chú |
|---|---|---|
| **GitHub Repository (mã nguồn)** | https://github.com/ntrThanh/uav-tracking | Repo công khai, nhánh `main` (gồm mã nguồn nghiên cứu, ứng dụng desktop `tracking_app`, báo cáo LaTeX tại `report/kltn/`) |
| **Bản đóng gói ứng dụng (Windows, Linux)** | https://github.com/ntrThanh/uav-tracking/releases/tag/app-v1.1.0 | Phiên bản 1.1.0, tự cập nhật khi có bản mới — giải nén và chạy ngay, không cần cài Python (xem mục 5) |
| **Hugging Face Dataset (tập CCTV thực tế)** | https://huggingface.co/datasets/ntrThanh05/clips-tests-annotations | Công khai — 202 chuỗi video (~10 FPS, 18.472 ảnh, 132.731 box, 5.740 track), nhãn sinh tự động, định dạng YOLO + MOTChallenge |
| **Hugging Face Dataset (tập biển số xe)** | https://huggingface.co/datasets/ntrThanh05/vietnamese-license-plate-ocr-244 | Cần gửi yêu cầu truy cập — 244 ảnh biển số Việt Nam đã cắt kèm nhãn Pascal VOC, dùng để đánh giá bước đọc biển số (xem mục 3.3) |
| **Kaggle Dataset (huấn luyện mô hình tìm biển số)** | https://www.kaggle.com/datasets/tanhphp/vietnamese-license-plates<br>https://www.kaggle.com/datasets/topkek69/vietnamese-license-plates-detection | Công khai — hai bộ ảnh biển số Việt Nam có nhãn hộp bao, dùng để huấn luyện mô hình tìm biển số `plate_yolo11s` (xem mục 3.4) |
| **VisDrone2019 Dataset (chính thức)** | https://github.com/VisDrone/VisDrone-Dataset | VisDrone2019-DET (huấn luyện detector) và VisDrone2019-MOT (đánh giá tracking) |
| **Video CCTV gốc (Kaggle)** | https://www.kaggle.com/datasets/tiendq/clips-tests | 200 clip giao thông đường phố Việt Nam (1920×1080 @ 30 FPS) |

> **Lưu ý:** Dữ liệu gốc, trọng số `.pt`/`.pth`/`.onnx` cỡ lớn và cache trung gian không đưa lên GitHub vì giới hạn dung lượng.

---

## 3. Hướng dẫn tải tập dữ liệu

### 3.1. Tập dữ liệu VisDrone2019 (DET & MOT)

Tải từ trang chính thức: https://github.com/VisDrone/VisDrone-Dataset gồm:
- **VisDrone2019-DET** (`train`, `val`, `test-dev` – Task 1): dùng để huấn luyện 3 detector.
- **VisDrone2019-MOT** (`train`, `val`, `test-dev` – Task 4): dùng để dò ngưỡng tracker và đánh giá theo vết.

Do link Google Drive của VisDrone thường báo *Quota exceeded* khi tải ẩn danh, cách ổn định là dùng `rclone` với tài khoản Google cá nhân:

```bash
rclone backend copyid <remote>: 1-qX2d-P1Xr64ke6nTdlm33om1VxCUTSh ./   # MOT train
rclone backend copyid <remote>: 1rqnKe9IgU_crMaxRoel9_nuUsMEBBVQu ./   # MOT val
rclone backend copyid <remote>: 14z8Acxopj1d86-qhsF1NwS4Bv3KYa4Wu ./   # MOT test-dev
for z in VisDrone2019-*.zip; do unzip -tq "$z" && unzip -q "$z"; done
```

Giải nén toàn bộ vào `data/raw/` theo cấu trúc:

```text
data/raw/
├── VisDrone2019-MOT-train/{sequences,annotations}
├── VisDrone2019-MOT-val/{sequences,annotations}
├── VisDrone2019-MOT-test-dev/{sequences,annotations}
└── VisDrone2019-DET-{train,val,test-dev}/{images,annotations}
```

Chạy bộ công cụ tiền xử lý dùng chung để sinh dữ liệu cho cả 3 detector (COCO, YOLO, RF-DETR) và TrackEval (MOT), sau đó kiểm tra toàn vẹn (phải in `All checks passed`):

```bash
python data/tools/prepare.py all
python data/tools/check.py
```

### 3.2. Tập dữ liệu camera giao thông thực tế trên Hugging Face

Tập dữ liệu `ntrThanh05/clips-tests-annotations` cung cấp **202 chuỗi** (`clip_001`–`clip_200`, `ChoOMon_test2`, `vlc_record_2025_03_07_18h05m41s_rtsp_cahh20_smartddns_tv_37771_cam`) trích xuất ở ~10 FPS kèm cả nhãn **YOLO (5 cột)** và **MOTChallenge (`gt/gt.txt` + `seqinfo.ini`)** cho 5 lớp phương tiện (`0: bicycle`, `1: car`, `2: motorcycle`, `3: bus`, `4: truck`).

**Cách 1 — Clone bằng Git LFS:**

```bash
git lfs install
git clone https://huggingface.co/datasets/ntrThanh05/clips-tests-annotations data/clips-tests-annotations
```

**Cách 2 — Tải bằng Python (`huggingface_hub`):**

```bash
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('ntrThanh05/clips-tests-annotations', repo_type='dataset', local_dir='data/clips-tests-annotations')"
```

Cấu trúc sau khi tải:

```text
data/clips-tests-annotations/
├── sequences/
│   ├── clip_001/
│   │   ├── img1/           # ảnh khung hình 000001.jpg ... 000080.jpg
│   │   ├── labels/         # nhãn YOLO: class_id cx cy w h
│   │   ├── gt/gt.txt       # nhãn MOTChallenge: frame,id,x,y,w,h,1,class_id,1
│   │   └── seqinfo.ini     # thông tin chuỗi (frameRate, seqLength, kích thước)
│   └── ... (202 chuỗi)
├── classes.txt
├── data.yaml
└── inference_stats.json
```

> **Lưu ý:** Nhãn trên Hugging Face là nhãn sinh tự động (YOLO26n + BoT-SORT). Các kết quả trên camera giao thông trong báo cáo dùng bản nhãn đã rà soát thủ công của 200 đoạn video (153.817 box, 3.447 quỹ đạo), được lưu riêng và chưa đưa lên Hugging Face.

### 3.3. Tập dữ liệu biển số xe Việt Nam

Tập dữ liệu `ntrThanh05/vietnamese-license-plate-ocr-244` gồm **244 ảnh biển số đã cắt sẵn** (`.jpg`), mỗi ảnh kèm một tệp nhãn Pascal VOC (`.xml`) cùng tên; chuỗi ký tự của biển nằm ở trường `<object><name>`. Nhóm dùng tập này để đánh giá bước đọc biển số của ứng dụng, không dùng để huấn luyện.

Biển số có thể dùng để nhận ra phương tiện, nên tập dữ liệu đặt ở chế độ **duyệt quyền truy cập**. Các bước tải:

1. Đăng nhập Hugging Face, mở https://huggingface.co/datasets/ntrThanh05/vietnamese-license-plate-ocr-244 và gửi yêu cầu truy cập, ghi rõ mục đích sử dụng.
2. Sau khi được duyệt, tạo access token (quyền đọc) trong phần cài đặt tài khoản, rồi chạy:

```bash
pip install huggingface_hub
hf auth login
hf download ntrThanh05/vietnamese-license-plate-ocr-244 --repo-type dataset --local-dir data/vietnamese-license-plate-ocr-244
```

**Kết quả đọc biển số trên 244 ảnh:**

| Công cụ đọc | Đúng cả biển, không dùng luật | Đúng cả biển, có dùng luật |
|---|---|---|
| PaddleOCR (mặc định) | 129/244 (53%) | 178/244 (73%) |
| fast-plate-ocr XS | 192/244 (79%) | 198/244 (81%) |
| fast-plate-ocr S | 202/244 (83%) | 205/244 (84%) |

Một biển chỉ được tính là đúng khi khớp tất cả ký tự, không xét dấu gạch, dấu chấm và khoảng trắng. PaddleOCR là công cụ mặc định của ứng dụng: ảnh được phóng to 3 lần, dòng chữ được xoay thẳng trước khi đọc, sau đó kết quả được sửa theo luật định dạng biển số Việt Nam. Kết quả đầy đủ của năm công cụ ở mục 3.2.6 của báo cáo.

> **Lưu ý:** Cấu hình PaddleOCR và bộ luật được hoàn thiện trên chính 244 ảnh này, nên các con số trên có thể cao hơn kết quả trên dữ liệu mới.

### 3.4. Dữ liệu huấn luyện mô hình tìm biển số

Mô hình tìm biển số `plate_yolo11s` (YOLO11s, một lớp) do nhóm huấn luyện trên hai bộ dữ liệu công khai trên Kaggle:

| Bộ dữ liệu | Tác giả | Giấy phép | Huấn luyện | Kiểm định | Kiểm thử |
|---|---|---|---|---|---|
| https://www.kaggle.com/datasets/tanhphp/vietnamese-license-plates | Tô Anh Pháp | Apache 2.0 | 1.952 | 229 | 73 |
| https://www.kaggle.com/datasets/topkek69/vietnamese-license-plates-detection | VSFxGriffith | MIT | 4.531 | 489 | 8 |
| Tổng số ảnh (số biển) |  |  | 6.483 (7.961) | 718 (865) | 81 (102) |

Tải và giải nén (khoảng 2,4 GB):

```bash
mkdir -p data/plates && cd data/plates
curl -fL -o tanhphp.zip https://www.kaggle.com/api/v1/datasets/download/tanhphp/vietnamese-license-plates
curl -fL -o topkek69.zip https://www.kaggle.com/api/v1/datasets/download/topkek69/vietnamese-license-plates-detection
python -m zipfile -e tanhphp.zip tanhphp
python -m zipfile -e topkek69.zip topkek69
```

Cách gộp: quy mọi nhãn về một lớp `plate`, bỏ 49 ảnh trùng nhau, giữ riêng phần kiểm thử có sẵn, các ảnh còn lại chia ngẫu nhiên khoảng 90% huấn luyện và 10% kiểm định. Mô hình huấn luyện 60 epoch từ trọng số `yolo11s.pt`, ảnh 640×640, batch 32.

**Kết quả tìm biển số:**

| Tập | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Kiểm định (718 ảnh) | 97,7% | 98,9% | 99,3% | 87,1% |
| Kiểm thử (81 ảnh) | 98,7% | 93,1% | 98,4% | 75,2% |

> **Lưu ý:** Khoảng 7% ảnh kiểm định gần giống ảnh huấn luyện, và cả hai tập cùng nguồn với dữ liệu huấn luyện. Mô hình chưa được đánh giá trên video camera.

---

## 4. Tổ chức thư mục dự án

```text
uav-tracking/
├── run_app.sh                      # Script khởi chạy nhanh ứng dụng desktop tracking_app
├── requirements.txt                # Thư viện tiền xử lý, EDA, phân tích
├── requirements-track.txt          # Thư viện chạy tracking và đánh giá TrackEval
├── data/
│   ├── tools/                      # Tiền xử lý dùng chung: visdrone.py, det_overlap.py, prepare.py, check.py
│   ├── splits/                     # Danh sách ảnh/frame chia tập dùng chung
│   ├── raw/                        # Dữ liệu gốc VisDrone2019 (tự tải, không lên git)
│   └── processed/                  # Dữ liệu đã chuẩn hóa: coco/, yolo/, rfdetr/, mot/
├── src/
│   ├── configs/                    # Cấu hình YAML cho detector và tracker
│   ├── detectors/                  # Lớp bọc thống nhất cho YOLO11m, Faster R-CNN, RF-DETR-M
│   ├── trackers/                   # Cài đặt 5 thuật toán: SORT, DeepSORT, ByteTrack, OC-SORT, BoT-SORT
│   ├── training/                   # Script huấn luyện RF-DETR, Faster R-CNN
│   ├── inference/                  # Cache detection, chạy tracking, trực quan hóa
│   ├── evaluation/                 # Đánh giá detection (pycocotools), tracking (TrackEval), FPS, CCTV bench
│   ├── engine/                     # Inference engine ONNX dạng module tái sử dụng
│   ├── scripts/                    # Kịch bản shell chạy thực nghiệm trên server GPU
│   └── notebooks/                  # Notebook EDA, huấn luyện và so sánh trên Kaggle/Colab
├── tracking_app/                   # Ứng dụng desktop giám sát giao thông (Tkinter + ONNX Runtime)
│   ├── __main__.py, check.py       # Điểm vào ứng dụng và kiểm tra môi trường trước khi chạy
│   ├── bootstrap.py, models.json   # Nối các module và danh mục mô hình ONNX
│   ├── config/, catalog/, i18n/    # Cấu hình mặc định, danh sách mô hình và bản dịch
│   ├── sessions/, storage/         # Chạy phiên đa luồng, lưu trữ SQLite và ảnh minh chứng
│   ├── counting/, speed/           # Đếm xe qua vạch và ước lượng tốc độ
│   ├── rendering/, reporting/      # Vẽ kết quả, bản đồ nhiệt và xuất MP4, Excel, CSV, JSON, MOT
│   ├── export_onnx.py              # Xuất checkpoint YOLO .pt sang .onnx
│   ├── quantize_onnx.py            # Lượng tử hóa và kiểm chứng mô hình ONNX (INT8/W8A16)
│   ├── engine/                     # Runtime ONNX độc lập, đọc nguồn video/RTSP/USB và bộ tracker
│   ├── vehicle/, plate/, ocr/      # Các khối phát hiện xe, phát hiện biển số và đọc biển số (PP-OCRv5, fast-plate-ocr)
│   ├── pipeline/, tracking/        # Ghép nối pipeline suy luận theo từng khung hình
│   ├── native/                     # Phần Rust: đếm xe, thống kê lưu lượng, ghi tệp và mã hóa MP4
│   ├── plugins/                    # Thư mục mở rộng backend tùy chỉnh
│   ├── models/                     # Mô hình ONNX (PP-OCRv5 và fast-plate-ocr kèm sẵn; YOLO .onnx đặt trong vehicle/, plate/)
│   └── ui/                         # Giao diện desktop Tkinter (desktop.py, live_page.py, results_page.py, ...)
├── installer/                      # Đóng gói ứng dụng cho Windows và Linux
├── results/tables/                 # Các bảng kết quả thực nghiệm (CSV)
├── tests/                          # Bộ kiểm thử tự động (engine, tracking_app, OCR, heatmap)
├── docs/                           # Tài liệu kỹ thuật, thiết kế kiến trúc và ôn vấn đáp
├── report/kltn/                    # Báo cáo nộp: mã nguồn LaTeX (main.tex, chuong/, hinh/, compile.sh) và main.pdf
└── submit/                         # Các tệp đóng gói nộp đồ án
```

---

## 5. Cách tải, cài đặt và chạy ứng dụng (`tracking_app`)

Ứng dụng `tracking_app` là phần mềm desktop viết bằng **Python + Tkinter**, suy luận toàn bộ mô hình phát hiện xe, phát hiện biển số và đọc ký tự biển số (PP-OCRv5) trực tiếp bằng **ONNX Runtime** (không cần trình duyệt, không cần cài PaddleOCR SDK).

### Cách 1: Tải bản đóng gói (khuyên dùng)

Bản đóng gói đã có sẵn Python, thư viện và toàn bộ mô hình, không cần cài đặt gì thêm. Tải tại trang phát hành https://github.com/ntrThanh/uav-tracking/releases/tag/app-v1.1.0:

| Hệ điều hành | Tệp tải về | Dung lượng |
|---|---|---|
| Windows 64-bit | https://github.com/ntrThanh/uav-tracking/releases/download/app-v1.1.0/GiamSatGiaoThong-Windows.zip | 255 MB |
| Linux 64-bit (Ubuntu 22.04 trở lên) | https://github.com/ntrThanh/uav-tracking/releases/download/app-v1.1.0/GiamSatGiaoThong-Linux.tar.gz | 285 MB |

- **Windows:** giải nén toàn bộ tệp `.zip`, mở thư mục `GiamSatGiaoThong` rồi bấm đúp vào `GiamSatGiaoThong.exe`. Nếu hiện "Windows protected your PC" (ứng dụng chưa có chữ ký số), bấm **More info**, rồi **Run anyway**.
- **Linux:** giải nén rồi bấm đúp vào `GiamSatGiaoThong`, hoặc chạy các lệnh sau:

```bash
curl -fLO https://github.com/ntrThanh/uav-tracking/releases/download/app-v1.1.0/GiamSatGiaoThong-Linux.tar.gz
tar -xzf GiamSatGiaoThong-Linux.tar.gz
./GiamSatGiaoThong/GiamSatGiaoThong
```

Bản đóng gói lưu kết quả và cài đặt tại `%LOCALAPPDATA%\GiamSatGiaoThong` (Windows) hoặc `~/.local/share/GiamSatGiaoThong` (Linux). Khi có phiên bản mới, góc dưới bên trái ứng dụng hiện nút **Cập nhật lên ...**; bấm nút để tải và khởi động lại bằng bản mới, kết quả và cài đặt được giữ nguyên. Cách sử dụng xem ở mục 6.

### Cách 2: Chạy từ mã nguồn

Dành cho người muốn xem hoặc sửa mã nguồn. Thực hiện lần lượt 4 bước dưới đây.

#### Bước 1: Tải mã nguồn từ GitHub

```bash
git clone https://github.com/ntrThanh/uav-tracking.git
cd uav-tracking
```

#### Bước 2: Tạo môi trường Python và cài đặt thư viện

Yêu cầu **Python 3.10+** có hỗ trợ Tkinter (trên Ubuntu/Debian cài thêm `sudo apt install python3-tk` nếu thiếu):

```bash
python3 -m venv .venv-tracking
source .venv-tracking/bin/activate          # Windows: .venv-tracking\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r tracking_app/requirements.txt
```

Phần đếm xe, biểu đồ lưu lượng và xuất file viết bằng Rust, cần dựng một lần (máy phải có [Rust](https://rustup.rs) và trình biên dịch C++). Nếu bỏ qua, ứng dụng vẫn theo vết xe nhưng không đếm và không xuất file được:

```bash
python -m tracking_app.build_native
```

#### Bước 3: Chuẩn bị mô hình ONNX

- **Mô hình OCR biển số (PP-OCRv5)** đã có sẵn trong repo tại `tracking_app/models/ocr/` (gồm `PP-OCRv5_mobile_det/inference.onnx` và `latin_PP-OCRv5_mobile_rec/inference.onnx`). Repo còn kèm hai mô hình fast-plate-ocr bản S và XS (`fast_plate_s/`, `fast_plate_xs/`), chọn trong phần cài đặt nâng cao.
- **3 mô hình YOLO ONNX** (`yolo11n.onnx`, `best_yolo11m.onnx`, `plate_yolo11s.onnx`) không lưu trên Git do dung lượng lớn mà đăng tại [GitHub Releases `models-v1`](https://github.com/ntrThanh/uav-tracking/releases/tag/models-v1). Tải về bằng các lệnh sau (khoảng 130 MB), chạy từ thư mục gốc của repo; trên Windows PowerShell thay `curl` bằng `curl.exe`:

```bash
curl -fL --create-dirs -o tracking_app/models/vehicle/yolo11n.onnx https://github.com/ntrThanh/uav-tracking/releases/download/models-v1/yolo11n.onnx
curl -fL --create-dirs -o tracking_app/models/vehicle/best_yolo11m.onnx https://github.com/ntrThanh/uav-tracking/releases/download/models-v1/best_yolo11m.onnx
curl -fL --create-dirs -o tracking_app/models/plate/plate_yolo11s.onnx https://github.com/ntrThanh/uav-tracking/releases/download/models-v1/plate_yolo11s.onnx
```

Sau khi tải, các tệp sẽ nằm đúng vị trí khai báo trong `tracking_app/models.json`:
- `tracking_app/models/vehicle/yolo11n.onnx` (mặc định cho camera đường phố)
- `tracking_app/models/vehicle/best_yolo11m.onnx` (tinh chỉnh trên VisDrone cho góc nhìn UAV/drone)
- `tracking_app/models/plate/plate_yolo11s.onnx` (phát hiện vùng biển số xe)

#### Bước 4: Kiểm tra môi trường và khởi chạy ứng dụng

```bash
# Kiểm tra thư viện và mô hình trước khi mở cửa sổ
python -m tracking_app.check

# Khởi chạy bằng script tiện ích (Linux/macOS)
./run_app.sh

# Hoặc chạy trực tiếp bằng Python (Linux/macOS/Windows)
python -m tracking_app
```

**Tùy chọn nâng cao qua biến môi trường:**
- Chọn Python khác: `TRACKING_PYTHON=/path/to/python ./run_app.sh`
- Giới hạn số luồng CPU cho ONNX Runtime: `TRACKING_ORT_THREADS=4 ./run_app.sh`

---

## 6. Hướng dẫn sử dụng ứng dụng (`tracking_app`)

Giao diện có tiếng Việt và tiếng Anh, đổi ở góc dưới bên trái, gồm **3 trang chính**: `Phân tích`, `Kết quả` và `Cài đặt`. Tại mỗi thời điểm hệ thống chạy một phiên; khi chạy từ mã nguồn, cấu hình lưu tại `outputs/tracking_app/settings.json`, lịch sử và quỹ đạo lưu tại `outputs/tracking_app/sessions.sqlite3`, ảnh minh chứng lưu tại `outputs/tracking_app/evidence/<session_id>/`.

### 6.1. Trang `Phân tích`

1. **Chọn nguồn:**
   - **Tệp video:** bấm **1. Chọn video** (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`). Phiên tự kết thúc khi hết video.
   - **Camera IP:** nhập địa chỉ `rtsp://...`.
   - **Camera USB:** nhập số camera (`0`–`32`).
   - Với camera, bật **Ghi hình** nếu muốn xuất video sau khi chạy.
2. **Vẽ vạch đếm (tùy chọn):** bấm **2. Vẽ vạch đếm**, kéo chuột ngang qua đường rồi bấm **Lưu**. Xe được đếm theo hai chiều khi đi qua vạch; camera cần đứng yên.
3. **Đo tốc độ (tùy chọn):**
   - Bấm **Đo tốc độ: Tắt**, nhấp lần lượt 4 góc của một hình chữ nhật trên mặt đường (cạnh `1-2` cắt ngang đường, cạnh `2-3` dọc theo chiều xe chạy), nhập chiều rộng và chiều dài thực tế (mét).
   - Kiểm tra ảnh **Nhìn từ trên** (các vạch làn song song là đạt) rồi bấm **Lưu**.
4. **Chạy:**
   - Bấm **3. Bắt đầu**. Màn hình hiện hộp xe, số xe, biển số, tốc độ, vệt đường đi và số xe đếm được theo từng chiều; xe quá tốc độ được tô đỏ và chụp ảnh.
   - Bấm **Chi tiết** để xem thời gian xử lý của từng bước, bấm **Dừng** để kết thúc sớm.
   - Khi chạy xong, bấm **Xem kết quả**.

### 6.2. Trang `Kết quả`

1. **Lưu lượng:** xem số xe theo chiều, biểu đồ lưu lượng theo thời gian và bảng theo loại xe. Bấm **Sửa vạch đếm** để đếm lại với vạch khác mà không cần chạy lại video.
2. **Danh sách xe:**
   - Nhập vào ô **Tìm biển số** để lọc, hoặc chọn **Chỉ xe quá tốc độ**.
   - Nhấp vào một xe để xem **Đường đi**, ảnh xe, ảnh biển số (giữ lại cả khi không đọc được chữ) và ảnh quá tốc độ.
   - Nếu biển số đọc sai hoặc trống, chỉnh phần đọc biển số trong `Cài đặt`, quay lại chọn xe rồi bấm **Đọc lại biển số**.
3. **Bản đồ nhiệt:**
   - Ba chế độ: **Nơi có xe lâu nhất**, **Nơi nhiều xe qua nhất** và **Nơi xe chậm hoặc dừng**.
   - Lọc theo loại xe và khoảng thời gian, chỉnh độ đậm và bấm **Lưu ảnh** để lưu.
4. **Xuất file:** chọn các loại tệp cần lấy rồi bấm **Chọn thư mục và xuất**.
   - `video.mp4`: video đã vẽ hộp xe, biển số, đường đi, vạch và số đếm (không có âm thanh; cần giữ lại video gốc).
   - `report.xlsx`: báo cáo Excel gồm danh sách xe, xe quá tốc độ, đường đi, bản đồ nhiệt và lưu lượng, kèm thư mục ảnh.
   - `flow.csv`: lưu lượng theo từng giây và từng loại xe.
   - `tracks.json`: thông tin video, các lượt qua vạch và quỹ đạo từng xe.
   - `tracks_mot.txt`: kết quả theo vết ở định dạng MOTChallenge.

### 6.3. Trang `Cài đặt`

- **Cảnh quay:** **Camera đường phố** (YOLO11n) hoặc **Drone** (YOLO11m tinh chỉnh trên VisDrone).
- **Xử lý:** **Nhanh** (xử lý 1 trên 3 khung hình) hoặc **Kỹ** (xử lý mọi khung hình).
- **Giới hạn tốc độ (km/h):** ngưỡng để đánh dấu xe quá tốc độ.
- **Hiện nâng cao:** mở toàn bộ tham số, gồm mô hình và ngưỡng phát hiện, 5 thuật toán theo vết (`bytetrack`, `botsort`, `ocsort`, `deepsort`, `sort`), bộ đọc chữ (mặc định PaddleOCR, có thể chọn fast-plate-ocr bản S hoặc XS), cách xử lý ảnh biển số và định dạng biển số Việt Nam (`vn`).
- Mỗi thẻ nâng cao có nút **Lưu** và **Mặc định** riêng.

---

## 7. Tóm tắt lệnh tái lập thực nghiệm nghiên cứu (VisDrone2019)

Cài đặt môi trường nghiên cứu (Python 3.11):

```bash
pip install -r requirements.txt
pip install -r requirements-track.txt
git clone --depth 1 --branch 1.11.2 https://github.com/roboflow/rf-detr.git models/rf-detr
pip install -e models/rf-detr
```

Quy trình thực nghiệm chính:

```bash
# 1. Huấn luyện RF-DETR-M (YOLO11m và Faster R-CNN dùng notebook trong src/notebooks/)
bash src/scripts/train_rfdetr.sh src/configs/detectors/rfdetr_m_576.yaml 0

# 2. Cache detection, dò ngưỡng trên val, chạy 15 tổ hợp + oracle trên test-dev và đánh giá
bash src/scripts/run_tracking.sh cache val test-dev
bash src/scripts/run_tracking.sh tune
bash src/scripts/run_tracking.sh track test-dev
bash src/scripts/run_tracking.sh eval test-dev

# 3. Đo tốc độ FPS và đánh giá detection
bash src/scripts/run_bench.sh
python -m src.evaluation.eval_det
python -m src.evaluation.make_figures
```
