# Nhóm 03 – Ứng dụng theo vết đa đối tượng trong bài toán quản lý giao thông

- **Học phần:** Thị giác máy tính nâng cao (Computer Vision Advance)
- **Lớp:** K68A4 – Khoa Toán – Cơ – Tin học, Trường Đại học Khoa học Tự nhiên (ĐHQGHN)
- **Giảng viên hướng dẫn:** TS. Cao Văn Chung
- **Tóm tắt:** Nghiên cứu và đối chiếu 3 họ mô hình phát hiện đối tượng (**YOLO11m**, **Faster R-CNN R50-FPN v2**, **RF-DETR Medium**) kết hợp 5 thuật toán theo vết đa đối tượng (**SORT**, **DeepSORT**, **ByteTrack**, **OC-SORT**, **BoT-SORT**) trên VisDrone2019-MOT và dữ liệu camera giao thông thực tế, đồng thời xây dựng ứng dụng desktop giám sát giao thông thời gian thực (`tracking_app`) chạy bằng **ONNX Runtime**.

---

## Danh sách tệp nộp

| Tệp | Nội dung |
|---|---|
| `NguyenTrongThanh_03_report.pdf` | Báo cáo đồ án môn học (PDF) |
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
| **GitHub Repository (mã nguồn)** | https://github.com/ntrThanh/uav-tracking | Repo công khai, nhánh `main` (gồm mã nguồn nghiên cứu, ứng dụng desktop `tracking_app`, báo cáo LaTeX tại `report/`) |
| **Hugging Face Dataset (tập CCTV thực tế)** | https://huggingface.co/datasets/ntrThanh05/clips-tests-annotations | Công khai — 202 chuỗi video (~10 FPS, 18.472 ảnh, 132.731 box, 5.740 track), định dạng YOLO + MOTChallenge |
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
│   ├── config.py, models.json      # Quản lý cấu hình và danh mục mô hình ONNX
│   ├── runner.py, storage.py       # SessionRunner đa luồng và lưu trữ SQLite + ảnh minh chứng
│   ├── evidence.py, excel.py       # Lưu ảnh chụp quỹ đạo/xe/biển số và xuất báo cáo Excel
│   ├── heatmap.py                  # Tính bản đồ nhiệt lưu lượng / mật độ / dừng đỗ
│   ├── export_onnx.py              # Xuất checkpoint YOLO .pt sang .onnx
│   ├── quantize_onnx.py            # Lượng tử hóa và kiểm chứng mô hình ONNX (INT8/W8A16)
│   ├── engine/                     # Runtime ONNX độc lập, đọc nguồn video/RTSP/USB và bộ tracker
│   ├── vehicle/, plate/, ocr/      # Các khối phát hiện xe, phát hiện biển số và đọc biển số (PP-OCRv5 ONNX)
│   ├── pipeline/, tracking/        # Ghép nối pipeline suy luận theo từng khung hình
│   ├── plugins/                    # Thư mục mở rộng backend tùy chỉnh
│   ├── models/                     # Mô hình ONNX (OCR PP-OCRv5 kèm sẵn; YOLO .onnx đặt trong vehicle/, plate/)
│   └── ui/                         # Giao diện desktop Tkinter (desktop.py, layout.py, heatmap_window.py, ...)
├── results/tables/                 # Các bảng kết quả thực nghiệm (CSV)
├── tests/                          # Bộ kiểm thử tự động (engine, tracking_app, OCR, heatmap)
├── docs/                           # Tài liệu kỹ thuật, thiết kế kiến trúc và ôn vấn đáp
├── report/                         # Mã nguồn LaTeX (main.tex, figures/, compile.sh) và main.pdf
└── submit/                         # Các tệp đóng gói nộp đồ án
```

---

## 5. Cách tải, cài đặt và chạy ứng dụng (`tracking_app`)

Ứng dụng `tracking_app` là phần mềm desktop viết bằng **Python + Tkinter**, suy luận toàn bộ mô hình phát hiện xe, phát hiện biển số và đọc ký tự biển số (PP-OCRv5) trực tiếp bằng **ONNX Runtime** (không cần trình duyệt, không cần cài PaddleOCR SDK).

### Bước 1: Tải mã nguồn từ GitHub

```bash
git clone https://github.com/ntrThanh/uav-tracking.git
cd uav-tracking
```

### Bước 2: Tạo môi trường Python và cài đặt thư viện

Yêu cầu **Python 3.10+** có hỗ trợ Tkinter (trên Ubuntu/Debian cài thêm `sudo apt install python3-tk` nếu thiếu):

```bash
python3 -m venv .venv-tracking
source .venv-tracking/bin/activate          # Windows: .venv-tracking\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r tracking_app/requirements.txt
```

### Bước 3: Chuẩn bị mô hình ONNX

- **Mô hình OCR biển số (PP-OCRv5)** đã có sẵn trong repo tại `tracking_app/models/ocr/` (gồm `PP-OCRv5_mobile_det/inference.onnx` và `latin_PP-OCRv5_mobile_rec/inference.onnx`).
- **3 mô hình YOLO ONNX** (`yolo11n.onnx`, `best_yolo11m.onnx`, `plate_yolo11s.onnx`) không lưu trên Git do dung lượng lớn. Để tự xuất sang ONNX từ checkpoint `.pt` (cần PyTorch + Ultralytics):

```bash
python -m pip install -r tracking_app/requirements-export.txt
python -m tracking_app.export_onnx
```

Sau khi xuất, các tệp sẽ nằm đúng vị trí khai báo trong `tracking_app/models.json`:
- `tracking_app/models/vehicle/yolo11n.onnx` (mặc định cho camera đường phố)
- `tracking_app/models/vehicle/best_yolo11m.onnx` (tinh chỉnh trên VisDrone cho góc nhìn UAV/drone)
- `tracking_app/models/plate/plate_yolo11s.onnx` (phát hiện vùng biển số xe)

### Bước 4: Kiểm tra môi trường và khởi chạy ứng dụng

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

Giao diện desktop gồm **3 trang chính** ở thanh điều hướng bên trái. Tại mỗi thời điểm hệ thống chạy một phiên suy luận (session); cấu hình lưu tại `outputs/tracking_app/settings.json`, lịch sử và quỹ đạo lưu tại `outputs/tracking_app/sessions.sqlite3`, ảnh minh chứng lưu tại `outputs/tracking_app/evidence/<session_id>/`.

### 6.1. Trang `Live monitor` (Giám sát trực tiếp)

1. **Chọn nguồn đầu vào:**
   - `video`: bấm **Browse** chọn tệp video cục bộ (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`). Phiên tự kết thúc khi hết video.
   - `rtsp`: nhập đường dẫn luồng `rtsp://...`.
   - `usb`: nhập chỉ số camera USB (`0`–`32`).
2. **Hiệu chuẩn đo tốc độ *(tùy chọn)*:**
   - Bấm **Calibrate speed** → nhấp chọn 4 góc của một hình chữ nhật trên mặt đường theo thứ tự vòng quanh (cạnh `1 → 2` cắt ngang mặt đường, cạnh `2 → 3` dọc theo chiều xe chạy), nhập chiều rộng và chiều dài thực tế (mét).
   - Kiểm tra ảnh **Top view** (vạch làn song song là đạt) rồi bấm **Save**. Giới hạn tốc độ được cấu hình trong thẻ *Speed estimation* ở trang *Model settings*.
3. **Chạy suy luận:**
   - Bấm **Start AI** để bắt đầu (hệ thống tự lưu cấu hình hiện tại và hiển thị khung hình kèm bounding box, ID xe, biển số, tốc độ và vệt quỹ đạo; xe vượt quá tốc độ giới hạn được đánh dấu đỏ và tự động chụp ảnh vi phạm).
   - Bấm **Show details** / **Hide details** để xem bảng phân rã thời gian xử lý theo từng công đoạn (*vehicle detection*, *tracking*, *plate detection*, *OCR*, *speed estimation*).
   - Bấm **Stop** để dừng phiên bất kỳ lúc nào.

### 6.2. Trang `Session history` (Lịch sử phiên, bản đồ nhiệt & xuất Excel)

1. **Chọn phiên và tra cứu:** Chọn phiên ở danh sách trên cùng; dùng ô tìm kiếm để lọc theo **biển số** hoặc **Track ID**, hoặc tick **Speeding only** để chỉ xem xe vượt tốc độ.
2. **Xem minh chứng của từng xe:** Nhấp vào một dòng trong bảng để xem:
   - **Quỹ đạo di chuyển** vẽ trên khung hình cuối cùng nhìn thấy phương tiện (đánh dấu điểm đầu, điểm cuối và hộp bao cuối).
   - **Ảnh chụp phương tiện** (vehicle snapshot), **ảnh chụp biển số** (plate snapshot — vẫn giữ lại kể cả khi OCR chưa đọc được) và **ảnh vi phạm tốc độ** (nhấp vào để phóng to).
3. **Thử đọc lại biển số (`Retry selected OCR`):** Nếu một biển số bị đọc sai hoặc trống, có thể vào *Model settings* chỉnh tham số tiền xử lý OCR (hệ số phóng to, chế độ tương phản CLAHE, độ sắc nét, sửa định dạng biển số Việt Nam `vn`), quay lại chọn dòng xe đó rồi bấm **Retry selected OCR** mà không cần chạy lại cả video.
4. **Phân tích bản đồ nhiệt (`Heatmap`):**
   - Bấm **Heatmap** để mở cửa sổ phân tích mật độ giao thông từ quỹ đạo đã lưu trong SQLite với 3 chế độ:
     - *Occupancy*: thời gian hiện diện (vehicle-seconds) trên từng ô 40×40 px (phát hiện điểm ùn tắc).
     - *Traffic flow*: số lượng phương tiện phân biệt đi qua từng vị trí (xác định làn chính và hướng rẽ).
     - *Slow / stopped*: khu vực xe di chuyển chậm hoặc dừng đỗ bất thường.
   - Hỗ trợ lọc theo lớp xe, khoảng thời gian video (**From / To**), chỉnh độ mờ và lưu ảnh PNG (**Save image**).
5. **Xuất báo cáo Excel (`Export Excel`):**
   - Bấm **Export Excel** để lưu tệp `.xlsx` kèm thư mục ảnh minh chứng bên cạnh, gồm các sheet `Vehicles` (đầy đủ ID, lớp, biển số, tốc độ, đường dẫn ảnh), `Speeding` (danh sách xe vượt tốc độ) và `Heatmap` (tổng hợp theo lưới 8×6 kèm 3 ảnh bản đồ nhiệt).

### 6.3. Trang `Model settings` (Cấu hình mô hình & thuật toán)

- **Vehicle / Plate Detection:** Chọn mô hình ONNX (`coco_yolo11n_onnx` cho camera đường phố hoặc `visdrone_yolo11m_onnx` cho góc nhìn UAV), chọn lớp xe cần theo dõi, ngưỡng confidence/IoU, bước nhảy khung hình (**Process every Nth frame**) và chu kỳ phát hiện biển số.
- **Tracking:** Chọn một trong 5 thuật toán (`bytetrack`, `botsort`, `ocsort`, `deepsort`, `sort`) và ngưỡng khởi tạo track.
- **OCR & Tiền xử lý:** Chọn backend (`paddle_onnx_direct` mặc định, `paddleocr_onnx` hoặc `none`), hệ số phóng to crop biển số, chế độ tương phản (`auto` / CLAHE), lề crop và chế độ chuẩn hóa định dạng biển số Việt Nam (`vn`).
- Mỗi thẻ cấu hình đều có nút **Save** (lưu riêng thẻ đó) và **Reset defaults** (khôi phục mặc định cho thẻ đó).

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
