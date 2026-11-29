# Nhóm 03 – Ứng dụng theo vết đa đối tượng trong quản lý giao thông

Học phần Thị giác máy tính nâng cao. Đề tài so sánh 3 mô hình phát hiện (YOLO11m, Faster R-CNN, RF-DETR-M) kết hợp 5 thuật toán theo vết (SORT, DeepSORT, ByteTrack, OC-SORT, BoT-SORT) trên VisDrone2019-MOT, sau đó xây dựng ứng dụng desktop giám sát giao thông.

**Mã nguồn:** https://github.com/ntrThanh/uav-tracking (repo công khai, nhánh `main`). Mã nguồn lớn hơn 5 MB nên nhóm nộp bằng link.

## Danh sách tệp nộp

| Tệp | Nội dung |
|---|---|
| `NguyenTrongThanh_03_report.pdf` | Báo cáo |
| `NguyenTrongThanh_03_presentation.pdf` | Slide trình chiếu (PDF) |
| `NguyenTrongThanh_03_presentation.pptx` | Slide trình chiếu (PowerPoint) |
| `NguyenTrongThanh_03_readme.md` | Tệp này |

## 1. Thành viên và phần việc

| Thành viên | MSSV | Mô hình phụ trách | Phần việc chung |
|---|---|---|---|
| Nguyễn Trọng Thành (nhóm trưởng) | 23001934 | RF-DETR Medium | Quản lý repo và môi trường, tải dữ liệu, tiền xử lý dùng chung (COCO, RF-DETR, MOT), đánh giá detection bằng pycocotools, tổng hợp kết quả, ứng dụng giám sát giao thông, báo cáo |
| Đinh Bá Thi | 23001942 | Faster R-CNN R50-FPN v2 | Cài đặt 5 tracker dùng chung, đo FPS thống nhất cho cả 3 detector |
| Đinh Quang Tiến | 23001943 | YOLO11m | Nhãn YOLO, baseline zero-shot, ground truth TrackEval theo 5 lớp, đánh giá tracking, thí nghiệm oracle, ghép ma trận 15 tổ hợp |

## 2. Hướng dẫn tải dữ liệu

Dữ liệu dùng VisDrone2019 từ trang chính thức: https://github.com/VisDrone/VisDrone-Dataset

- **VisDrone2019-MOT** (train, val, test-dev): đánh giá tracking, dò ngưỡng tracker.
- **VisDrone2019-DET** (train, val, test-dev, Task 1): huấn luyện detector.

Link Google Drive của VisDrone thường báo "Quota exceeded" khi tải không đăng nhập. Cách ổn định là dùng `rclone` với tài khoản Google cá nhân:

```bash
rclone backend copyid <remote>: 1-qX2d-P1Xr64ke6nTdlm33om1VxCUTSh ./   # MOT train
rclone backend copyid <remote>: 1rqnKe9IgU_crMaxRoel9_nuUsMEBBVQu ./   # MOT val
rclone backend copyid <remote>: 14z8Acxopj1d86-qhsF1NwS4Bv3KYa4Wu ./   # MOT test-dev
for z in VisDrone2019-*.zip; do unzip -tq "$z" && unzip -q "$z"; done
```

Giải nén vào `data/raw/` để có cấu trúc:

```
data/raw/VisDrone2019-MOT-train/{sequences,annotations}
data/raw/VisDrone2019-MOT-val/{sequences,annotations}
data/raw/VisDrone2019-MOT-test-dev/{sequences,annotations}
data/raw/VisDrone2019-DET-{train,val,test-dev}/{images,annotations}
```

Sau đó sinh các định dạng dùng chung và kiểm tra (lệnh thứ hai phải in `All checks passed`):

```bash
python data/tools/prepare.py all
python data/tools/check.py
```

Dữ liệu gốc, trọng số mô hình và kết quả trung gian (cache detection, track) không được đưa lên GitHub vì dung lượng lớn.

## 3. Tổ chức thư mục

```
uav-tracking/
├── data/
│   ├── tools/          # tiền xử lý dùng chung: visdrone.py, det_overlap.py, prepare.py, check.py
│   ├── splits/         # danh sách ảnh/frame dùng chung cho cả nhóm
│   ├── raw/            # dữ liệu gốc (tự tải)
│   └── processed/      # sinh bởi prepare.py: coco/, yolo/, rfdetr/, mot/
├── src/
│   ├── configs/        # cấu hình detector và tracker (YAML)
│   ├── detectors/      # lớp bọc chung cho 3 detector
│   ├── trackers/       # cài đặt 5 tracker
│   ├── training/       # script huấn luyện RF-DETR, Faster R-CNN
│   ├── inference/      # cache detection, chạy tracker, trực quan hóa
│   ├── evaluation/     # đánh giá detection, tracking, FPS, chọn ngưỡng, vẽ hình
│   ├── scripts/        # kịch bản chạy trên server: train, tracking, benchmark
│   └── notebooks/      # EDA, huấn luyện YOLO11m/Faster R-CNN trên Kaggle/Colab
├── results/tables/     # bảng kết quả (CSV)
├── tracking_app/       # ứng dụng desktop giám sát giao thông (ONNX Runtime)
├── tests/              # kiểm thử
├── docs/               # tài liệu kỹ thuật
└── report/             # mã nguồn LaTeX của báo cáo
```

## 4. Kịch bản thực nghiệm

Môi trường: Python 3.11, `pip install -r requirements.txt` (phân tích, tiền xử lý) và `requirements-track.txt` (tracking, đánh giá). RF-DETR cài từ mã nguồn bản `1.11.2`:

```bash
git clone --depth 1 --branch 1.11.2 https://github.com/roboflow/rf-detr.git models/rf-detr
pip install -e models/rf-detr
```

**Bước 1 – Phân tích dữ liệu.** Notebook `src/notebooks/01_eda_visdrone_mot.ipynb`.

**Bước 2 – Huấn luyện detector** trên VisDrone2019-DET (đã loại 57 ảnh trùng nguồn video với MOT val/test-dev), chọn checkpoint theo mAP trên DET val:

- RF-DETR-M: `bash src/scripts/train_rfdetr.sh src/configs/detectors/rfdetr_m_576.yaml 0`
- YOLO11m: notebook `src/notebooks/04_yolo11m_train_det_kaggle.ipynb`
- Faster R-CNN: notebook `src/notebooks/02_fasterrcnn_visdrone_colab.ipynb` (script `src/training/frcnn_colab.py`)

**Bước 3 – Cache detection, theo vết và đánh giá** (chạy trên server GPU):

```bash
bash src/scripts/run_tracking.sh cache val test-dev   # cache detection của 3 detector + oracle (ngưỡng 0,05)
bash src/scripts/run_tracking.sh tune                 # dò ngưỡng score cho từng tổ hợp trên MOT val
bash src/scripts/run_tracking.sh track test-dev       # 15 tổ hợp detector x tracker + oracle
bash src/scripts/run_tracking.sh eval test-dev        # TrackEval: HOTA, DetA, AssA, IDF1, MOTA, IDSW
bash src/scripts/run_bench.sh                         # đo FPS trên NVIDIA L4
```

Đánh giá detection: `python -m src.evaluation.eval_det`; vẽ hình cho báo cáo: `python -m src.evaluation.make_figures`. Nguyên tắc: checkpoint chọn trên DET val, ngưỡng tracker chọn trên MOT val, kết quả báo cáo trên MOT test-dev (5 lớp: pedestrian, car, van, truck, bus).

**Bước 4 – Ứng dụng giám sát giao thông.**

```bash
python -m pip install -r tracking_app/requirements.txt
python -m tracking_app.export_onnx     # xuất mô hình .pt sang ONNX (cần PyTorch)
./run_app.sh                           # mở ứng dụng desktop
```

Ứng dụng nhận video, RTSP hoặc camera USB; theo vết phương tiện, phát hiện và đọc biển số, ước lượng tốc độ, lưu minh chứng và xuất Excel. Chi tiết trong `tracking_app/README.md`.
