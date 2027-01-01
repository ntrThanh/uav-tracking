Ứng dụng theo dõi xe, đếm xe qua vạch, đọc biển số và đo tốc độ từ video hoặc camera. Không cần cài Python.

## Tải về

| Máy của bạn | Tệp |
|---|---|
| Windows 64-bit | `GiamSatGiaoThong-Windows.zip` |
| Linux 64-bit (Ubuntu 22.04 trở lên) | `GiamSatGiaoThong-Linux.tar.gz` |

1. Giải nén toàn bộ tệp.
2. Mở thư mục `GiamSatGiaoThong`, bấm đúp vào `GiamSatGiaoThong` (Windows: `GiamSatGiaoThong.exe`).
3. Làm theo ba nút: **Chọn video**, **Vẽ vạch đếm**, **Bắt đầu**.

Windows có thể hiện "Windows protected your PC" vì ứng dụng chưa có chữ ký số. Bấm **More info**, rồi **Run anyway**.

## Mới trong bản 1.0.1

- Thêm hai mô hình đọc biển số fast-plate-ocr bản S và XS. Chọn tại **Cài đặt**, **Hiện nâng cao**, phần đọc biển số. Mặc định vẫn là PaddleOCR.

## Chức năng chính

- Đếm xe qua vạch theo hai chiều, biểu đồ lưu lượng.
- Xuất MP4, Excel, CSV, JSON và MOT `.txt`.
- Giao diện tiếng Việt và tiếng Anh, thao tác theo ba bước.
- Đọc được biển số nghiêng; nhận thêm biển xe máy hai chữ cái, xe máy điện, xe nước ngoài và quân đội.

## Lưu ý

- Gói được kiểm tra tự động trên Windows và Ubuntu bằng một video ngắn. Chưa thử với camera thật và video dài nhiều giờ.
- Biển số có thể đọc sai khi ảnh mờ hoặc biển nhỏ. Hãy đối chiếu với ảnh chụp trong mục Kết quả.
- Video MP4 xuất ra không có âm thanh.
