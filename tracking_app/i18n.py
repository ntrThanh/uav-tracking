"""Vietnamese and English text. The English text is the key, so code stays readable and a missing entry still shows."""
from __future__ import annotations

import re

LANGUAGES = {"vi": "Tiếng Việt", "en": "English"}
_language = "en"


def set_language(code: str) -> None:
    global _language
    if code not in LANGUAGES:
        raise ValueError(f"Unknown language: {code}")
    _language = code


def language() -> str:
    return _language


def _(text: str, **values) -> str:
    if _language == "vi":
        text = VI.get(text, text)
    return text.format(**values) if values else text


def class_label(name: str) -> str:
    """Display name of a detector class; files for other programs keep the original name."""
    return _(CLASSES[name]) if name in CLASSES else name


def error_text(message: str) -> str:
    """Translate a message raised by code that knows nothing about languages."""
    if _language != "vi" or message in VI:
        return _(message)
    for pattern, template in ERROR_PATTERNS:
        match = re.fullmatch(pattern, message, re.DOTALL)
        if match:
            return template.format(*match.groups())
    return message


CLASSES = {"bicycle": "Bicycle", "car": "Car", "motorcycle": "Motorbike", "motor": "Motorbike", "bus": "Bus",
           "truck": "Truck", "van": "Van", "tricycle": "Tricycle", "awning-tricycle": "Covered tricycle",
           "person": "Person", "pedestrian": "Pedestrian", "people": "People"}

ERROR_PATTERNS = (
    (r"(\w+) must be in the range \(0, 1\]", "{0} phải lớn hơn 0 và không quá 1"),
    (r"(\w+) must be between ([\d.]+) and ([\d.]+)", "{0} phải từ {1} đến {2}"),
    (r"(\w+) must be greater than 0", "{0} phải lớn hơn 0"),
    (r"(\w+) must be 0 or greater", "{0} không được âm"),
    (r"(\w+) must be at most (\d+)", "{0} không được quá {1}"),
    (r"could not convert string to float: (.+)", "{0} không phải là số"),
    (r"invalid literal for int\(\) with base 10: (.+)", "{0} không phải là số nguyên"),
    (r"Vehicle classes not found in the model: (.+)", "Mô hình không nhận được loại xe: {0}"),
    (r"Invalid speed calibration: (.+)", "Vùng đo tốc độ không hợp lệ: {0}"),
    (r"Invalid counting line: (.+)", "Vạch đếm không hợp lệ: {0}"),
    (r"Directory not found: (.+)", "Không tìm thấy thư mục: {0}"),
    (r"Missing (.+) in (.+)", "Thiếu {0} trong {1}"),
    (r"The Rust module is not built\. Run: (.+)", "Chưa có phần Rust. Hãy chạy: {0}"),
    (r"Speed estimation disabled: (.+)", "Vùng đo tốc độ không khớp với video này nên đã tắt. Hãy vẽ lại vùng đo"),
    (r"Speed calibration has no saved frame size (.+)", "Vùng đo tốc độ đã cũ. Hãy vẽ lại nếu đổi camera"),
)

VI = {
    # Pages and steps
    "Traffic monitor": "Giám sát giao thông",
    "Analyze": "Phân tích",
    "Results": "Kết quả",
    "Settings": "Cài đặt",
    "1. Choose video": "1. Chọn video",
    "1. Camera address": "1. Địa chỉ camera",
    "1. Camera number": "1. Số camera",
    "2. Draw line": "2. Vẽ vạch đếm",
    "3. Start": "3. Bắt đầu",
    "Stop": "Dừng",
    "Video file": "Tệp video",
    "IP camera": "Camera IP",
    "USB camera": "Camera USB",
    "Choose a video to begin": "Chọn video để bắt đầu",
    "Press Start to see the camera": "Bấm Bắt đầu để xem camera",
    "Vehicles": "Số xe",
    "Direction 1": "Chiều 1",
    "Direction 2": "Chiều 2",
    "Measure speed": "Đo tốc độ",
    "Speed: on": "Đo tốc độ: Bật",
    "Speed: off": "Đo tốc độ: Tắt",
    "Record video": "Ghi hình",
    "Details": "Chi tiết",
    "See results": "Xem kết quả",
    "Choose video": "Chọn video",
    "Video": "Video",
    "All files": "Mọi tệp",
    # Status
    "Ready": "Sẵn sàng",
    "Starting": "Đang mở",
    "Running": "Đang chạy",
    "Stopping": "Đang dừng",
    "Stopped": "Đã dừng",
    "Completed": "Hoàn thành",
    "Error": "Lỗi",
    "Saving the session...": "Đang lưu...",
    "Done. {count} vehicles.": "Xong. Có {count} xe.",
    "{fps} frames/s": "{fps} khung hình/giây",
    # Timing details
    "Step": "Bước",
    "Last frame": "Khung cuối",
    "Average": "Trung bình",
    "Calls": "Số lần",
    "Vehicle detection": "Tìm xe",
    "Tracking": "Theo vết",
    "Plate detection": "Tìm biển số",
    "Read plates": "Đọc biển số",
    "Speed": "Tốc độ",
    "Other": "Khác",
    # Counting line
    "Counting line": "Vạch đếm",
    "Drag across the road": "Kéo chuột ngang qua đường",
    "Remove": "Xóa",
    "Save": "Lưu",
    "Cancel": "Hủy",
    "Counting line saved": "Đã lưu vạch đếm",
    "Counting line removed": "Đã xóa vạch đếm",
    "Choose a source first": "Hãy chọn nguồn trước",
    "Stop the session first": "Hãy dừng phiên đang chạy trước",
    "Invalid counting line": "Vạch đếm không hợp lệ",
    "The counting line is too short": "Vạch đếm quá ngắn",
    # Results
    "Traffic flow": "Lưu lượng",
    "Vehicle list": "Danh sách xe",
    "Heatmap": "Bản đồ nhiệt",
    "Export files": "Xuất file",
    "Draw line": "Vẽ vạch đếm",
    "Edit line": "Sửa vạch đếm",
    "No results yet": "Chưa có kết quả",
    "No vehicles": "Không có xe",
    "Vehicles crossing the line": "Xe qua vạch",
    "Vehicles in view": "Xe trong khung hình",
    "per {step}": "mỗi {step}",
    "{n} s": "{n} giây",
    "{n} min": "{n} phút",
    "{n} h": "{n} giờ",
    "Vehicle type": "Loại xe",
    "Total": "Tổng",
    "Number": "Số",
    "Plate": "Biển số",
    "Time": "Thời gian",
    "Find a plate": "Tìm biển số",
    "Speeding only": "Chỉ xe quá tốc độ",
    "Read plate again": "Đọc lại biển số",
    "Path": "Đường đi",
    "Vehicle": "Xe",
    "Speeding": "Quá tốc độ",
    "Select a vehicle": "Chọn một xe",
    "No image": "Không có ảnh",
    "Not speeding": "Không vi phạm",
    "Speeding snapshot": "Ảnh quá tốc độ",
    "at {time} s": "giây {time}",
    "This vehicle has no plate image": "Xe này không có ảnh biển số",
    "Could not read the plate": "Không đọc được biển số",
    "Plate: {plate}": "Biển số: {plate}",
    # Export
    "Annotated video (MP4)": "Video đã vẽ (MP4)",
    "Excel report": "Báo cáo Excel",
    "Flow table (CSV)": "Bảng lưu lượng (CSV)",
    "Vehicle paths (JSON)": "Đường đi của xe (JSON)",
    "Tracking data (MOT .txt)": "Dữ liệu theo vết (MOT .txt)",
    "Choose folder and export": "Chọn thư mục và xuất",
    "Choose a folder": "Chọn thư mục",
    "Find the original video: {name}": "Tìm video gốc: {name}",
    "Exporting...": "Đang xuất...",
    "Saved": "Đã lưu",
    "Open folder": "Mở thư mục",
    "Close": "Đóng",
    "Select at least one file": "Hãy chọn ít nhất một loại file",
    "results": "ket-qua",
    "Session not found": "Không tìm thấy phiên",
    "This session has no vehicles to export": "Phiên này không có xe nào để xuất",
    "This camera session was not recorded": "Phiên camera này không được ghi hình",
    "This is not the video of the selected session": "Đây không phải video của phiên đã chọn",
    # Simple settings
    "Scene": "Cảnh quay",
    "Street camera": "Camera đường phố",
    "Drone": "Drone",
    "Processing": "Xử lý",
    "Fast": "Nhanh",
    "Thorough": "Kỹ",
    "Speed limit (km/h)": "Giới hạn tốc độ (km/h)",
    "Show advanced": "Hiện nâng cao",
    "Hide advanced": "Ẩn nâng cao",
    "Defaults": "Mặc định",
    "Settings saved": "Đã lưu cài đặt",
    "Defaults restored. Press Save to keep them.": "Đã về mặc định. Bấm Lưu để giữ.",
    # Advanced settings
    "Detection": "Phát hiện",
    "License plate OCR": "Đọc biển số",
    "Plate image": "Ảnh biển số",
    "Text detection": "Tìm chữ",
    "Speed measurement": "Đo tốc độ",
    "Display": "Hiển thị",
    "Vehicle backend": "Bộ tìm xe",
    "Vehicle model": "Mô hình tìm xe",
    "Vehicle classes": "Loại xe cần tìm",
    "Vehicle confidence": "Ngưỡng tin cậy của xe",
    "Vehicle overlap (IoU)": "Ngưỡng chồng lấn của xe (IoU)",
    "Plate backend": "Bộ tìm biển số",
    "Plate model": "Mô hình tìm biển số",
    "Plate confidence": "Ngưỡng tin cậy của biển số",
    "Plate overlap (IoU)": "Ngưỡng chồng lấn của biển số (IoU)",
    "Look for plates every N frames": "Tìm biển số sau mỗi N khung hình",
    "Vehicles per plate search": "Số xe mỗi lần tìm biển số",
    "Smallest vehicle for plates (px)": "Xe nhỏ nhất để tìm biển số (px)",
    "Stop after N equal reads (0 = never)": "Dừng sau N lần đọc giống nhau (0 = không dừng)",
    "Device": "Thiết bị tính toán",
    "Tracking backend": "Bộ theo vết",
    "Tracking method": "Thuật toán theo vết",
    "New track threshold": "Ngưỡng tạo vết mới",
    "Frame rate (0 = automatic)": "Số khung hình/giây (0 = tự động)",
    "Process every Nth frame": "Xử lý mỗi N khung hình",
    "OCR backend": "Bộ đọc chữ",
    "Text detection model": "Mô hình tìm chữ",
    "Text recognition model": "Mô hình đọc chữ",
    "Text detection folder": "Thư mục mô hình tìm chữ",
    "Text recognition folder": "Thư mục mô hình đọc chữ",
    "OCR confidence": "Ngưỡng tin cậy khi đọc",
    "Plate format": "Định dạng biển số",
    "Margin (0-0.5)": "Lề (0-0.5)",
    "Enlarge (1-4)": "Phóng to (1-4)",
    "Contrast": "Tương phản",
    "Contrast limit": "Giới hạn tương phản",
    "Sharpen (0-2)": "Làm nét (0-2)",
    "Text pixel threshold": "Ngưỡng điểm chữ",
    "Text box threshold": "Ngưỡng khung chữ",
    "Text box expansion": "Độ mở rộng khung chữ",
    "Preview width": "Độ rộng khung xem",
    "Record camera (True/False)": "Ghi hình camera (True/False)",
    "Speed zone": "Vùng đo tốc độ",
    # Speed zone dialog
    "Click 4 road corners in order. Side 1-2 crosses the road.":
        "Nhấp lần lượt 4 góc trên mặt đường. Cạnh 1-2 cắt ngang đường.",
    "Width 1-2 (m)": "Rộng 1-2 (m)",
    "Length 2-3 (m)": "Dài 2-3 (m)",
    "Clear": "Xóa điểm",
    "Top view": "Nhìn từ trên",
    "Turn off": "Tắt đo",
    "New picture": "Ảnh mới",
    "Lane lines should look parallel": "Vạch làn phải song song với nhau",
    "Click all 4 points first": "Hãy nhấp đủ 4 điểm",
    "Width and length must be numbers in meters": "Chiều rộng và chiều dài phải là số mét",
    "Calibration width and length must be positive distances in meters": "Chiều rộng và chiều dài phải lớn hơn 0",
    "Calibration points must form a convex quadrilateral, clicked in order around it":
        "4 điểm phải tạo thành một tứ giác, nhấp lần lượt theo vòng",
    # Heatmap window
    "Show": "Hiển thị",
    "All vehicles": "Mọi loại xe",
    "From (s)": "Từ giây",
    "To (s)": "Đến giây",
    "Slower than": "Chậm hơn",
    "Opacity": "Độ đậm",
    "Few": "Ít",
    "Many": "Nhiều",
    "Update": "Cập nhật",
    "Save image": "Lưu ảnh",
    "{count} vehicles": "{count} xe",
    "Occupancy (vehicle-seconds)": "Nơi có xe lâu nhất",
    "Traffic flow (vehicles)": "Nơi nhiều xe qua nhất",
    "Slow / stopped (vehicle-seconds)": "Nơi xe chậm hoặc dừng",
    "Heatmap end time is before start time": "Thời điểm kết thúc phải sau thời điểm bắt đầu",
    "Invalid heatmap options": "Tùy chọn bản đồ nhiệt không hợp lệ",
    # Plate preprocessing window
    "Plate image steps": "Các bước xử lý ảnh biển số",
    "Original crop": "Ảnh gốc",
    "read {n}": "lần đọc {n}",
    # Excel report
    "Track ID": "Số xe",
    "License plate": "Biển số",
    "Start (s)": "Bắt đầu (giây)",
    "End (s)": "Kết thúc (giây)",
    "Points": "Số điểm",
    "Speed (km/h)": "Tốc độ (km/h)",
    "Max speed (km/h)": "Tốc độ cao nhất (km/h)",
    "Trajectory image": "Ảnh đường đi",
    "Vehicle image": "Ảnh xe",
    "Speeding image": "Ảnh quá tốc độ",
    "Limit (km/h)": "Giới hạn (km/h)",
    "Frame": "Khung hình",
    "Time (s)": "Giây",
    "Confidence": "Độ tin cậy",
    "Mode": "Loại",
    "Unit": "Đơn vị",
    "Tracks": "Số xe",
    "Peak X": "Đỉnh X",
    "Peak Y": "Đỉnh Y",
    "Image": "Ảnh",
    "Yes": "Có",
    "No trajectory points": "Không có dữ liệu",
    "Flow": "Lưu lượng",
    "Trajectory": "Đường đi",
    "vehicles": "xe",
    "vehicle-seconds": "xe-giây",
    "max vehicles in zone": "số xe nhiều nhất trong ô",
    "vehicle-seconds in zone": "xe-giây trong ô",
    # Vehicle classes
    "Bicycle": "Xe đạp",
    "Car": "Ô tô",
    "Motorbike": "Xe máy",
    "Bus": "Xe buýt",
    "Truck": "Xe tải",
    "Van": "Xe van",
    "Tricycle": "Xe ba bánh",
    "Covered tricycle": "Xe ba bánh có mui",
    "Person": "Người",
    "Pedestrian": "Người đi bộ",
    "People": "Người",
    # Errors raised below the interface
    "Video file not found": "Không tìm thấy tệp video",
    "RTSP URL must start with rtsp://": "Địa chỉ camera phải bắt đầu bằng rtsp://",
    "USB camera index must be between 0 and 32": "Số camera phải từ 0 đến 32",
    "An AI session is already running; stop it before starting another": "Đang có phiên chạy. Hãy dừng trước",
    "cannot open video source": "Không mở được video. Tệp có thể bị hỏng",
    "cannot open rtsp source": "Không kết nối được camera. Hãy kiểm tra địa chỉ",
    "cannot open usb source": "Không mở được camera USB",
    "Could not open the selected source": "Không mở được nguồn đã chọn",
    "Could not read a frame from the selected source": "Không đọc được hình từ nguồn đã chọn",
    "Could not open the saved plate image": "Không mở được ảnh biển số",
    "Select at least one vehicle class": "Hãy chọn ít nhất một loại xe",
    "speed_limit_kmh must be between 1 and 300": "Giới hạn tốc độ phải từ 1 đến 300 km/h",
    "The disk is almost full, so video recording stopped": "Ổ đĩa sắp đầy nên đã ngừng ghi hình",
}
