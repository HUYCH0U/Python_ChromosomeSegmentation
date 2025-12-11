Hướng Dẫn Sử Dụng: Bộ Công Cụ So Sánh Tách Nhiễm Sắc Thể (Touching Chromosomes)

Bộ công cụ này được thiết kế để tự động tách các cụm nhiễm sắc thể dính nhau (Touching Chromosomes) bằng hai phương pháp khác nhau, sau đó so sánh hiệu suất (tốc độ và độ chính xác) và xuất báo cáo chi tiết.

Cấu Trúc Thư Mục
Đảm bảo các file mã nguồn (Python script) nằm trong cùng một thư mục:

Least_Square_Fitting.py: Chứa thuật toán tách bằng phương pháp Hình học (Khuyết lồi & Least Square Fitting).

WatershedSegmentation_and_DistanceTransform.py: Chứa thuật toán tách bằng phương pháp Hình thái học (Watershed & Distance Transform).

chromosome_comparison.py: Giao diện chính (Main Interface) để chạy so sánh, tính toán chỉ số và xuất báo cáo.

Chuẩn Bị Dữ Liệu

Bạn cần chuẩn bị thư mục chứa ảnh đầu vào (Input Folder).

Định dạng ảnh: .png, .jpg, .jpeg.

Tên file (Quan trọng): Để tính Độ chính xác (Accuracy), tên file ảnh cần chứa thông tin số lượng NST thực tế (Ground Truth) theo định dạng ...cl[Số lượng]....

Ví dụ: image_cl2.png (2 NST), cluster_cl4_data.jpg (4 NST).

Nếu không có cl[Số], độ chính xác của ảnh đó sẽ không được tính (chỉ tính tốc độ).

Cách Sử Dụng
Bước 1: Cài đặt thư viện
Mở Terminal hoặc Command Prompt và cài đặt các thư viện cần thiết (nếu chưa có):
pip install opencv-python numpy scikit-image matplotlib

Bước 2: Chạy chương trình
Chạy file giao diện chính chromosome_comparison.py:
python chromosome_comparison.py

Bước 3: Nhập đường dẫn (Tùy chọn)

Chương trình sẽ hiển thị đường dẫn mặc định (được cấu hình sẵn trong code).

Nếu bạn muốn dùng đường dẫn mặc định: Chỉ cần nhấn Enter.

Nếu bạn muốn đổi thư mục khác: Nhập đường dẫn tuyệt đối của thư mục vào và nhấn Enter.
Nhap duong dan tuyet doi den thu muc chua anh goc (De mac dinh, nhan Enter: ...): [ENTER]
Nhap duong dan tuyet doi den thu muc luu ket qua (De mac dinh, nhan Enter: ...): [ENTER]

Bước 4: Chờ xử lý và Xem kết quả
Chương trình sẽ tự động xử lý từng ảnh bằng cả hai phương pháp và hiển thị tiến trình trên màn hình.

Kết Quả Đầu Ra (Output)
Sau khi chạy xong, tại thư mục Output bạn đã chọn sẽ có các thành phần sau:

Thư mục LSF_Output: Chứa ảnh kết quả tách bằng phương pháp Least Square Fitting.

Thư mục WS_Output: Chứa ảnh kết quả tách bằng phương pháp Watershed.

File Performance_Comparison_Report.csv: Bảng dữ liệu chi tiết dạng Excel, chứa thông số của từng ảnh (Số lượng tách được, Sai số, Độ chính xác, Thời gian, Phương pháp nhanh hơn...).

File Performance_Comparison_Summary.txt: Báo cáo tổng hợp dạng văn bản, bao gồm:

Tổng kết độ chính xác trung bình của cả bộ dữ liệu.

Tổng kết tốc độ xử lý trung bình.

Kết luận phương pháp nào tối ưu hơn.

Bảng so sánh chi tiết (dạng text) cho từng ảnh.

Giải Thích Chỉ Số

LSF (Least Square Fitting): Phương pháp dựa trên hình học đường biên và khớp đường cong. Thường nhanh hơn nhưng có thể kém chính xác với cụm phức tạp.

WS (Watershed Segmentation): Phương pháp dựa trên địa hình cường độ sáng pixel. Thường chính xác hơn với các cụm dính chặt (như cụm 4 NST) nhưng tốn nhiều tài nguyên tính toán hơn một chút.

Accuracy (Độ chính xác): Được tính theo công thức: 1 - (|Dự đoán - Thực tế| / Thực tế). Giá trị tối đa là 100%.