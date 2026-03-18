Update Log – data_processorata & encoding

1. data_processor.py

* Chuẩn hóa và làm sạch dataset social_media_mental_health.csv.
* Áp dụng các quy tắc xử lý dữ liệu:

  * Điền giá trị thiếu (missing values).
  * Chuẩn hóa các cột category.
  * Tạo quy tắc phân loại severity dựa trên gad_7_score và phq_9_score.
* Đảm bảo dữ liệu sau khi clean không còn missing và có thể dùng cho bước encoding.

2. encoding.py

* Tạo pipeline encode dữ liệu sau khi clean bằng cách import hàm clean_data từ data_processor.py.

* Encode các cột như sau:

  USER_ID

  * Giữ nguyên giá trị 0.
  * Các user_id khác được encode ngẫu nhiên thành số trong khoảng 1–8000.
  * Không trùng lặp và đảm bảo số không quá 4 chữ số.

  GAD7 SEVERITY

  * Encode theo thứ tự mức độ:
    minimal → 0
    mild → 1
    moderate → 2
    severe → 3
  * Thứ tự severity tương ứng với gad_7_score từ thấp → cao.

  PHQ9 SEVERITY

  * Encode theo thứ tự mức độ:
    none-minimal → 0
    mild → 1
    moderate → 2
    moderately severe → 3
    severe → 4
  * Thứ tự severity tương ứng với phq_9_score từ thấp → cao.

  CATEGORICAL COLUMNS

  * Tự động encode tất cả cột kiểu object thành số bằng mapping.

  FLOAT COLUMNS

  * Làm tròn và chuyển về integer.
