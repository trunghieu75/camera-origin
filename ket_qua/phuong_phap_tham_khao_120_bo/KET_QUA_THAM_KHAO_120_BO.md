# Phương pháp tham khảo (NLS Gauss-Newton) trên 15 ảnh / 120 bộ 3 cây — 27/11/2026

## Cách chạy

- **Mã nguồn:** gọi nguyên các hàm trong `D:/google_colab (1).py`, không sửa gì. Mã băm SHA-256 của file được ghi trong `predictions_frozen_before_evaluation.json`.
  - Các hàm dùng: `run_apple_depth_pro`, `solve_camera_position_gauss_newton`, `wgs84_to_enu`, `enu_to_wgs84`.
  - Trình chạy: `tools/run_reference_nls_120_20261127.py`.
- **Depth Pro đầy đủ, FP32**, chạy trên CPU laptop (`checkpoints/depth_pro.pt`).
  - Mỗi ảnh suy luận đúng 1 lần, trung bình 78,4 s/ảnh, gồm cả bước thu ảnh về 2048 px như mã gốc.
  - Độ sâu lấy tại pixel từng cây. Phép lấy này không phụ thuộc bộ 3 cây, nên 120 bộ dùng chung 15 lần suy luận.
- **Chặn chế độ mô phỏng:** đã chặn hẳn. Log không có lần nào rơi vào chế độ đó.
- **Đầu vào giống Camera-origin:**
  - Cùng 120 file `solver_inputs`, cùng ảnh gốc (JPEG và HEIC), cùng pixel và GPS cây.
  - Khác ở hai chỗ, đều theo đúng thiết kế của mã tham khảo:
    - Tiêu cự lấy từ Depth Pro (có gợi ý từ EXIF).
    - **Chiều cao camera H nhận làm đầu vào**, lấy từ `ground_truth_gps.height`.
  - Vĩ độ và kinh độ của camera không đưa vào bộ giải.
- **Quy trình đánh giá:** dự đoán được cố định và ghi mã băm trước (`frozen_sha256.txt`, 45d80655…), sau đó mới đánh giá.

## Kết quả: sai số ngang trên 120 bộ

| Chỉ số | Tham khảo (NLS, CPU laptop) | Camera-origin, Pi 5 | Camera-origin, laptop |
|---|---:|---:|---:|
| Trung bình theo bộ | 10,73 m | **4,03 m** | 4,05 m |
| Trung bình theo ảnh | 10,89 m | **3,76 m** | 3,78 m |
| Trung vị | 6,45 m | **3,60 m** | 3,53 m |
| P25–P75 | 3,43–9,48 m | **2,56–5,30 m** | 2,59–5,41 m |
| Lớn nhất | 139,62 m | **10,61 m** | 10,73 m |
| Số bộ ≤ 5 m | 50/120 | **86/120** | 83/120 |
| Số bộ > 20 m | 7 | 0 | 0 |
| Bộ tốt nhất mỗi ảnh (oracle), trung bình | 3,14 m | **1,71 m** | 1,71 m |
| Chiều cao camera | nhập sẵn (đúng) | tự ước lượng, \|ΔH\| TB 0,96 m | 0,96 m |
| Thời gian | ~78 s/ảnh (chỉ riêng Depth Pro) | 4,66 s (chạy theo lô) | 3,12 s (chạy theo lô) |

- **So từng bộ:** Camera-origin trên Pi tốt hơn phương pháp tham khảo ở 94/120 bộ.
- **Các bộ sai rất lớn của phương pháp tham khảo:**
  - 3 bộ trên ảnh D6 sai 130–140 m, nhiều khả năng do giao hội rơi vào nghiệm đối xứng.
  - 4 bộ trên IMG_3924 và IMG_3925 sai khoảng 44 m.
- **Ảnh mà phương pháp tham khảo tốt hơn:** chỉ có IMG20261023121101, trung bình 2,50 m so với 5,42 m của Camera-origin.

## Lưu ý

- Phương pháp tham khảo được cấp chiều cao camera đúng, còn Camera-origin tự ước lượng chiều cao. So sánh này vì vậy có lợi cho phương pháp tham khảo.
- Thời gian của phương pháp tham khảo đo khi chạy FP32 trên CPU laptop (mặc định 6 luồng), không phải trên GPU. Bài báo và mã gốc chạy trên GPU (GTX 1650, Colab T4).
- Bộ ảnh này là dữ liệu phát triển, chưa phải kiểm định độc lập.

## Bộ nhớ (đo bổ sung 30/11/2026)

- **Cách đo:** laptop Windows, 8 luồng, 1 ảnh 8K (IMG20261023121201). Gọi đúng hàm `run_apple_depth_pro` của mã tham khảo, gồm cả nạp model. Số đo lấy bằng `GetProcessMemoryInfo`.
- **RAM vật lý đỉnh** (peak working set): **7,97 GiB**.
- **Bộ nhớ ảo đã cấp** (peak private commit): 12,63 GiB.
- **Nhận định:**
  - Vượt xa RAM của Pi 5 bản 4 GB.
  - Với Pi 5 bản 8 GB, hệ điều hành chiếm khoảng 0,5–1 GB, nên vẫn thiếu RAM: máy phải dùng swap hoặc tiến trình bị dừng.
  - Vì vậy phương pháp tham khảo không được chạy trên Pi.
