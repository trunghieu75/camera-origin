# Bảng và hình đề xuất cho bài báo (bản để duyệt, 30/11/2026)

## Nguồn số liệu

Tất cả dự đoán đều được cố định trước khi đánh giá.

- **Camera-origin:** lượt 120 bộ ngày 25/11 (Pi 5 và laptop), cùng phép đo độ trễ một ảnh ngày 27/11 (laptop) và 30/11 (Pi 5).
- **Phương pháp tham khảo** (bài IOP, chạy bằng mã Colab không sửa): lượt 120 bộ ngày 27/11, cùng laptop, 8 luồng.

## Bảng A. Tổng hợp sai số trên 120 bộ 3 cây (15 ảnh)

| Chỉ số | Tham khảo (NLS) | Camera-origin, Pi 5 | Camera-origin, laptop |
|---|---:|---:|---:|
| Chiều cao camera | được cấp (giá trị tham chiếu) | tự ước lượng | tự ước lượng |
| Sai số ngang TB (theo bộ) | 10,73 m | **4,03 m** | 4,05 m |
| Sai số ngang TB (theo ảnh) | 10,89 m | **3,76 m** | 3,78 m |
| Trung vị | 6,45 m | **3,60 m** | 3,53 m |
| P25–P75 | 3,43–9,48 m | **2,56–5,30 m** | 2,59–5,41 m |
| Lớn nhất | 139,62 m | **10,61 m** | 10,73 m |
| Số bộ ≤ 5 m | 50/120 | **86/120** | 83/120 |
| Số bộ > 20 m | 7 | **0** | 0 |
| Sai số chiều cao TB | — (chiều cao nhập sẵn) | 0,96 m | 0,96 m |
| Bộ tốt nhất mỗi ảnh (oracle) (*) | 3,14 m | 1,71 m | 1,71 m |

(*) Oracle là bộ được chọn bằng vị trí camera tham chiếu. Đây là giới hạn trên, không đạt được khi dùng thực tế.

## Bảng B. Sai số ngang theo từng ảnh (m)

| Ảnh | Số bộ | Camera-origin (Pi 5): TB | tốt nhất | kém nhất | Tham khảo: TB | tốt nhất | kém nhất |
|---|---:|---:|---:|---:|---:|---:|---:|
| D6_moi_1 | 10 | 4,50 | 2,80 | 8,12 | 6,81 | 3,34 | 11,16 |
| D6_moi_2 | 10 | 6,84 | 4,14 | 10,51 | 16,91 | 1,48 | 139,62 |
| D6_moi_3 | 10 | 3,44 | 1,78 | 5,57 | 16,68 | 2,41 | 129,97 |
| D6_moi_4 | 10 | 3,17 | 0,87 | 5,31 | 6,35 | 1,48 | 10,19 |
| D6_moi_5 | 4 | 3,31 | 1,60 | 5,18 | 5,39 | 3,83 | 9,04 |
| D6_moi_6 | 10 | 3,90 | 1,69 | 7,48 | 6,47 | 1,09 | 11,71 |
| D6_moi_7 | 10 | 3,82 | 1,11 | 6,44 | 15,64 | 1,44 | 130,98 |
| D6_moi_8 | 4 | 5,42 | 3,03 | 9,05 | 2,50 | 1,33 | 4,05 |
| D6_moi_9 | 4 | 1,99 | 1,07 | 3,08 | 3,64 | 1,75 | 6,93 |
| D9_moi_1 | 10 | 5,46 | 2,21 | 10,43 | 9,81 | 6,91 | 13,47 |
| D9_moi_2 | 10 | 5,50 | 1,94 | 10,61 | 8,29 | 6,88 | 10,50 |
| D9_moi_3 | 10 | 3,26 | 0,88 | 5,77 | 7,28 | 3,82 | 12,36 |
| D9_moi_4 | 10 | 3,10 | 0,75 | 4,57 | 11,48 | 7,42 | 16,31 |
| D9_moi_5 | 4 | 1,44 | 1,06 | 1,85 | 22,84 | 1,87 | 43,74 |
| D9_moi_6 | 4 | 1,28 | 0,78 | 1,79 | 23,31 | 2,05 | 44,36 |

## Bảng C. Thời gian xử lý

Không tính thời gian nạp model.

| Cấu hình | Tham khảo (Depth Pro đầy đủ FP32) | Camera-origin |
|---|---:|---:|
| Laptop Ryzen 5 4600H, 8 luồng, một ảnh (trung vị) | 64,7 s | **3,71 s** |
| Pi 5, 4 luồng, một ảnh (trung vị) | (không đo) | **5,56 s** |
| Laptop, chạy theo lô (thông lượng) | — | 3,12 s |
| Pi 5, chạy theo lô (thông lượng) | — | 4,66 s |
| RAM đỉnh | — | 2,51 GiB (laptop) / 2,52 GiB (Pi 5) |

Bài IOP gốc không báo thời gian xử lý. Thời gian của phương pháp tham khảo do chúng tôi đo lại trên cùng laptop.

## Hình

- `hinh_hop_theo_anh.png`: sai số ngang theo từng ảnh trên 120 bộ, hai phương pháp, trục log.
- `hinh_cdf_sai_so.png`: phân bố tích lũy sai số ngang. Tỷ lệ bộ ≤ 5 m: 72% (Camera-origin) so với 42% (tham khảo).
- `../vi_du_chon_3_cay_20261125/vi_du_D6_moi_1_cay_1_2_3.png`: ví dụ chọn 3 cây cho mục 4.2.
