# Camera-origin và P3P trên 10 khung video t3d6 / t4d6 (03/12/2026, thêm Pi 5 ngày 09/12/2026)

Phương pháp chỉ dùng ảnh và mạng AI; không dùng cảm biến của điện thoại.


## Cập nhật 09/12/2026: chạy trên Raspberry Pi 5

- Chạy đúng gói này (bản GitHub, commit `295ebea`) trên Raspberry Pi 5 RAM 4 GB, Python 3.12 / PyTorch 2.8.0+cpu, cùng checkpoint INT8 (SHA-256 `f37ceb06…2259`) và cùng đầu vào f = 1699 px.
- Lệnh: `python chay_camera_origin.py --outputs ket_qua_moi/video_pi5 --configs du_lieu/video_t3d6_t4d6/solver_inputs/*.json`. Chấm điểm bằng `danh_gia/danh_gia_video.py`.
- Kết quả: `camera_origin_f1699_pi5_predictions_frozen_before_evaluation.json`, `danh_gia_f1699_pi5.json`, log `chay_pi5_20261209.log`.

| Khung | CO ngang Pi 5 | CO Up Pi 5 | CO ngang laptop | Lệch Pi–laptop (ngang) |
|---|---:|---:|---:|---:|
| t3d6 khung 1 | 3,25 | 13,44 | 3,24 | 0,01 |
| t3d6 khung 2 | 16,01 | 8,07 | 16,27 | 0,27 |
| t3d6 khung 3 | 1,65 | 12,04 | 1,46 | 0,20 |
| t3d6 khung 4 | 4,95 | 11,76 | 5,15 | 0,20 |
| t3d6 khung 5 | 5,63 | 11,42 | 5,65 | 0,02 |
| t4d6 khung 1 | 1,40 | 18,01 | 1,32 | 0,08 |
| t4d6 khung 2 | 7,96 | 14,58 | 7,70 | 0,27 |
| t4d6 khung 3 | 0,52 | 18,51 | 0,73 | 0,23 |
| t4d6 khung 4 | 5,70 | 17,26 | 6,37 | 0,67 |
| t4d6 khung 5 | 1,55 | 17,70 | 1,97 | 0,43 |
| **TB 10 khung** | **4,86** (TV 4,10) | |dU| TB 1,40 | **4,99** (TV 4,20) | 0,24 |

- 10/10 khung được chấp nhận trên Pi. Theo từng video: t3d6 6,30 m, t4d6 3,43 m. P3P không đổi (8,66 m).
- Pi và laptop lệch nhau trung bình 0,24 m, lớn nhất 0,67 m, trong khoảng đã thấy ở 120 bộ (trung vị 0,06 m, lớn nhất 1,10 m); nguyên nhân là kernel INT8/attention trên Pi khác laptop.
- Thời gian trên Pi: 2,9–4,8 s/khung khi chạy liên tiếp (trung bình 3,9 s, không tính khung đầu 10,1 s có khởi động); tổng 74 s gồm cả nạp model.


## Cập nhật: tiêu cự hiệu chuẩn bằng bàn cờ, f = 1699 px

- Nguồn: `D:\dau_vao_video_t3d6_t4d6_20261203_f1699.json` do nhóm sửa. Pixel, GPS cây và H giống hệt file trước; chỉ thêm f = 1699 px, lấy từ hiệu chuẩn bàn cờ (máy OPPO CPH2363, quay 1920×1080; fx = 1699,8, fy = 1697,5, cx = 951,9, cy = 560,7, k1 = 0,098, k2 = −0,25).
- Camera-origin dùng f = 1699 px, tâm ảnh ở giữa khung, không khử méo, giống cách các nhóm khác chạy. P3P chạy trên cùng đầu vào đó.
- Thêm một lượt "P3P hiệu chuẩn đầy đủ": dùng cả fx, fy, cx, cy và khử méo k1, k2 cho pixel mốc. Méo ống kính làm pixel mốc dịch khoảng 6–7 px.

| Khung | H | CO ngang | CO Up | P3P ngang | P3P hiệu chuẩn đầy đủ |
|---|---:|---:|---:|---:|---:|
| t3d6 khung 1 | 13 | 3,24 | 13,44 | 9,30 | 10,15 |
| t3d6 khung 2 | 13 | 16,27 | 7,96 | 9,83 | 11,12 |
| t3d6 khung 3 | 13 | 1,46 | 12,10 | 7,29 | 9,60 |
| t3d6 khung 4 | 13 | 5,15 | 11,74 | 7,08 | 9,13 |
| t3d6 khung 5 | 13 | 5,65 | 11,48 | 6,30 | 8,48 |
| t4d6 khung 1 | 17,5 | 1,32 | 18,02 | 10,38 | 11,26 |
| t4d6 khung 2 | 17,5 | 7,70 | 14,71 | 10,32 | 11,58 |
| t4d6 khung 3 | 17,5 | 0,73 | 18,47 | 6,22 | 8,65 |
| t4d6 khung 4 | 17,5 | 6,37 | 17,14 | 9,35 | 10,20 |
| t4d6 khung 5 | 17,5 | 1,97 | 17,63 | 10,53 | 11,05 |
| **TB 10 khung** | | **4,99** (TV 4,20) | |dU| TB 1,39 | **8,66** | **10,12** |

- Camera-origin chấp nhận nghiệm ở 10/10 khung. Theo từng video: t3d6 6,36 m, t4d6 3,62 m.
- Nếu bỏ hai khung 2 (camera chúi khoảng −22°, các cây nằm sát mép trên ảnh), 8 khung còn lại có sai số trung bình 3,24 m.
- P3P kém hơn ở 9/10 khung. Khử méo đầy đủ còn làm P3P xấu thêm, có lẽ vì GPS cây là điểm chấm trên bản đồ: P3P khớp đúng ba điểm nên nhạy với sai số này hơn.
- Ở khung 1, chiều cao tự ước lượng là 13,4 m (tầng 3) và 18,0 m (tầng 4), gần với H do nhóm đo bằng dây dọi (13 m và 17,5 m).

Mã: `tools/video_f1699_eval_20261203.py`. Kết quả: `co_f1699/`, `danh_gia_f1699.json`.

---

## Lượt trước với tiêu cự chưa kiểm (giữ để đối chiếu)

## Đầu vào

- File gốc: `D:\10_anh_video_va_json_20261203.zip`, giải nén vào `inputs/video_t3d6_t4d6_20261203/`.
- 2 video quay hồ trước nhà D6: tầng 3 (`t3d6`) và tầng 4 (`t4d6`). Mỗi video 5 khung 1920×1080. Cùng 3 cây 1-2-3 với pixel, GPS cây, tiêu cự lấy đúng theo JSON.
- Tiêu cự:
  - **f = 1456,5 px**: giá trị danh định, nhóm đã chốt trước khi chạy. Đây là kết quả chính.
  - **f = 1643 px**: nhóm ước lượng sau khi f1456 cho sai số lớn. Chỉ dùng để chẩn đoán, không công bằng nếu đem ra để khẳng định độ chính xác.
- Vị trí camera tham chiếu là điểm chấm trên Google Maps (21,004233; 105,842989). Chiều cao H = 13 m (tầng 3) và 17,5 m (tầng 4) do nhóm tự đo. Cả hai chỉ được đọc sau khi đã lưu dự đoán.
- Camera-origin: đúng pipeline trong bài (`run_camera_origin_fast_cpu_v2.py`), chạy trên laptop với Python 3.9 / PyTorch 2.8. Không nhập chiều cao, không dùng GPS camera.
- P3P: `danh_gia/chay_p3p.py` của gói, cùng quy tắc chọn nghiệm như trong bài.

## Kết quả (sai số ngang, m)

| Khung | H tham chiếu | CO f1456 | P3P f1456 | CO f1643 | P3P f1643 |
|---|---:|---:|---:|---:|---:|
| t3d6 khung 1 | 13 | 7,16 | 8,43 | 2,10 | 6,74 |
| t3d6 khung 2 | 13 | 15,60 | 7,48 | 15,95 | 7,56 |
| t3d6 khung 3 | 13 | 8,62 | 6,98 | 2,65 | 5,72 |
| t3d6 khung 4 | 13 | 7,39 | 7,48 | 7,62 | 5,21 |
| t3d6 khung 5 | 13 | 11,32 | 7,17 | 6,76 | 4,74 |
| t4d6 khung 1 | 17,5 | 6,70 | 7,64 | 2,60 | 7,77 |
| t4d6 khung 2 | 17,5 | 12,73 | 7,24 | 7,52 | 8,15 |
| t4d6 khung 3 | 17,5 | 6,61 | 6,56 | 3,15 | 4,69 |
| t4d6 khung 4 | 17,5 | 8,17 | 8,41 | 6,67 | 6,80 |
| t4d6 khung 5 | 17,5 | 6,71 | 8,35 | 2,39 | 7,73 |
| **TB 10 khung** | | **9,10** | **7,57** | **5,74** | **6,51** |

Camera-origin chấp nhận nghiệm ở 10/10 khung với cả hai tiêu cự. P3P có nghiệm ở 10/10 khung.

Sai số cao trung bình của Camera-origin:
- f1456: 3,53 m (t3d6) và 3,23 m (t4d6). Up ước lượng luôn thấp hơn H, khoảng 8–10 m ở tầng 3 và 12–16 m ở tầng 4.
- f1643: 2,36 m và 1,17 m. Riêng khung 1 cho Up 12,6 m ở tầng 3 và 18,1 m ở tầng 4.

## Nhận xét

1. **Với tiêu cự chốt trước (f1456), Camera-origin kém hơn P3P** (9,10 m so với 7,57 m).
   - Nghiệm bị kéo về gần hồ (E khoảng −37 m thay vì −44,5 m) và thấp hơn thực tế.
   - Đây đúng là dấu hiệu tiêu cự quá nhỏ, khớp với nhận định của nhóm rằng f1456 sai.
   - Camera-origin nhạy với tiêu cự hơn P3P, vì tiêu cự vừa quyết định hướng tia vừa quyết định thang độ sâu.
2. **Với f1643, Camera-origin tốt hơn P3P** (5,74 m so với 6,51 m).
   - Các khung nhìn thẳng (khung 1, 3, 5 của t4d6; khung 1, 3 của t3d6) đạt 2–3 m.
   - Kết quả này không dùng để khẳng định được, vì f1643 được chọn sau khi đã thấy f1456 cho kết quả xấu.
3. **Khung 2 của cả hai video sai nhiều nhất** (12–16 m với Camera-origin).
   - Camera chúi xuống khoảng −22° nên ba cây nằm sát mép trên ảnh (v ≈ 170–330 px), và cây 1 bị tán che.
   - Nhãn của các khung 2–5 phần lớn được lan truyền từ khung 1 bằng homography.
4. **Chiều cao tầng 4:**
   - Với f1643, Camera-origin ước lượng 18,1 m ở tầng 4, gần với H = 17,5 m của nhóm.
   - Trong khi đó, bài đang ghi tầng 4 là 14,87 m (cho D9_moi_5/6). Cần làm rõ hai số này đo ở cùng tòa nhà hay khác tòa nhà.

## Giới hạn

- Mỗi video chỉ có một vị trí camera, nên 5 khung của một video không độc lập.
- Vị trí camera tham chiếu là điểm chấm trên Google Maps. GPS cây chấm ở giữa tán cây, không đo tại gốc.
- Tiêu cự video chưa được hiệu chuẩn.
- Đây là cùng cảnh D6 với dữ liệu trong bài, nên **không phải kiểm định độc lập** và không nên đưa vào bài như dữ liệu kiểm định.

## Tệp

- `co_f1456/`, `co_f1643/`: kết quả Camera-origin, dự đoán đã cố định (`predictions_frozen_before_evaluation.json`).
- `danh_gia_sau_khi_co_dinh.json`: sai số từng khung của cả Camera-origin và P3P.
- Mã đánh giá: `tools/video_t3d6_t4d6_eval_20261203.py`. Đầu vào: `inputs/video_t3d6_t4d6_20261203/solver_inputs_f1456|f1643/`.
