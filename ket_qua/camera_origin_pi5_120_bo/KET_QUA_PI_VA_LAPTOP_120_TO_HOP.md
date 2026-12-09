# Pi 5 và laptop: đủ 120 tổ hợp — 25/11/2026

Đã chạy trực tiếp trên Raspberry Pi 5 ARM64 RAM 4 GB: 15 ảnh, 120 tổ hợp 3 cây cố định như lượt laptop. Một model thường trú, 120 yêu cầu tính depth mới. Không chọn cây bằng camera ground truth, không nhập chiều cao camera vào solver, giữ nguyên pixel/GPS/focal.

## Tính đồng nhất đầu vào

Mã nguồn Python và checkpoint trên hai máy đã đối chiếu SHA256. 11 JPEG dùng cùng tệp gốc. Bốn HEIC giải mã khác màu pixel giữa môi trường laptop và Pi, nên chuyển không mất dữ liệu thành PNG chứa chính pixel RGB laptop đã dùng; đã xác minh cả RGB đầy đủ và đầu ra decoder của mạng trùng khớp. Không đổi kích thước, pixel click, GPS hoặc focal. Ảnh HEIC gốc vẫn được giữ.

Pi dùng đúng mặc định riêng: 4 luồng, ô toàn cảnh, Huber C, lượng tử hóa native, SDOT v2, FP16 attention v5 merge 8/8, Up song song và chạy chồng ảnh. Laptop dùng 8 luồng và attention FP32. Cùng trọng số và thuật toán không có nghĩa hai máy cho kết quả trùng bit vì đường số học khác nhau.

## Kết quả

| Chỉ số | Laptop CPU | Pi 5 CPU |
|---|---:|---:|
| Số tổ hợp / số ảnh | 120 / 15 | 120 / 15 |
| Nghiệm chấp nhận / bị từ chối | 120 / 0 | 120 / 0 |
| Thời gian TB trong lô, không gồm nạp | 3.121 s | 4.656 s |
| Nạp model riêng | 24.046 s | 4.609 s |
| Toàn tiến trình gồm nhập thư viện/nạp/kiểm tra | 404.6 s | 579.1 s |
| Sai số ngang TB | 4.047 m | 4.030 m |
| Sai số ngang trung vị | 3.535 m | 3.597 m |
| Sai số ngang lớn nhất | 10.729 m | 10.609 m |
| Số bộ sai số ngang ≤5 m | 83 | 86 |
| Sai số Up tuyệt đối TB | 0.959 m | 0.964 m |
| RAM tiến trình TB toàn phiên (theo thời gian) | 2.045 GB | 2.323 GB |
| RAM tiến trình đỉnh (OS HWM) | 2.697 GB | 2.709 GB |

Vị trí ngang giữa hai máy chênh TB 0.146 m, lớn nhất 1.100 m; Up chênh lớn nhất 0.282 m. Có 2 bộ đổi nhánh và 1 bộ đổi quyết định chọn V3. Xem từng bộ trong CSV, không chỉ nhìn số trung bình.

RAM tiến trình Pi đỉnh (OS HWM): 2.709 GB, tương đương 2.523 GiB. Swap tiến trình tối đa: 0 byte. RAM không phải dung lượng file model.

<!-- RAM-MEAN-SCOPE -->
**Phạm vi RAM trung bình:** RAM cư trú (RSS) của tiến trình, tính trung bình có trọng số thời gian từ nhật ký lấy mẫu khoảng 0,5 giây. Bao gồm nạp model, xử lý 120 tổ hợp và kiểm tra/thu dọn cuối phiên; không phải RAM trung bình riêng từng ảnh hoặc chỉ riêng mạng depth. Laptop có 793 mẫu trong 404.7 s; Pi có 1145 mẫu trong 579.3 s. GB ở bảng là đơn vị thập phân, không phải GiB. Nhật ký không tách pha đủ để báo riêng RAM trung bình suy luận. Số RAM trung bình không dùng thay cho RAM đỉnh khi đánh giá máy có đủ bộ nhớ.
<!-- /RAM-MEAN-SCOPE -->

Thời gian là tốc độ xử lý theo lô có chạy chồng, không phải độ trễ ảnh đơn, không bao gồm thời gian chuyển dữ liệu/kiểm tra ảnh chuẩn bị. Không chứng nhận video realtime hoặc 30 FPS. Mỗi bộ cây là một đầu vào riêng; không lấy bộ có sai số nhỏ nhất để báo thay cho toàn bộ kết quả. Nghiệm bị từ chối không được gán sai số 0. Tập này là dữ liệu phát triển, chưa phải kiểm định cảnh mới.

Mọi dự đoán đã được cố định và kiểm tra checkpoint/mã nguồn trước khi dùng camera tham chiếu để đánh giá. Chiều cao đối soát lấy nguyên trường `camera_height_m`; không tự cộng 1,95 m theo ghi chú. Sai số Up giả định mốc cây và chiều cao camera cùng mặt chuẩn.

## Tệp kết quả

- `ket_qua_chi_tiet_120_to_hop.csv`: toàn bộ đầu ra và sai số Pi.
- `so_sanh_Pi_laptop_120_to_hop.csv`: đối chiếu từng tổ hợp.
- `so_sanh_Pi_laptop_15_anh.csv`: tổng hợp theo ảnh.
- `evaluation_after_freeze.json`, `comparison_pi_vs_laptop.json`: dữ liệu chi tiết.
- `preparation_audit.json`, `lossless_HEIC_pixel_equivalence.json`: đối chiếu nguồn và pixel.
- `cpu_v2_fresh_all_triples/`: kết quả, frozen prediction, checkpoint/source audit.
- `pi_memory_summary.json`, `thermal_after.json`, `run.log`: RAM, nhiệt độ và nhật ký.

- `memory_statistics.json`: RAM trung bình có trọng số thời gian, RAM đỉnh, số mẫu và phạm vi đo của cả hai máy.
