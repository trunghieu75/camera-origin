# Camera-origin

Định vị camera không dùng GNSS từ **một ảnh**, ba cây mốc có tọa độ WGS-84 và tiêu cự cho trước: Depth Pro rút gọn INT8 cho độ sâu tại ba mốc, hiệu chỉnh tỷ lệ Huber, khớp Kabsch/SVD sang ENU; vị trí camera là vectơ tịnh tiến, chiều cao tự ước lượng. Chạy trên laptop CPU và Raspberry Pi 5 (4 GB).

*GNSS-free single-image camera localization with a reduced INT8 Depth Pro and Kabsch/SVD (CPU / Raspberry Pi 5). Documentation is in Vietnamese: see [README_VI.md](README_VI.md).*

## Nội dung

- Mã pipeline (`chay_camera_origin.py`, `run_*.py`, `src/`, `backends/`, `native/`), công cụ đánh giá và vẽ hình (`tools/`).
- Dữ liệu: 15 ảnh thực địa, 120 bộ 3 cây, 10 khung video (`du_lieu/`). Tọa độ cây và vị trí camera tham chiếu được chấm tay trên ảnh vệ tinh Google Maps; vị trí và chiều cao camera tham chiếu chỉ dùng để đánh giá.
- Kết quả đã đóng băng trước đánh giá (`ket_qua/`): Camera-origin (Pi 5, laptop), phương pháp tham khảo, P3P, ablation, video.

## Checkpoint

`checkpoints/depth_pro_fast_cut_active_qnnpack_int8.pt` (455 MB) vượt giới hạn 100 MB/file của GitHub nên được đăng ở mục **[Releases](../../releases)**. Tải về, đặt vào `checkpoints/`, rồi làm theo [README_VI.md](README_VI.md).

## Giấy phép bên thứ ba

`third_party/ml-depth-pro/` và checkpoint dẫn xuất từ trọng số Depth Pro thuộc Apple Inc., theo giấy phép trong `third_party/ml-depth-pro/LICENSE`.
