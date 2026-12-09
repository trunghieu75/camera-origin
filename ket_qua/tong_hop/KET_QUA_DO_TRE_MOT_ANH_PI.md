# Pi 5: độ trễ xử lý một ảnh (không chạy chồng) — 30/11/2026

## Thiết lập

- **Phần cứng:** Raspberry Pi 5 (4 GB), khởi động từ USB (`/dev/sda2`).
  - Thẻ nhớ lạ trong khe đã được rút ra trước khi đo.
  - Mã băm của mã chạy (`0e4d2a16…`) và model INT8 (`f37ceb06…`) trùng với laptop.
- **Cấu hình:** mặc định hiện tại, 4 luồng, attention FP16 (420/420 lần gọi dùng kernel), thêm `--no-pipeline`.
- **Dữ liệu:** 15 ảnh, mỗi ảnh dùng bộ cây 1-2-3, cùng đầu vào với lượt 120 bộ ngày 25/11.
- **Nhiệt độ:** không bị giảm xung do nhiệt (0x0 trước và sau).
- **Ghi chú:** Pi vừa khởi động lại ngay trước khi đo.

## Kết quả

| | Giây/ảnh |
|---|---:|
| Trung bình 15 ảnh | 5,73 |
| Trung vị | **5,56** |
| Nhỏ nhất – lớn nhất | 4,91 – 8,20 |
| Nạp model (một lần, không tính ở trên) | 7,0 |

- **Ảnh chậm nhất:** IMG20261023121201 mất 8,20 s. Các ảnh khác nằm trong khoảng 4,9–6,1 s.
- **Kết quả không đổi:** 15/15 nghiệm được nhận. Vị trí trùng hoàn toàn với lượt chạy theo lô ngày 25/11 (chênh 0), vì chạy chồng ảnh không làm thay đổi kết quả.

## So sánh

| | Laptop (8 luồng) | Pi 5 (4 luồng) |
|---|---:|---:|
| Độ trễ một ảnh, trung vị | 3,71 s | **5,56 s** |
| Thông lượng khi chạy theo lô (120 bộ) | 3,12 s | 4,66 s |
| Phương pháp tham khảo, độ trễ một ảnh | 64,7 s | (không đo) |
