# Thời gian xử lý một ảnh, cùng số luồng (laptop, 8 luồng) — 27/11/2026

## Điều kiện đo

- **Máy:** laptop AMD Ryzen 5 4600H, CPU, 8 luồng cho cả hai phương pháp.
- **Không chạy chồng:** mỗi ảnh xử lý xong mới sang ảnh kế.
- **Hai lượt chạy nối tiếp nhau**, không chạy song song việc nặng nào khác.
- **Ảnh:** 15 ảnh, mỗi ảnh dùng bộ cây 1-2-3.
  - Camera-origin đọc bản PNG có cùng pixel với 4 ảnh iPhone, vì môi trường chạy của nó không đọc được HEIC.
  - Phương pháp tham khảo đọc HEIC gốc như mã của nó.
- **Không tính thời gian nạp model** ở cả hai bên.

## Kết quả

| | Tham khảo: Depth Pro đầy đủ FP32 + NLS (mã Colab) | Camera-origin (mặc định hiện tại) |
|---|---:|---:|
| Thời gian TB mỗi ảnh (ảnh 2–15) | **65,2 s** | **3,66 s** |
| Trung vị | 64,7 s | 3,71 s |
| Nhỏ nhất – lớn nhất | 63,2 – 85,5 s (ảnh đầu tiên chậm nhất) | 3,10 – 4,20 s |
| Phần giải hình học | 0,8 ms | (đã gồm trong 3,66 s) |

- **Camera-origin nhanh hơn khoảng 18 lần** trên cùng máy, cùng 8 luồng, cùng chế độ một ảnh.
- Thời gian của Camera-origin gồm mạng depth, Up, hình học, chọn nghiệm và ghi file.
- Thời gian của phương pháp tham khảo gồm đọc ảnh, thu về 2048 px và suy luận Depth Pro. Bước giải NLS chỉ khoảng 1 ms nên không đáng kể.
- Kết quả vị trí của phương pháp tham khảo ở 8 luồng trùng hoàn toàn với lượt 6 luồng (chênh 0), nên sai số 120 bộ không đổi.
- Chế độ chạy theo lô của Camera-origin (3,12 s/ảnh) thấp hơn số trên vì chạy chồng ảnh. Số 3,66 s là độ trễ khi xử lý một ảnh đơn lẻ.
