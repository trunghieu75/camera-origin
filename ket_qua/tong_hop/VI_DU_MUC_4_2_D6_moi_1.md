# Số liệu cho ví dụ mục 4.2: D6_moi_1 (IMG20261023121201), bộ cây 1-2-3

**Nguồn số liệu:**
- Camera-origin: lượt Pi 5 ngày 25/11/2026, trong `outputs/retest_all_landmarks_pi_20261125/cpu_v2_fresh_all_triples/083_IMG20261023121201__trees_1_2_3/`.
- Phương pháp tham khảo: `outputs/reference_nls_120_20261127/`.

**Đầu vào:**
- Ảnh 8192×6144, focal cấp sẵn 6215,0 px.
- Bộ cây 1-2-3 là bộ mặc định (3 cây đầu trong file JSON), không chọn theo sai số. Bộ này tình cờ cũng là bộ tốt nhất của ảnh này trong 10 bộ.
- Chiều cao tham chiếu 12,92 m chỉ dùng để đối soát.

## Bảng: pixel, ENU và độ sâu (Pi 5)

z là trung vị 7×7 của depth mạng; z′ là depth của nghiệm được chọn (z × hệ số tinh chỉnh tương đối).

| Mốc | Pixel (u, v) | ENU (E, N) (m) | z (m) | z′ (m) | Chất lượng |
|---|---|---|---:|---:|---|
| A (cây 1) | (675; 4475) | (0,000; 0,000) | 3,5907 | 3,5116 | CLEAN |
| B (cây 2) | (1920; 4010) | (19,754; −3,543) | 4,8524 | 4,8729 | CLEAN |
| C (cây 3) | (3490; 3855) | (26,824; −18,379) | 5,4860 | 5,5859 | CLEAN |

## Tỷ lệ Huber và khoảng cách theo cặp

- **Tỷ lệ theo từng cặp:** s_AB = 14,5292; s_AC = 13,0186; s_BC = 12,0554.
- **Tỷ lệ Huber chung:** 13,1278.
- **Độ phân tán** (max − min)/median = 19,0%.

| Cặp | Khoảng cách thực địa (m) | s·d (m) | Sai lệch (m) |
|---|---:|---:|---:|
| AB | 20,069 | 18,133 | 1,936 |
| AC | 32,516 | 32,789 | 0,273 |
| BC | 16,434 | 17,896 | 1,462 |

## Nghiệm

- **Nhánh được chọn:** nghiệm gốc (`joint_original`). Nhánh hiệu chỉnh cự ly không được chọn.
- **Camera-origin trên Pi 5:**
  - ENU = (−45,632; −23,943; 12,282) m.
  - GPS = (21,004197747; 105,842993098).
  - RMSE đăng ký 3 cây 0,951 m, phần dư từng cây 0,702 / 1,300 / 0,730 m.
  - Kiểm tra hình học đạt (GEOMETRY_CHECKS_PASSED). Chênh hướng đứng so với ảnh 0,02°.
- **Sai số so với tham chiếu** (camera tham chiếu ở ENU (−44,914; −21,233)):
  - Pi 5: ngang 2,803 m, cao 0,638 m (Up ước lượng 12,282 m so với 12,92 m).
  - Laptop: ngang 2,794 m, cao 0,641 m.
- **Thời gian trên Pi:** 5,00 s cho yêu cầu này (chạy theo lô).
- **Độ nhạy theo nhiễu pixel/depth** (512 mẫu): dịch chuyển ngang P50 = 6,85 m, P95 = 19,26 m. Đây chỉ là chỉ số độ nhạy, không phải cận sai số.

## Phương pháp tham khảo trên cùng đầu vào

- Depth Pro đầy đủ, focal dự đoán 6153,5 px.
- Depth tại ba cây: 2,726 / 3,830 / 4,339 m.
- Hệ số cosin s = 16,700.
- **Được cấp chiều cao H = 12,92 m.**
- Nghiệm ENU = (−44,862; −24,571; 12,92) m, sai số ngang **3,339 m**.

## Hình

`outputs/vi_du_chon_3_cay_20261125/vi_du_D6_moi_1_cay_1_2_3.png`: ảnh với 5 cây, 3 cây 1-2-3 được đánh dấu.
