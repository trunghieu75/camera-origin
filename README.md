# Camera-origin: mã nguồn và dữ liệu cho bài báo (15 ảnh, 120 bộ 3 cây)

Định vị camera không dùng GNSS từ **một ảnh**, ba cây mốc có tọa độ WGS-84 và tiêu cự cho trước: Depth Pro rút gọn INT8 cho độ sâu tại ba mốc, hiệu chỉnh tỷ lệ Huber, khớp Kabsch/SVD sang hệ ENU; vị trí camera là vectơ tịnh tiến, chiều cao camera tự ước lượng. Chạy trên CPU laptop và Raspberry Pi 5 (4 GB).

## Bắt đầu nhanh

| Cần xem | Ở đâu |
|---|---|
| Chạy phương pháp | `chay_camera_origin.py` (xem mục Cài đặt và Chạy bên dưới) |
| Dữ liệu đầu vào | `du_lieu/` (15 ảnh, 120 bộ 3 cây, 10 khung video) |
| Kết quả dùng trong bài | `ket_qua/` (dự đoán đã khóa trước khi đánh giá, kết quả đánh giá) |
| Đánh giá, đối chứng, vẽ hình | `danh_gia/` |
| Mã nguồn | `ma_nguon/` |

Checkpoint Depth Pro INT8 (455 MB) nằm ở mục [Releases](https://github.com/trunghieu75/camera-origin/releases) của repo, không nằm trong mã.

## Thư mục

Gói chỉ chứa các file mà cấu hình hiện tại thực sự dùng. Danh sách được lấy bằng cách ghi lại mọi file được nạp khi chạy đủ 120 bộ, cộng với nhánh mã riêng của Pi 5. Bản trên Drive (thư mục `Code Camera origin`) có cùng mã nhưng xếp thư mục theo cách cũ (`tools/`, `src/`, `run_*.py`, `native/` nằm ở thư mục gốc); hai bản cho cùng kết quả (xem mục Kiểm chứng).

| Thư mục / file | Nội dung |
|---|---|
| `chay_camera_origin.py` | **File chạy chính** |
| `danh_gia/danh_gia_120_bo.py` | Đánh giá dự đoán so với vị trí camera tham chiếu |
| `danh_gia/chay_phuong_phap_tham_khao.py` | Chạy phương pháp tham khảo [11] trên cùng 120 bộ |
| `danh_gia/ve_hinh_bai_bao.py` | Vẽ Hình 5 và Hình 6 của bài từ `ket_qua/` |
| `danh_gia/ve_hinh_mat_bang.py` | Vẽ Hình 4 (mặt bằng ENU của D6_moi_1): `python danh_gia/ve_hinh_mat_bang.py . thu_muc_ra 8.0 6.8` (cần matplotlib) |
| `danh_gia/chay_p3p.py` | Đối chứng P3P cổ điển không dùng depth (cột P3P ở Bảng 4, Mục 4.4) |
| `danh_gia/ablation_cac_buoc.py`, `danh_gia/danh_gia_ablation.py` | Ablation từng thành phần (Bảng 6): tách các bậc a–e từ một lượt chạy, rồi đánh giá |
| `danh_gia/tham_khao_tieu_cu_khoa.py` | Chạy lại [11] với cùng tiêu cự khóa như Camera-origin (Mục 4.4) |
| `danh_gia/danh_gia_video.py` | Thử nghiệm bổ sung trên 10 khung video (Mục 4.6, Bảng 8) |
| `danh_gia/kiem_dinh_cap.py` | Kiểm định Wilcoxon theo cặp và khoảng tin cậy bootstrap theo ảnh (Mục 4.4) |
| `danh_gia/ablation_depth_pro_day_du.py` | Dòng Depth Pro đầy đủ FP32 ở Bảng 6: cùng hình học, đổi mạng độ sâu (dùng `ma_nguon/thu_vien/depth_pro_full_fp32_ablation.py`) |
| `ma_nguon/run_*.py` | Pipeline Camera-origin, được `chay_camera_origin.py` gọi (`run_camera_origin_fast_cpu_v2.py` là bản đang dùng) |
| `ma_nguon/thu_vien/` | Thư viện của pipeline: mạng độ sâu Depth Pro (`depth_pro_*`), hình học (tỷ lệ Huber, Kabsch, hướng đứng, ENU/GPS), chọn và kiểm tra nghiệm |
| `ma_nguon/backends/` | Phần chạy Depth Pro rút gọn dùng chung cho laptop và Pi 5 |
| `ma_nguon/native/` | Kernel C/C++ đã biên dịch sẵn (`.dll` cho laptop Windows, `.so` cho Pi 5) và mã nguồn của chúng |
| `ma_nguon/third_party/ml-depth-pro/` | Mã Depth Pro gốc của Apple (giấy phép trong `LICENSE`), dùng cho phương pháp tham khảo |
| `checkpoints/` | Nơi đặt checkpoint Depth Pro rút gọn INT8 (477 MB, tải ở mục Releases) |
| `du_lieu/anh/` | 15 ảnh gốc (11 JPEG, 4 HEIC) và 4 file `*_cpuRGB.png` (xem mục Ảnh HEIC) |
| `du_lieu/solver_inputs/` | 120 file đầu vào; mỗi file gồm 1 ảnh và 3 cây (pixel, GPS cây, focal) |
| `du_lieu/video_t3d6_t4d6/` | 10 khung 1920×1080 cắt từ 2 video (tầng 3 và tầng 4 nhà D6), đầu vào f = 1699 px, vị trí tham chiếu chỉ để đánh giá |
| `du_lieu/original_json/` | Dữ liệu gốc từng ảnh, gồm GPS camera tham chiếu, **chỉ dùng để đánh giá** |
| `ket_qua/` | Dự đoán đã cố định (kèm mã băm) và kết quả đánh giá dùng trong bài; `ket_qua/p3p/`, `ket_qua/ablation/`, `ket_qua/tham_khao_tieu_cu_khoa/` cho P3P, Bảng 6 và [11] với tiêu cự khóa |
| `ma_nguon/phuong_phap_tham_khao/` | Mã Colab của phương pháp tham khảo [11], để nguyên không sửa |

### Ý nghĩa `v2`, `v5` trong tên file

Đây là số thứ tự phiên bản của từng thành phần trong quá trình tối ưu tốc độ, không phải tên phương pháp. Mã gọi các file theo đúng tên này, nên giữ nguyên.

| Tên | Ý nghĩa |
|---|---|
| `run_camera_origin_fast_cpu_v2.py` | Bản 2 của pipeline CPU nhanh, là bản đang dùng |
| `pi5_int8_dot_v2` | Bản 2 của kernel nhân INT8 bằng lệnh SDOT trên Pi |
| `portable_int8_x86_v2` | Bản 2 của kernel nhân INT8 trên laptop x86 |
| `pi5_attention_f16_v5` | Bản 5 của kernel attention FP16 trên Pi |
| `..._20261114` (backend) | Ngày tạo backend |

## Môi trường đã kiểm chứng

| | Laptop | Raspberry Pi 5 (4 GB) |
|---|---|---|
| CPU | Ryzen 5 4600H, 8 luồng | Cortex-A76, 4 luồng |
| Hệ điều hành | Windows 11 | Debian ARM64 |
| Python | 3.9.13 | 3.12.16 |
| PyTorch | 2.8.0+cpu | 2.8.0+cpu |

Gói Python cần có: `numpy==2.0.2`, `timm==1.0.30`, `Pillow==11.3.0`, `opencv-python-headless==4.11.0.86`, `pillow-heif`, `psutil`, `torchvision` (bản đi cùng torch 2.8.0).

## Cài đặt từ GitHub

1. Tải mã: `git clone https://github.com/trunghieu75/camera-origin.git` (hoặc Code → Download ZIP), rồi vào thư mục `camera-origin`.
2. Tải checkpoint `depth_pro_fast_cut_active_qnnpack_int8.pt` (455 MB) ở mục Releases: https://github.com/trunghieu75/camera-origin/releases/download/v1.0/depth_pro_fast_cut_active_qnnpack_int8.pt và đặt vào `checkpoints/`. SHA-256: `f37ceb067a64b0a992797d3a1b14c6565feeccb3c0dd73912ec7b7e4a2a02259`.
3. Cài Python 3.9 (laptop) hoặc 3.12 (Pi 5), rồi cài gói:

```
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.0.2 timm==1.0.30 Pillow==11.3.0 opencv-python-headless==4.11.0.86 pillow-heif psutil
```

Kernel biên dịch sẵn trong `ma_nguon/native/` chỉ có cho Windows x86-64 (`.dll`) và Pi 5 ARM64 (`.so`); hai môi trường này là môi trường đã kiểm chứng.

## Chạy

Chạy từ trong thư mục `camera-origin`:

```
python chay_camera_origin.py --outputs ket_qua_moi/120_bo
```

- Chỉ chạy một bộ: thêm `--configs du_lieu/solver_inputs/IMG20261023121201__trees_1_2_3.json`.
- Đo độ trễ từng ảnh (không tính trước ảnh kế tiếp): thêm `--no-pipeline`.
- Kết quả nằm trong file `predictions_frozen_before_evaluation.json` của thư mục đầu ra. Bộ giải không đọc GPS hay chiều cao camera tham chiếu.

Đánh giá sau khi đã cố định dự đoán:

```
python danh_gia/danh_gia_120_bo.py ket_qua_moi/120_bo/predictions_frozen_before_evaluation.json danh_gia.json
```

Chạy lệnh đánh giá trên `ket_qua/camera_origin_pi5_120_bo/predictions_frozen_before_evaluation.json` sẽ cho lại đúng số trong bài: trung bình 4,03 m, trung vị 3,60 m, P25–P75 2,56–5,30 m, 86/120 bộ ≤ 5 m.

### Ảnh HEIC

pillow-heif trên laptop (0.15) và trên Pi (1.8.1) giải mã HEIC ra pixel hơi khác nhau. Vì vậy 28 file đầu vào của 4 ảnh HEIC trỏ tới `*_cpuRGB.png`. Đây là ảnh PNG không mất dữ liệu, chứa đúng pixel RGB mà laptop giải mã được. Lượt chạy 25/11 cũng làm như vậy, nên hai máy dùng cùng pixel. File HEIC gốc vẫn được giữ; phương pháp tham khảo đọc thẳng file HEIC này.

### Phương pháp tham khảo

Phương pháp này cần checkpoint Depth Pro đầy đủ của Apple (`depth_pro.pt`, khoảng 1,9 GB), không kèm trong gói. Tải file từ https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt, đặt vào `checkpoints/depth_pro.pt`, rồi chạy:

```
python danh_gia/chay_phuong_phap_tham_khao.py ket_qua_moi/tham_khao --threads 8
python danh_gia/chay_phuong_phap_tham_khao.py ket_qua_moi/tham_khao --evaluate
```

Lượt chạy này cần khoảng 8 GiB RAM và mất khoảng 65 s mỗi ảnh trên laptop. Không chạy được trên Pi 5. Mã Colab của [11] cần thêm gói `matplotlib`.

**[11] với tiêu cự khóa.** Mã [11] truyền tiêu cự EXIF của ảnh vào Depth Pro; tiêu cự này lệch khoảng 1% so với tiêu cự khóa của Camera-origin. Depth metric của Depth Pro tỷ lệ thuận với tiêu cự đầu vào, nên chạy lại với tiêu cự khóa chỉ cần quy đổi depth đã lưu (`ket_qua/phuong_phap_tham_khao_120_bo/depth_stage.json`) và tia, không cần `depth_pro.pt`:

```
python danh_gia/tham_khao_tieu_cu_khoa.py ket_qua_moi/tham_khao_tieu_cu_khoa
python danh_gia/danh_gia_120_bo.py ket_qua_moi/tham_khao_tieu_cu_khoa/predictions_frozen_before_evaluation.json danh_gia_tkk.json
```

Kết quả: sai số ngang TB 10,55 m (so với 10,73 m với tiêu cự EXIF), trung vị 6,45 m, 51/120 bộ ≤ 5 m.

**Kiểm định theo cặp** (`python danh_gia/kiem_dinh_cap.py ket_qua_moi/kiem_dinh_cap.json`, chỉ cần numpy): Camera-origin tốt hơn [11] ở 14/15 ảnh (Wilcoxon chính xác theo ảnh, p = 0,0009; KTC 95% bootstrap theo ảnh của hiệu trung bình 4,2–9,5 m) và tốt hơn P3P ở 15/15 ảnh (p = 0,0001; 11,0–19,1 m). 15 ảnh chỉ đến từ 3 vị trí chụp, nên đây là khác biệt nhất quán trên dữ liệu phát triển, chưa phải kiểm định trên cảnh mới.

### Đối chứng P3P

Không cần mạng, chạy trong vài giây:

```
python danh_gia/chay_p3p.py ket_qua_moi/p3p.json
python danh_gia/danh_gia_120_bo.py ket_qua_moi/p3p.json danh_gia_p3p.json
```

OpenCV `solveP3P` (thuật toán Gao 2003) trên đúng pixel, GPS mốc, focal và tâm ảnh của 120 bộ. Chỉ giữ nghiệm có cả ba mốc ở phía trước camera và trục lên của ảnh hướng lên, rồi chọn nghiệm có sai số chiếu lại nhỏ nhất; không nhập chiều cao. Kết quả: 111/120 bộ có nghiệm, sai số ngang TB 18,92 m, trung vị 8,98 m, 38 bộ ≤ 5 m, sai số cao TB 6,26 m.

### Ablation (Bảng 6)

Các bậc a–e được tách từ các file trung gian mà `chay_camera_origin.py` ghi cho từng bộ, bằng chính các hàm chọn nghiệm của pipeline, nên không cần chạy lại mạng:

```
python danh_gia/ablation_cac_buoc.py ket_qua_moi/120_bo ket_qua_moi/ablation.json
python danh_gia/danh_gia_ablation.py ket_qua_moi/ablation.json ket_qua_moi/ablation_danh_gia.json
```

Bậc e luôn trùng kết quả của `chay_camera_origin.py`; script tự kiểm tra điều này. Dòng Depth Pro đầy đủ cần `depth_pro.pt` (như phương pháp tham khảo) và khoảng 8 GiB RAM, mất khoảng 65 s mỗi ảnh trên laptop:

```
python danh_gia/ablation_depth_pro_day_du.py ket_qua_moi/depth_pro_day_du du_lieu/solver_inputs/*.json
python danh_gia/ablation_cac_buoc.py ket_qua_moi/depth_pro_day_du ket_qua_moi/fullfp32.json
python danh_gia/danh_gia_ablation.py ket_qua_moi/fullfp32.json ket_qua_moi/fullfp32_danh_gia.json
```

Script này tính bản đồ độ sâu đầy đủ một lần cho mỗi ảnh rồi dùng chung cho các bộ cây của ảnh đó, nên thời gian của nó không phải số đo độ trễ.

### Thử nghiệm bổ sung trên khung video (Mục 4.6)

10 khung tĩnh cắt từ 2 video (OPPO CPH2363, 1920×1080), mỗi khung xử lý như một ảnh đơn. Tiêu cự 1699 px lấy từ hiệu chuẩn bàn cờ, tâm ảnh ở giữa khung, không khử méo.

```
python chay_camera_origin.py --outputs ket_qua_moi/video --configs du_lieu/video_t3d6_t4d6/solver_inputs/*.json
python danh_gia/danh_gia_video.py ket_qua_moi/video/predictions_frozen_before_evaluation.json danh_gia_video.json
```

Kết quả (sai số ngang TB 10 khung): Camera-origin 4,86 m trên Pi 5 (trung vị 4,10 m) và 4,99 m trên laptop (trung vị 4,20 m), P3P 8,66 m. Kết quả laptop: `camera_origin_f1699_predictions_frozen_before_evaluation.json`; Pi 5: `camera_origin_f1699_pi5_predictions_frozen_before_evaluation.json` (đánh giá: `danh_gia_f1699.json`, `danh_gia_f1699_pi5.json`). Phương pháp chỉ dùng ảnh và mạng AI, không dùng cảm biến hay thiết bị ngoài. Ở 5/10 khung camera chúi 15–23° nên hướng đứng đo từ ảnh bị từ chối; đây là giới hạn hiện tại. Chi tiết: `ket_qua/video/KET_QUA_VIDEO.md`.

## Kernel trên laptop (Windows)

Ba kernel `portable_int8_x86*.dll` cần `libwinpthread-1.dll` (thư viện của MinGW/MSYS2). File này đã có sẵn trong `ma_nguon/native/`, và mã nạp nó từ đó, nên không cần cài MSYS2.

## Kernel trên Pi 5

`ma_nguon/native/` đã có sẵn 6 file `.so`, chép từ Pi ngày 30/11/2026 (Debian, GCC 14.2.0). Đó chính là các file đã dùng để ra kết quả trong bài.

| File | Dùng cho |
|---|---|
| `huber_scale_pi5.so` | Vòng lặp tỷ lệ Huber |
| `pi5_int8_dot.so`, `pi5_int8_dot_grouped.so`, `pi5_int8_dot_v2.so` | Nhân ma trận INT8 (SDOT) |
| `pi5_quantize_groups.so` | Lượng tử hóa đầu vào của các lớp |
| `pi5_attention_f16_v5.so` | Attention FP16 NEON (softmax vẫn tính FP32) |

Nếu Pi dùng hệ điều hành hoặc trình biên dịch khác, biên dịch lại trong thư mục `ma_nguon/`:

```
gcc -O2 -ffp-contract=off -fno-fast-math -shared -fPIC -o native/huber_scale_pi5.so native/huber_scale.c
g++ -O3 -march=armv8.2-a+dotprod -fopenmp -ffp-contract=off -shared -fPIC -o native/pi5_int8_dot.so native/pi5_int8_dot.cpp
g++ -O3 -march=armv8.2-a+dotprod -fopenmp -ffp-contract=off -shared -fPIC -o native/pi5_int8_dot_grouped.so native/pi5_int8_dot_grouped.cpp
g++ -O3 -march=armv8.2-a+dotprod -fopenmp -ffp-contract=off -shared -fPIC -o native/pi5_int8_dot_v2.so native/pi5_int8_dot_v2.cpp
g++ -O3 -march=armv8.2-a -fopenmp -ffp-contract=off -shared -fPIC -o native/pi5_quantize_groups.so native/pi5_quantize_groups.cpp
g++ -O3 -march=armv8.2-a+fp16 -fopenmp -ffp-contract=off -DPV_REG16 -DFAST_SOFTMAX -shared -fPIC -o native/pi5_attention_f16_v5.so native/pi5_attention_f16.cpp
```

Lệnh cuối (bản v5) đã được kiểm tra trên Pi: nó tạo ra file giống từng byte với `pi5_attention_f16_v5.so` đang dùng. Cờ `FAST_SOFTMAX` chỉ đổi cách tính hàm mũ (sai số tương đối khoảng 2e-6); softmax vẫn tính bằng FP32.

## Kiểm chứng

Các mục dưới đây ghi tên thư mục theo cấu trúc hiện tại. "Giống từng bit" nghĩa là vị trí camera giống hệt lượt chạy 120 bộ ngày 25/11, mà bài báo dùng.

- **Laptop, gói đã làm sạch:** chạy đủ 120 bộ bằng `chay_camera_origin.py`, cả 120/120 bộ giống từng bit.
- **Pi 5, gói đã làm sạch:** chạy đủ 120 bộ bằng `chay_camera_origin.py` với các file `.so` trong `native/`, cả 120/120 bộ giống từng bit, tổng thời gian 584 s.
- **Hình:** `danh_gia/ve_hinh_bai_bao.py` tạo lại Hình 5 và Hình 6 giống từng byte với hình trong bài; `danh_gia/ve_hinh_mat_bang.py` tạo lại Hình 4 giống từng byte (Python 3.11 có matplotlib).
- **Phương pháp tham khảo:** chỉ kiểm tra đường dẫn (đủ 15 ảnh, nạp được mã Colab), chưa chạy lại vì cần `depth_pro.pt`.
- **P3P (03/12/2026):** `danh_gia/chay_p3p.py` cho file dự đoán giống từng byte với `ket_qua/p3p/`, trên cả Python 3.9 và 3.11; đánh giá ra đúng số trong bài.
- **[11] với tiêu cự khóa, kiểm định (03/12/2026):** `danh_gia/tham_khao_tieu_cu_khoa.py` cho file dự đoán giống từng byte với `ket_qua/tham_khao_tieu_cu_khoa/` (Python 3.11 có matplotlib); `danh_gia/kiem_dinh_cap.py` cho đúng các số trong bài (Python 3.9).
- **Video (04/12/2026):** chạy 10 khung video trong gói (Python 3.9): 10/10 trùng với `ket_qua/video/`; `danh_gia/danh_gia_video.py` cho đúng số trong Bảng 8.
- **Video trên Pi 5 (09/12/2026):** chạy bản GitHub (commit `295ebea`) trên Pi 5: 10/10 khung được chấp nhận, sai số ngang TB 4,86 m, lệch laptop TB 0,24 m, khoảng 3,9 s/khung khi chạy liên tiếp. Chi tiết: `ket_qua/video/KET_QUA_VIDEO.md`.
- **Ablation (03/12/2026):** chạy lại `chay_camera_origin.py` trên laptop (421 s cho 120 bộ), rồi `danh_gia/ablation_cac_buoc.py`: cả 5 bậc của 120 bộ trùng tuyệt đối với `ket_qua/ablation/laptop_replay_frozen.json`. `danh_gia/ablation_depth_pro_day_du.py` đã chạy thử trong gói trên một bộ (D6_moi_1, cây 1-2-3) bằng Python 3.9: vị trí lệch 2×10⁻⁵ m so với lượt chạy đủ 120 bộ (Python 3.11) trong `ket_qua/ablation/fullfp32_*`, do khác phiên bản PyTorch; số trong bài lấy từ lượt đủ 120 bộ đó.

- **Sắp xếp lại thư mục (10/12/2026):** sau khi chuyển mã vào `ma_nguon/` và `danh_gia/`, chạy lại trên laptop: 120/120 bộ trùng từng chữ số với `ket_qua/camera_origin_laptop_120_bo/`, 10/10 khung video trùng với kết quả video của laptop (chạy với đường dẫn Python chỉ gồm repo này); trên Pi 5: 120/120 bộ trùng với `ket_qua/camera_origin_pi5_120_bo/` (592 s) và 10/10 khung trùng với kết quả video Pi; `danh_gia/` cho lại đúng P3P, [11] với tiêu cự khóa, kiểm định theo cặp, Hình 4–6 và số liệu 4,03 / 3,60 m / 86 bộ của Pi.

## Kết quả chính (120 bộ, sai số ngang)

| | Camera-origin, Pi 5 | Camera-origin, laptop | Phương pháp tham khảo [11] | P3P [12] |
|---|---:|---:|---:|---:|
| Có nghiệm | 120/120 | 120/120 | 120/120 | 111/120 |
| Trung bình | 4,03 m | 4,05 m | 10,73 m | 18,92 m |
| Trung vị | 3,60 m | 3,53 m | 6,45 m | 8,98 m |
| Số bộ ≤ 5 m | 86/120 | 83/120 | 50/120 | 38/120 |
| Chiều cao camera | Tự ước lượng (sai số TB 0,96 m) | Tự ước lượng | Được cấp sẵn | Không nhập (sai số TB 6,26 m) |

Ablation trên Pi 5 (sai số ngang TB): Kabsch với depth thô 5,88 m (109/120 bộ có nghiệm) → + tinh chỉnh depth 4,67 m → + ràng buộc hướng đứng 4,06 m (120/120) → + ứng viên tinh chỉnh có cổng 4,04 m → + hiệu chỉnh cosin 4,03 m. Cùng hình học trên laptop: mạng rút gọn 4,05 m, Depth Pro đầy đủ FP32 4,23 m.

Chi tiết từng bộ, thời gian và RAM nằm trong `ket_qua/`.
