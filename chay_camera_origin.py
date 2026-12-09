"""Chạy Camera-origin trên các file solver_input (mặc định: cả 120 bộ trong du_lieu/solver_inputs).

Giống lượt chạy 25/11/2026: đăng ký bộ đọc HEIC (pillow-heif) rồi gọi ma_nguon/run_camera_origin_fast_cpu_v2.py
với các mặc định hiện tại (laptop 8 luồng, Pi 4 luồng, chạy theo lô có pipeline).

Ví dụ:
  python chay_camera_origin.py --outputs ket_qua_moi/120_bo
  python chay_camera_origin.py --outputs ket_qua_moi/mot_anh --configs du_lieu/solver_inputs/IMG20261023121201__trees_1_2_3.json
  python chay_camera_origin.py --outputs ket_qua_moi/tung_anh --no-pipeline      (đo độ trễ từng ảnh)
"""
import argparse, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'ma_nguon'))

p = argparse.ArgumentParser()
p.add_argument('--outputs', required=True)
p.add_argument('--configs', nargs='*', help='mặc định: tất cả file trong du_lieu/solver_inputs')
args, extra = p.parse_known_args()
configs = args.configs or [str(x) for x in sorted((ROOT / 'du_lieu/solver_inputs').glob('*.json'))]

import pillow_heif
pillow_heif.register_heif_opener()
import run_camera_origin_fast_cpu_v2 as app
sys.argv = [str(ROOT / 'ma_nguon/run_camera_origin_fast_cpu_v2.py'), '--batch-configs', *configs, '--outputs', args.outputs, *extra]
sys.exit(app.main())
