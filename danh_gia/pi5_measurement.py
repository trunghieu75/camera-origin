"""Read-only hardware/RAM telemetry; no desktop-to-Pi performance conversion."""
import ctypes
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
import time


def parse_kib(text):
    result = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0].endswith(':') and parts[2] == 'kB':
            result[parts[0][:-1]] = int(parts[1]) * 1024
    return result


def memory_sample(proc=Path('/proc')):
    if (proc / 'meminfo').is_file():
        system = parse_kib((proc / 'meminfo').read_text())
        process = parse_kib((proc / 'self/status').read_text())
        return {'rss_bytes': process.get('VmRSS'), 'peak_rss_bytes': process.get('VmHWM'),
                'process_swap_bytes': process.get('VmSwap'), 'total_ram_bytes': system.get('MemTotal'),
                'available_ram_bytes': system.get('MemAvailable'),
                'system_swap_used_bytes': system.get('SwapTotal', 0) - system.get('SwapFree', 0)}
    if sys.platform == 'win32':
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD),
                        *[(n, ctypes.c_size_t) for n in ('peak', 'rss', 'a', 'b', 'c', 'd', 'page', 'peakpage')]]
        info = Counters(); info.cb = ctypes.sizeof(info)
        kernel = ctypes.WinDLL('kernel32'); kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL('psapi')
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(info), info.cb):
            return {'rss_bytes': info.rss, 'peak_rss_bytes': info.peak,
                    'process_swap_bytes': None, 'total_ram_bytes': None, 'available_ram_bytes': None,
                    'system_swap_used_bytes': None}
    return {k: None for k in ('rss_bytes', 'peak_rss_bytes', 'process_swap_bytes', 'total_ram_bytes',
                              'available_ram_bytes', 'system_swap_used_bytes')}


def hardware_identity():
    model_file = Path('/proc/device-tree/model')
    model = model_file.read_bytes().decode(errors='replace').strip('\0') if model_file.is_file() else None
    machine = platform.machine().lower()
    return {'platform': platform.platform(), 'machine': machine, 'board_model': model,
            'logical_cpu_count': os.cpu_count(), 'python': sys.version,
            'actual_pi5_arm64': bool(model and 'Raspberry Pi 5' in model and machine in ('aarch64', 'arm64')),
            'desktop_thread_limit_is_pi_emulation': False}


def thermal_snapshot():
    zones = []
    for zone in Path('/sys/class/thermal').glob('thermal_zone*'):
        try:
            zones.append({'type': (zone / 'type').read_text().strip(),
                          'temperature_c': int((zone / 'temp').read_text().strip()) / 1000})
        except (OSError, ValueError):
            pass
    throttled = None
    executable = shutil.which('vcgencmd')
    if executable:
        try:
            result = subprocess.run([executable, 'get_throttled'], capture_output=True, text=True, timeout=3)
            if result.returncode == 0:
                throttled = result.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
    return {'thermal_zones': zones, 'vcgencmd_get_throttled': throttled}


class MemoryRecorder:
    """Sample own RSS, plus OS high-water mark; missing swap values stay unknown."""
    def __init__(self, path, interval=.5):
        if interval <= 0:
            raise ValueError('Positive telemetry interval required')
        self.path = Path(path)
        self.interval = interval
        self.stop_event = threading.Event()
        self.thread = None
        self.phase = 'initialization'
        self.rows = []
        self.error = None

    def _sample(self):
        row = {'monotonic_seconds': time.perf_counter(), 'phase': self.phase, **memory_sample()}
        self.rows.append(row)
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row) + '\n')

    def _loop(self):
        try:
            while not self.stop_event.wait(self.interval):
                self._sample()
        except Exception as error:
            self.error = type(error).__name__ + ': ' + str(error)

    def start(self):
        self._sample()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def finish(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        self._sample()
        def maximum(key):
            values = [r[key] for r in self.rows if r[key] is not None]
            return max(values) if values else None
        def minimum(key):
            values = [r[key] for r in self.rows if r[key] is not None]
            return min(values) if values else None
        return {'peak_rss_bytes_os': maximum('peak_rss_bytes'), 'peak_rss_bytes_sampled': maximum('rss_bytes'),
                'maximum_process_swap_bytes': maximum('process_swap_bytes'),
                'minimum_available_ram_bytes': minimum('available_ram_bytes'),
                'sample_count': len(self.rows), 'interval_seconds': self.interval, 'telemetry_error': self.error,
                'scope': 'Current process RSS; no hard RAM limit; interval samples can miss short peaks; OS HWM retained.'}


def latency_summary(values):
    import math
    values = sorted(float(x) for x in values)
    if not values or any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError('Positive finite measured latencies required')
    def percentile(q):
        position = q * (len(values) - 1)
        lower = int(position)
        return values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (position - lower)
    return {'count': len(values), 'median_seconds': percentile(.5), 'p95_seconds': percentile(.95),
            'serial_service_fps': len(values) / sum(values), 'all_requests_under_one_second': max(values) <= 1,
            'all_requests_under_30fps_deadline': max(values) <= 1 / 30,
            'video_pipeline_certified': False}
