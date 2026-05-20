"""
utils/metrics.py — GPU / CPU / memory measurement helpers.
"""

import time
import threading
import subprocess
import shutil
from typing import Optional


def gpu_memory_used_mb() -> Optional[float]:
    """Return GPU VRAM used in MB via nvidia-smi, or None if unavailable."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=5
        )
        vals = [float(x.strip()) for x in out.strip().splitlines() if x.strip()]
        return sum(vals)
    except Exception:
        return None


def cpu_ram_used_mb() -> float:
    """Return process + children RSS in MB."""
    try:
        import psutil
        proc = psutil.Process()
        return proc.memory_info().rss / 1e6
    except ImportError:
        return 0.0


class GPUPoller:
    """Background thread that polls GPU memory every `interval_s` seconds."""
    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self._samples: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join()

    def _run(self):
        while not self._stop.is_set():
            val = gpu_memory_used_mb()
            if val is not None:
                self._samples.append(val)
            time.sleep(self.interval_s)

    @property
    def peak_mb(self) -> Optional[float]:
        return max(self._samples) if self._samples else None

    @property
    def mean_mb(self) -> Optional[float]:
        return sum(self._samples) / len(self._samples) if self._samples else None


def tokens_per_second(tokens_out: int, elapsed_s: float) -> float:
    if elapsed_s <= 0:
        return 0.0
    return round(tokens_out / elapsed_s, 2)


def percentile(data: list[float], p: float) -> float:
    if not data:
        return 0.0
    sorted_d = sorted(data)
    idx = max(0, int(len(sorted_d) * p / 100) - 1)
    return sorted_d[idx]


def summarize_latencies(latencies: list[float]) -> dict:
    if not latencies:
        return {}
    return {
        "min_s":    round(min(latencies), 4),
        "mean_s":   round(sum(latencies) / len(latencies), 4),
        "median_s": round(percentile(latencies, 50), 4),
        "p95_s":    round(percentile(latencies, 95), 4),
        "p99_s":    round(percentile(latencies, 99), 4),
        "max_s":    round(max(latencies), 4),
    }