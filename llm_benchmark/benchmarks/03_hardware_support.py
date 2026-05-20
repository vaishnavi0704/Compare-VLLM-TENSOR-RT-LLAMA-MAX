"""
benchmarks/03_hardware_support.py

Detects and measures hardware utilisation:
  - NVIDIA CUDA
  - AMD ROCm
  - Apple Silicon (Metal)
  - CPU inference
  - Multi-GPU (single node)
  - Multi-node (detect only)
  - H100 / Hopper
"""

import sys, os, subprocess, shutil, platform
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.engines import ENGINES
from utils.client import chat_completion, is_engine_alive
from utils.metrics import gpu_memory_used_mb, tokens_per_second
from utils.report import header, section, result_row, save_json, ok, bad


# ── Hardware detection helpers ────────────────────────────────────────────────

def detect_gpus() -> dict:
    info = {"nvidia": [], "amd": [], "apple_silicon": False, "gpu_count": 0}
    # NVIDIA
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader"], text=True, timeout=5)
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                info["nvidia"].append({
                    "name":    parts[0] if len(parts) > 0 else "?",
                    "mem_mib": parts[1] if len(parts) > 1 else "?",
                    "driver":  parts[2] if len(parts) > 2 else "?",
                    "hopper":  "H100" in parts[0] or "H200" in parts[0],
                })
            info["gpu_count"] += len(info["nvidia"])
        except Exception:
            pass
    # AMD ROCm
    if shutil.which("rocm-smi"):
        try:
            out = subprocess.check_output(
                ["rocm-smi", "--showproductname"], text=True, timeout=5)
            for line in out.strip().splitlines():
                if "GPU" in line:
                    info["amd"].append(line.strip())
            info["gpu_count"] += len(info["amd"])
        except Exception:
            pass
    # Apple Silicon
    if platform.system() == "Darwin":
        try:
            hw = subprocess.check_output(
                ["system_profiler", "SPHardwareDataType"], text=True, timeout=5)
            if "Apple M" in hw:
                info["apple_silicon"] = True
        except Exception:
            pass
    return info


def detect_numa_nodes() -> int:
    if shutil.which("numactl"):
        try:
            out = subprocess.check_output(["numactl", "--hardware"], text=True, timeout=5)
            for line in out.splitlines():
                if line.startswith("available:"):
                    return int(line.split()[1])
        except Exception:
            pass
    return 1


# ── Per-engine tests ──────────────────────────────────────────────────────────

def test_basic_inference(cfg) -> dict:
    r = chat_completion(cfg, [{"role": "user", "content": "What is 1+1?"}], max_tokens=16)
    return {
        "reachable":  r["error"] is None,
        "latency_s":  r["total_s"],
        "error":      r["error"],
    }


def test_gpu_utilisation(cfg) -> dict:
    """Measure GPU memory before and after a forward pass."""
    before = gpu_memory_used_mb()
    r = chat_completion(cfg,
        [{"role": "user", "content": "Write a 200-word essay about the ocean."}],
        max_tokens=256)
    after = gpu_memory_used_mb()
    return {
        "gpu_mem_before_mb": before,
        "gpu_mem_after_mb":  after,
        "delta_mb":          round((after or 0) - (before or 0), 1),
        "tok_s":             tokens_per_second(r.get("tokens_out", 0), r["total_s"]),
        "error":             r["error"],
    }


def test_cpu_inference(cfg) -> dict:
    """
    Send a small request and check tokens/s.
    CPU-only engines (llama.cpp, MAX) should still return reasonable tok/s.
    """
    r = chat_completion(cfg,
        [{"role": "user", "content": "List 5 colours."}],
        max_tokens=40, temperature=0.0)
    return {
        "tok_s":   tokens_per_second(r.get("tokens_out", 0), r["total_s"]),
        "total_s": r["total_s"],
        "error":   r["error"],
    }


def test_multi_gpu_scaling(cfg, batch_sizes: list = [1, 4, 8]) -> dict:
    """
    Proxy for tensor parallelism / multi-GPU: compare throughput at
    different batch sizes. Good TP scaling → near-linear improvement.
    """
    from utils.client import batch_requests
    import time

    results = {}
    for bs in batch_sizes:
        prompts = ["Explain attention mechanism in one sentence."] * bs
        t0 = time.perf_counter()
        outs = batch_requests(cfg, prompts, max_tokens=64, n_threads=bs)
        elapsed = time.perf_counter() - t0
        total_tok = sum(o.get("tokens_out", 0) for o in outs if o and not o.get("error"))
        results[f"bs{bs}_tok_s"] = tokens_per_second(total_tok, elapsed)

    # scaling efficiency bs8 / bs1
    eff = round(results.get("bs8_tok_s", 0) / max(results.get("bs1_tok_s", 1), 0.01), 2)
    results["scaling_efficiency_8x"] = eff
    return results


def test_long_context_hw(cfg) -> dict:
    """128k context proxy — engine must not OOM."""
    # Use a moderate 8k prompt (actual 128k needs large model)
    big_context = ("The following is important background. " * 300 +
                   "What is the main topic of the above text?")
    r = chat_completion(cfg, [{"role": "user", "content": big_context}], max_tokens=64)
    return {
        "latency_s": r["total_s"],
        "ttft_s":    r["ttft_s"],
        "oom":       "out of memory" in (r["error"] or "").lower(),
        "error":     r["error"],
    }


TESTS = [
    ("Basic inference check",        test_basic_inference),
    ("GPU memory utilisation",        test_gpu_utilisation),
    ("CPU inference speed",           test_cpu_inference),
    ("Multi-GPU scaling proxy",       test_multi_gpu_scaling),
    ("Long-context 8k (OOM test)",    test_long_context_hw),
]


def run():
    header("03 · Hardware Support")

    hw = detect_gpus()
    print(f"  NVIDIA GPUs    : {len(hw['nvidia'])} — {[g['name'] for g in hw['nvidia']]}")
    print(f"  AMD ROCm GPUs  : {len(hw['amd'])}")
    print(f"  Apple Silicon  : {hw['apple_silicon']}")
    print(f"  NUMA nodes     : {detect_numa_nodes()}")
    print(f"  H100 present   : {any(g.get('hopper') for g in hw['nvidia'])}")

    all_results = {"hardware_detected": hw}

    for cfg in ENGINES:
        if not cfg.enabled:
            continue
        section(cfg.name)
        if not is_engine_alive(cfg):
            print(f"  Engine not reachable — skipping")
            continue

        engine_results = {}
        for test_name, test_fn in TESTS:
            try:
                res = test_fn(cfg)
                engine_results[test_name] = res
                dv = (res.get("tok_s") or res.get("delta_mb") or
                      res.get("scaling_efficiency_8x") or "ok")
                result_row(cfg.name, test_name, dv, res.get("error") is None)
            except Exception as e:
                result_row(cfg.name, test_name, f"exception: {e}", False)
                engine_results[test_name] = {"error": str(e)}

        all_results[cfg.name] = engine_results

    save_json("03_hardware_support", all_results)


if __name__ == "__main__":
    run()