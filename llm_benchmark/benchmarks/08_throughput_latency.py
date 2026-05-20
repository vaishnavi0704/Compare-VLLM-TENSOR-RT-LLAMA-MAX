"""
benchmarks/08_throughput_latency.py

The most important benchmark — measures actual performance numbers:
  - Time To First Token (TTFT)     — latency responsiveness
  - Tokens per second (decode)     — generation speed
  - Throughput (requests/s)        — server capacity
  - Latency under load             — p50/p95/p99
  - Short vs long prompt scaling   — context sensitivity
  - CPU vs GPU routing             — hardware selection
  - Goodput (successful tok/s)     — accounting for errors

Methodology:
  1. Warmup: 5 requests discarded
  2. Measurement: configurable N runs per scenario
  3. Reporting: min/mean/median/p95/p99/max
"""

import sys, os, time, statistics, threading
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.engines import ENGINES, SHORT_PROMPT, MEDIUM_PROMPT, LONG_PROMPT
from utils.client import chat_completion, batch_requests, streaming_ttft, is_engine_alive
from utils.metrics import tokens_per_second, summarize_latencies, GPUPoller
from utils.report import header, section, result_row, save_json, bold

N_WARMUP   = 3    # warmup requests (discarded)
N_MEASURE  = 10   # measurement requests per scenario


def _msg(user: str) -> list[dict]:
    return [{"role": "user", "content": user}]


def warmup(cfg, n: int = N_WARMUP):
    for _ in range(n):
        chat_completion(cfg, _msg("Hello."), max_tokens=8)


# ── Scenario 1: TTFT ─────────────────────────────────────────────────────────

def bench_ttft(cfg, n: int = N_MEASURE) -> dict:
    """Time-to-first-token via streaming, across short/medium/long prompts."""
    results = {}
    for label, prompt in [("short", SHORT_PROMPT),
                           ("medium", MEDIUM_PROMPT),
                           ("long", LONG_PROMPT[:800])]:
        ttfts = []
        for _ in range(n):
            r = streaming_ttft(cfg, prompt, max_tokens=64)
            if not r["error"]:
                ttfts.append(r["ttft_s"])
        stats = summarize_latencies(ttfts)
        results[f"ttft_{label}"] = stats
    return results


# ── Scenario 2: Decode speed (tokens/s) ──────────────────────────────────────

def bench_decode_throughput(cfg, n: int = N_MEASURE) -> dict:
    """Measure decode tokens/s for various output lengths."""
    results = {}
    for label, prompt, max_tok in [
        ("short_out",  "List 5 animals.",                    50),
        ("medium_out", "Explain gradient descent.",          200),
        ("long_out",   LONG_PROMPT,                          512),
    ]:
        tok_rates, latencies = [], []
        for _ in range(n):
            r = chat_completion(cfg, _msg(prompt), max_tokens=max_tok, temperature=0.0)
            if not r["error"] and r.get("tokens_out", 0) > 0:
                tok_rates.append(tokens_per_second(r["tokens_out"], r["total_s"]))
                latencies.append(r["total_s"])
        results[label] = {
            "mean_tok_s":    round(statistics.mean(tok_rates), 2) if tok_rates else 0,
            "max_tok_s":     round(max(tok_rates), 2) if tok_rates else 0,
            "mean_latency_s": round(statistics.mean(latencies), 3) if latencies else 0,
        }
    return results


# ── Scenario 3: Concurrency throughput ───────────────────────────────────────

def bench_concurrency(cfg) -> dict:
    """Requests/s and tok/s at different concurrency levels."""
    results = {}
    prompt = "Explain what is a neural network in 2 sentences."
    for n_concurrent in [1, 4, 8, 16]:
        prompts = [prompt] * n_concurrent
        t0 = time.perf_counter()
        outs = batch_requests(cfg, prompts, max_tokens=80, n_threads=n_concurrent)
        elapsed = time.perf_counter() - t0
        ok = [o for o in outs if o and not o.get("error")]
        total_tok = sum(o.get("tokens_out", 0) for o in ok)
        rps = round(len(ok) / elapsed, 2)
        tok_s = tokens_per_second(total_tok, elapsed)
        results[f"c{n_concurrent}"] = {
            "rps":           rps,
            "throughput_tok_s": tok_s,
            "success_rate":  round(100 * len(ok) / n_concurrent, 1),
        }
    return results


# ── Scenario 4: Latency under sustained load ──────────────────────────────────

def bench_latency_under_load(cfg, duration_s: int = 20, rps: float = 2.0) -> dict:
    """
    Send requests at a target RPS for `duration_s` seconds.
    Collect latencies and compute percentiles.
    """
    interval = 1.0 / rps
    latencies = []
    errors = 0
    stop_time = time.perf_counter() + duration_s
    lock = threading.Lock()

    def _fire():
        nonlocal errors
        r = chat_completion(cfg, _msg("What is AI?"), max_tokens=40)
        if r["error"]:
            with lock: errors += 1
        else:
            with lock: latencies.append(r["total_s"])

    threads = []
    while time.perf_counter() < stop_time:
        t = threading.Thread(target=_fire)
        t.start()
        threads.append(t)
        time.sleep(interval)

    for t in threads:
        t.join(timeout=60)

    stats = summarize_latencies(latencies)
    return {
        "target_rps":     rps,
        "duration_s":     duration_s,
        "requests_sent":  len(threads),
        "errors":         errors,
        **stats,
    }


# ── Scenario 5: Memory pressure ───────────────────────────────────────────────

def bench_memory_pressure(cfg, n_long: int = 8) -> dict:
    """Fire N long-output requests simultaneously — stress KV cache."""
    prompts = [LONG_PROMPT] * n_long
    poller = GPUPoller(interval_s=0.3)
    poller.start()
    t0 = time.perf_counter()
    results = batch_requests(cfg, prompts, max_tokens=512, n_threads=n_long)
    elapsed = time.perf_counter() - t0
    poller.stop()

    ok = [r for r in results if r and not r.get("error")]
    total_tok = sum(r.get("tokens_out", 0) for r in ok)
    return {
        "n_concurrent_long_reqs": n_long,
        "succeeded":              len(ok),
        "elapsed_s":              round(elapsed, 2),
        "throughput_tok_s":       tokens_per_second(total_tok, elapsed),
        "peak_gpu_mem_mb":        poller.peak_mb,
        "mean_gpu_mem_mb":        poller.mean_mb,
    }


# ── Scenario 6: Token budget comparison ──────────────────────────────────────

def bench_cost_efficiency(cfg) -> dict:
    """
    Efficiency = output_tokens / (wall_clock_seconds * gpu_mem_gb)
    Lower GPU mem + higher tok/s = better ROI.
    """
    from utils.metrics import gpu_memory_used_mb
    r = chat_completion(cfg, _msg(MEDIUM_PROMPT), max_tokens=300, temperature=0.0)
    tok_s = tokens_per_second(r.get("tokens_out", 0), r["total_s"])
    gpu_mb = gpu_memory_used_mb() or 1
    efficiency = round(tok_s / (gpu_mb / 1000), 3)   # tok/s per GB
    return {
        "tok_s":            tok_s,
        "gpu_mem_mb":       gpu_mb,
        "tok_per_s_per_gb": efficiency,
        "error":            r["error"],
    }


TESTS = [
    ("TTFT (short/medium/long)",       bench_ttft),
    ("Decode throughput tok/s",        bench_decode_throughput),
    ("Concurrency scaling (1→16)",     bench_concurrency),
    ("Latency under 2 RPS × 20s",      bench_latency_under_load),
    ("Memory pressure (8 long reqs)",  bench_memory_pressure),
    ("Cost efficiency (tok/s / GB)",   bench_cost_efficiency),
]


def run():
    header("08 · Throughput & Latency")
    all_results = {}

    for cfg in ENGINES:
        if not cfg.enabled:
            continue
        section(cfg.name)
        if not is_engine_alive(cfg):
            print("  Engine not reachable — skipping")
            continue

        print(f"  Warming up ({N_WARMUP} requests) …")
        warmup(cfg)

        engine_results = {}
        for test_name, test_fn in TESTS:
            try:
                print(f"  Running: {test_name} …")
                res = test_fn(cfg)
                engine_results[test_name] = res
                # pick best display value
                if "mean_tok_s" in str(res):
                    for v in res.values():
                        if isinstance(v, dict) and "mean_tok_s" in v:
                            dv = f"{v['mean_tok_s']} tok/s"
                            break
                    else:
                        dv = "ok"
                elif "mean_s" in res:
                    dv = f"p95={res.get('p95_s')}s"
                elif "throughput_tok_s" in res:
                    dv = f"{res['throughput_tok_s']} tok/s"
                else:
                    dv = "ok"
                result_row(cfg.name, test_name, dv, res.get("error") is None)
            except Exception as e:
                result_row(cfg.name, test_name, f"exception: {e}", False)
                engine_results[test_name] = {"error": str(e)}

        all_results[cfg.name] = engine_results

    save_json("08_throughput_latency", all_results)


if __name__ == "__main__":
    run()