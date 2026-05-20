"""
benchmarks/01_performance_optimizations.py

Practically measures:
  - FlashAttention 2        → long-context latency improvement proxy
  - PagedAttention/KV cache → memory efficiency under high concurrency
  - Continuous batching     → throughput under mixed arrival rates
  - Speculative decoding    → tokens/s with vs without (if engine supports toggle)
  - Tensor parallelism      → multi-GPU throughput scaling
  - Pipeline parallelism    → latency with large models across GPUs
  - Prefix caching          → latency speedup on repeated system prompts
  - Dynamic SplitFuse       → mixed short+long request throughput
  - Chunked prefill         → TTFT with very long prompts
  - CUDA graph execution    → decode tokens/s on short outputs

Run: python benchmarks/01_performance_optimizations.py
"""

import sys, os, time, threading, statistics
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.engines import ENGINES, SYSTEM_PROMPT, LONG_PROMPT, SHORT_PROMPT
from utils.client import chat_completion, batch_requests, streaming_ttft, is_engine_alive
from utils.metrics import GPUPoller, summarize_latencies, tokens_per_second
from utils.report import header, section, result_row, save_json, ok, bad, warn


# ── helpers ──────────────────────────────────────────────────────────────────

def _msg(user_content: str, system: str = SYSTEM_PROMPT) -> list[dict]:
    return [{"role": "system", "content": system},
            {"role": "user",   "content": user_content}]

def _repeat(s: str, n: int) -> str:
    return (s + " ") * n


# ── individual tests ──────────────────────────────────────────────────────────

def test_flash_attention_proxy(cfg) -> dict:
    """
    Proxy: measure latency on a 2k-token input vs 256-token input.
    Engines with FA2 show sub-linear scaling.
    """
    short_prompt = _repeat("hello world", 50)          # ~100 tokens
    long_prompt  = _repeat("The transformer architecture is foundational.", 300)  # ~2k tokens

    r_short = chat_completion(cfg, _msg(short_prompt), max_tokens=64)
    r_long  = chat_completion(cfg, _msg(long_prompt),  max_tokens=64)

    if r_short["error"] or r_long["error"]:
        return {"status": "error", "detail": r_short["error"] or r_long["error"]}

    ratio = round(r_long["total_s"] / max(r_short["total_s"], 0.001), 2)
    # FA2 engines should stay < 4x for 20x token increase
    return {
        "short_latency_s": r_short["total_s"],
        "long_latency_s":  r_long["total_s"],
        "long/short_ratio": ratio,
        "fa2_likely": ratio < 5.0,
    }


def test_paged_attention_memory(cfg, n_concurrent: int = 16) -> dict:
    """
    PagedAttention allows more concurrent requests without OOM.
    We fire N concurrent requests and count how many succeed.
    """
    prompts = [LONG_PROMPT] * n_concurrent
    t0 = time.perf_counter()
    results = batch_requests(cfg, prompts, max_tokens=128, n_threads=n_concurrent)
    elapsed = time.perf_counter() - t0

    successes = sum(1 for r in results if r and not r["error"])
    return {
        "concurrent_requests": n_concurrent,
        "succeeded":           successes,
        "failed":              n_concurrent - successes,
        "total_s":             round(elapsed, 2),
        "pass_rate_pct":       round(100 * successes / n_concurrent, 1),
    }


def test_continuous_batching(cfg, n_requests: int = 20) -> dict:
    """
    Continuous batching: fire requests at random intervals and measure
    overall throughput tokens/s.
    """
    import random
    results_list = []
    t0 = time.perf_counter()

    def _fire(prompt):
        r = chat_completion(cfg, _msg(prompt), max_tokens=128)
        results_list.append(r)

    threads = []
    prompts = [SHORT_PROMPT, LONG_PROMPT[:200]] * (n_requests // 2)
    for p in prompts:
        time.sleep(random.uniform(0.01, 0.05))  # staggered arrivals
        t = threading.Thread(target=_fire, args=(p,))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()

    elapsed = time.perf_counter() - t0
    total_tokens = sum(r.get("tokens_out", 0) for r in results_list if r and not r.get("error"))
    return {
        "n_requests":  n_requests,
        "total_tokens_out": total_tokens,
        "elapsed_s":   round(elapsed, 2),
        "throughput_tok_s": tokens_per_second(total_tokens, elapsed),
    }


def test_speculative_decoding(cfg) -> dict:
    """
    Measure tokens/s on a greedy short generation.
    Engines with speculative decoding should show higher tok/s.
    We can't force it on/off via API, so this is an observational test.
    """
    prompt = "List the first 30 Fibonacci numbers, one per line."
    runs = []
    for _ in range(3):
        r = chat_completion(cfg, _msg(prompt), max_tokens=200, temperature=0.0)
        if not r["error"] and r["tokens_out"] > 0:
            runs.append(tokens_per_second(r["tokens_out"], r["total_s"]))
    if not runs:
        return {"status": "error"}
    return {
        "mean_tok_s": round(statistics.mean(runs), 2),
        "max_tok_s":  round(max(runs), 2),
        "runs": len(runs),
    }


def test_prefix_caching(cfg, n_repeats: int = 5) -> dict:
    """
    Prefix caching: send the same long system prompt repeatedly.
    2nd+ requests should be faster if prefix caching is active.
    """
    long_system = _repeat(
        "You are an expert AI assistant with deep knowledge of machine learning, "
        "distributed systems, and software engineering.", 20)
    question = "What is gradient descent?"

    latencies = []
    for i in range(n_repeats):
        r = chat_completion(
            cfg,
            [{"role": "system", "content": long_system},
             {"role": "user",   "content": question}],
            max_tokens=128,
        )
        if not r["error"]:
            latencies.append(r["total_s"])

    if len(latencies) < 2:
        return {"status": "error"}

    speedup = round(latencies[0] / latencies[-1], 2) if latencies[-1] > 0 else 1.0
    return {
        "first_request_s":    round(latencies[0], 4),
        "last_request_s":     round(latencies[-1], 4),
        "speedup_factor":     speedup,
        "prefix_cache_active": speedup > 1.3,
        "all_latencies_s":    [round(l, 4) for l in latencies],
    }


def test_chunked_prefill(cfg) -> dict:
    """
    Chunked prefill: measure TTFT on a very long prompt.
    Engines with chunked prefill should show lower TTFT.
    """
    # ~4k token prompt
    long_input = _repeat(
        "The attention mechanism in transformers allows the model to weigh "
        "the importance of different words in the input sequence.", 200)
    r = streaming_ttft(cfg, long_input, max_tokens=64)
    return {
        "prompt_approx_tokens": 4000,
        "ttft_s":  r["ttft_s"],
        "total_s": r["total_s"],
        "error":   r["error"],
    }


def test_cuda_graph_decode(cfg, n_runs: int = 5) -> dict:
    """
    CUDA graph execution reduces kernel-launch overhead on short decodes.
    Measure mean tokens/s on a short-output task.
    """
    prompt = "Say hello in 10 different languages, one per line."
    tok_rates = []
    for _ in range(n_runs):
        r = chat_completion(cfg, _msg(prompt), max_tokens=100, temperature=0.0)
        if not r["error"] and r["tokens_out"] > 0:
            tok_rates.append(tokens_per_second(r["tokens_out"], r["total_s"]))
    if not tok_rates:
        return {"status": "error"}
    return {
        "mean_tok_s":   round(statistics.mean(tok_rates), 2),
        "p95_tok_s":    round(sorted(tok_rates)[int(len(tok_rates)*0.95)-1], 2),
        "n_runs": n_runs,
    }


def test_tensor_parallelism_proxy(cfg) -> dict:
    """
    Tensor parallelism proxy: large batch throughput on wide model.
    If the engine is configured with TP > 1 this will outperform TP=1.
    """
    prompts = [LONG_PROMPT[:300]] * 8
    t0 = time.perf_counter()
    results = batch_requests(cfg, prompts, max_tokens=200, n_threads=8)
    elapsed = time.perf_counter() - t0
    total_tok = sum(r.get("tokens_out", 0) for r in results if r and not r.get("error"))
    return {
        "batch_size":      8,
        "total_tokens_out": total_tok,
        "elapsed_s":       round(elapsed, 2),
        "throughput_tok_s": tokens_per_second(total_tok, elapsed),
    }


def test_mixed_request_throughput(cfg) -> dict:
    """
    Dynamic SplitFuse / pipeline parallelism proxy:
    Mix of very short and very long requests fired concurrently.
    """
    short_prompts = [SHORT_PROMPT] * 10
    long_prompts  = [LONG_PROMPT[:400]] * 5
    all_prompts   = short_prompts + long_prompts
    import random; random.shuffle(all_prompts)

    t0 = time.perf_counter()
    results = batch_requests(cfg, all_prompts, max_tokens=256, n_threads=15)
    elapsed = time.perf_counter() - t0

    short_lats = []
    long_lats  = []
    for i, r in enumerate(results):
        if r and not r.get("error"):
            if all_prompts[i] == SHORT_PROMPT:
                short_lats.append(r["total_s"])
            else:
                long_lats.append(r["total_s"])

    return {
        "total_requests":       len(all_prompts),
        "elapsed_s":            round(elapsed, 2),
        "short_mean_latency_s": round(statistics.mean(short_lats), 3) if short_lats else None,
        "long_mean_latency_s":  round(statistics.mean(long_lats), 3)  if long_lats  else None,
    }


# ── main ─────────────────────────────────────────────────────────────────────

TESTS = [
    ("FlashAttention 2 proxy",         test_flash_attention_proxy),
    ("PagedAttention / KV memory",     test_paged_attention_memory),
    ("Continuous batching throughput", test_continuous_batching),
    ("Speculative decoding tok/s",     test_speculative_decoding),
    ("Prefix caching speedup",         test_prefix_caching),
    ("Chunked prefill TTFT",           test_chunked_prefill),
    ("CUDA graph decode tok/s",        test_cuda_graph_decode),
    ("Tensor parallelism proxy",       test_tensor_parallelism_proxy),
    ("Mixed request throughput",       test_mixed_request_throughput),
]

def run():
    header("01 · Performance Optimizations")
    all_results = {}

    for cfg in ENGINES:
        if not cfg.enabled:
            continue
        section(cfg.name)
        if not is_engine_alive(cfg):
            print(f"  {bad('✗')} Engine not reachable at {cfg.base_url} — skipping")
            continue

        engine_results = {}
        for test_name, test_fn in TESTS:
            try:
                res = test_fn(cfg)
                engine_results[test_name] = res
                # pick a display value
                dv = (res.get("throughput_tok_s") or res.get("mean_tok_s") or
                      res.get("ttft_s") or res.get("speedup_factor") or
                      res.get("pass_rate_pct") or "ok")
                passed = res.get("error") is None and "error" not in res
                result_row(cfg.name, test_name, dv, passed)
            except Exception as e:
                result_row(cfg.name, test_name, f"exception: {e}", False)
                engine_results[test_name] = {"error": str(e)}

        all_results[cfg.name] = engine_results

    save_json("01_performance_optimizations", all_results)


if __name__ == "__main__":
    run()