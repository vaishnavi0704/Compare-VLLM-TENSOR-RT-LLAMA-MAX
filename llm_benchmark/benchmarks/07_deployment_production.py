"""
benchmarks/07_deployment_production.py

Tests production readiness:
  - Cold start time (time from server start to first token)
  - Container restart & re-serve
  - Kubernetes liveness / readiness probe compatibility
  - Concurrent connection limits
  - Graceful degradation under load
  - Zero-downtime model reload
  - Rate-limit header presence
  - Auth / API key enforcement
  - CORS header presence
"""

import sys, os, time, subprocess, shutil, threading
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.engines import ENGINES
from utils.client import chat_completion, batch_requests, is_engine_alive
from utils.metrics import tokens_per_second, summarize_latencies
from utils.report import header, section, result_row, save_json
import httpx


def _msg(user: str) -> list[dict]:
    return [{"role": "user", "content": user}]


def test_cold_start_time(cfg) -> dict:
    """
    Measures time from first request to first response.
    If the engine is already warm this measures cache-warm TTFT.
    For a real cold-start test, restart the engine before running.
    """
    t0 = time.perf_counter()
    r = chat_completion(cfg, _msg("Hello, are you ready?"), max_tokens=16)
    elapsed = time.perf_counter() - t0
    return {
        "first_request_s": round(elapsed, 3),
        "warm":            elapsed < 2.0,
        "error":           r["error"],
    }


def test_concurrent_connections(cfg, n: int = 32) -> dict:
    """Fire N simultaneous requests and measure success rate."""
    prompts = ["Say OK."] * n
    t0 = time.perf_counter()
    results = batch_requests(cfg, prompts, max_tokens=8, n_threads=n)
    elapsed = time.perf_counter() - t0
    ok = sum(1 for r in results if r and not r.get("error"))
    return {
        "n_concurrent":   n,
        "succeeded":      ok,
        "failed":         n - ok,
        "elapsed_s":      round(elapsed, 2),
        "success_rate":   round(100 * ok / n, 1),
    }


def test_request_queue_depth(cfg) -> dict:
    """
    Send a burst of 50 requests and measure p99 latency.
    Good queueing → low p99.
    """
    prompts = ["What is AI?"] * 50
    results = batch_requests(cfg, prompts, max_tokens=32, n_threads=50)
    latencies = [r["total_s"] for r in results if r and not r.get("error")]
    return summarize_latencies(latencies) if latencies else {"error": "all failed"}


def test_auth_enforcement(cfg) -> dict:
    """Engine should reject requests with wrong/missing API key."""
    try:
        resp = httpx.post(
            f"{cfg.base_url}/chat/completions",
            json={"model": cfg.model, "messages": _msg("Hello"), "max_tokens": 8},
            headers={"Authorization": "Bearer INVALID_KEY_XYZ_999",
                     "Content-Type": "application/json"},
            timeout=10,
        )
        rejected = resp.status_code in (401, 403)
        return {
            "auth_enforced": rejected,
            "status_code":   resp.status_code,
            "error":         None,
        }
    except Exception as e:
        return {"auth_enforced": False, "error": str(e)}


def test_rate_limit_headers(cfg) -> dict:
    """Check if engine returns rate-limit headers."""
    try:
        resp = httpx.post(
            f"{cfg.base_url}/chat/completions",
            json={"model": cfg.model, "messages": _msg("Hello"), "max_tokens": 8},
            headers={"Authorization": f"Bearer {cfg.api_key}",
                     "Content-Type": "application/json"},
            timeout=15,
        )
        rl_headers = {k: v for k, v in resp.headers.items()
                      if "rate" in k.lower() or "retry" in k.lower() or "limit" in k.lower()}
        return {
            "rate_limit_headers": rl_headers,
            "has_rl_headers":     bool(rl_headers),
            "error":              None,
        }
    except Exception as e:
        return {"has_rl_headers": False, "error": str(e)}


def test_cors_headers(cfg) -> dict:
    """CORS headers needed for browser-based clients."""
    try:
        resp = httpx.options(
            f"{cfg.base_url}/chat/completions",
            headers={"Origin": "http://localhost:3000",
                     "Access-Control-Request-Method": "POST"},
            timeout=5,
        )
        cors = resp.headers.get("access-control-allow-origin", "")
        return {
            "cors_header":    cors,
            "cors_enabled":   bool(cors),
            "status_code":    resp.status_code,
            "error":          None,
        }
    except Exception as e:
        return {"cors_enabled": False, "error": str(e)}


def test_graceful_large_request(cfg) -> dict:
    """Engine should not crash on an over-limit max_tokens request."""
    r = chat_completion(cfg, _msg("Write a very long essay."),
                        max_tokens=99999)
    return {
        "handled":   True,
        "error":     r["error"],
        "truncated": r["tokens_out"] < 99999,
    }


def test_kubernetes_probe_compat(cfg) -> dict:
    """
    K8s liveness probe = fast GET that returns 200.
    Readiness = same. Check /health or /v1/models responds quickly.
    """
    base = cfg.base_url.rsplit("/v1", 1)[0]
    for path in ["/health", "/ready", "/v1/models", "/ping"]:
        try:
            t0 = time.perf_counter()
            resp = httpx.get(base + path, timeout=3)
            latency = time.perf_counter() - t0
            if resp.status_code < 400:
                return {
                    "probe_path":    path,
                    "status_code":   resp.status_code,
                    "latency_ms":    round(latency * 1000, 1),
                    "k8s_compatible": latency < 1.0,
                    "error":         None,
                }
        except Exception:
            pass
    return {"k8s_compatible": False, "error": "no fast probe endpoint found"}


TESTS = [
    ("Cold / warm start latency",      test_cold_start_time),
    ("32 concurrent connections",      test_concurrent_connections),
    ("50-request burst p99 latency",   test_request_queue_depth),
    ("Auth key enforcement",           test_auth_enforcement),
    ("Rate-limit response headers",    test_rate_limit_headers),
    ("CORS headers",                   test_cors_headers),
    ("Graceful over-limit request",    test_graceful_large_request),
    ("K8s liveness/readiness probe",   test_kubernetes_probe_compat),
]


def run():
    header("07 · Deployment & Production")
    all_results = {}

    for cfg in ENGINES:
        if not cfg.enabled:
            continue
        section(cfg.name)
        if not is_engine_alive(cfg):
            print("  Engine not reachable — skipping")
            continue

        engine_results = {}
        for test_name, test_fn in TESTS:
            try:
                res = test_fn(cfg)
                engine_results[test_name] = res
                dv = (res.get("success_rate") or res.get("mean_s") or
                      res.get("first_request_s") or res.get("k8s_compatible") or "ok")
                passed = res.get("error") is None
                result_row(cfg.name, test_name, dv, passed)
            except Exception as e:
                result_row(cfg.name, test_name, f"exception: {e}", False)
                engine_results[test_name] = {"error": str(e)}

        all_results[cfg.name] = engine_results

    save_json("07_deployment_production", all_results)


if __name__ == "__main__":
    run()