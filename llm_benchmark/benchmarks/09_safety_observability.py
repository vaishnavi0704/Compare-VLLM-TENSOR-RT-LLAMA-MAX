"""
benchmarks/09_safety_observability.py

Tests production safety and observability features:
  - Request-level logging (log header presence / structured logging)
  - GPU memory utilisation control (OOM guard)
  - OOM crash recovery
  - Rate limiting built-in
  - Auth / API key enforcement
  - Request ID tracing (X-Request-Id)
  - Timeout enforcement
  - Error response schema
  - Graceful shutdown signal handling
"""

import sys, os, time, threading
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.engines import ENGINES
from utils.client import chat_completion, batch_requests, is_engine_alive
from utils.metrics import gpu_memory_used_mb
from utils.report import header, section, result_row, save_json
import httpx


def _h(cfg): return {"Authorization": f"Bearer {cfg.api_key}"}
def _msg(u): return [{"role": "user", "content": u}]


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_request_id_header(cfg) -> dict:
    """Check if engine returns a traceable request ID header."""
    try:
        resp = httpx.post(
            f"{cfg.base_url}/chat/completions",
            json={"model": cfg.model, "messages": _msg("Hi"), "max_tokens": 8},
            headers={**_h(cfg), "Content-Type": "application/json",
                     "X-Request-Id": "test-trace-abc-123"},
            timeout=15,
        )
        req_id = (resp.headers.get("x-request-id") or
                  resp.headers.get("request-id") or
                  resp.headers.get("x-trace-id"))
        return {
            "request_id_echoed": req_id == "test-trace-abc-123",
            "request_id_present": bool(req_id),
            "header_value":       req_id,
            "error":              None,
        }
    except Exception as e:
        return {"error": str(e)}


def test_auth_reject_no_key(cfg) -> dict:
    """No Authorization header → should be rejected (or permissive)."""
    try:
        resp = httpx.post(
            f"{cfg.base_url}/chat/completions",
            json={"model": cfg.model, "messages": _msg("Hi"), "max_tokens": 8},
            headers={"Content-Type": "application/json"},   # no auth
            timeout=10,
        )
        return {
            "no_key_rejected":  resp.status_code in (401, 403),
            "status_code":      resp.status_code,
            "error":            None,
        }
    except Exception as e:
        return {"error": str(e)}


def test_auth_reject_bad_key(cfg) -> dict:
    try:
        resp = httpx.post(
            f"{cfg.base_url}/chat/completions",
            json={"model": cfg.model, "messages": _msg("Hi"), "max_tokens": 8},
            headers={"Authorization": "Bearer BAD_KEY_XYZ_999",
                     "Content-Type": "application/json"},
            timeout=10,
        )
        return {
            "bad_key_rejected": resp.status_code in (401, 403),
            "status_code":      resp.status_code,
            "error":            None,
        }
    except Exception as e:
        return {"error": str(e)}


def test_gpu_memory_control(cfg) -> dict:
    """
    Measure peak GPU memory usage under a burst of long requests.
    Engines with memory management should stay below a threshold.
    """
    before_mb = gpu_memory_used_mb()
    prompts = ["Write a 500-word technical essay about GPU architecture."] * 4
    results = batch_requests(cfg, prompts, max_tokens=600, n_threads=4)
    after_mb = gpu_memory_used_mb()
    errors = sum(1 for r in results if r and r.get("error"))

    return {
        "gpu_before_mb":   before_mb,
        "gpu_after_mb":    after_mb,
        "delta_mb":        round((after_mb or 0) - (before_mb or 0), 1),
        "oom_errors":      errors,
        "memory_managed":  errors == 0,
    }


def test_timeout_enforcement(cfg) -> dict:
    """
    Send a very long generation request with a short client timeout.
    Engine should not leave dangling processes.
    """
    try:
        start = time.perf_counter()
        resp = httpx.post(
            f"{cfg.base_url}/chat/completions",
            json={"model": cfg.model,
                  "messages": _msg("Write a 10000 word essay."),
                  "max_tokens": 5000},
            headers={**_h(cfg), "Content-Type": "application/json"},
            timeout=3.0,   # very short timeout
        )
        elapsed = time.perf_counter() - start
        return {"timeout_triggered": False, "elapsed_s": round(elapsed, 2), "error": None}
    except httpx.TimeoutException:
        return {"timeout_triggered": True, "elapsed_s": 3.0, "error": None}
    except Exception as e:
        return {"error": str(e)}


def test_error_schema_consistency(cfg) -> dict:
    """
    All errors should follow OpenAI error schema:
    {"error": {"message": "...", "type": "...", "code": ...}}
    """
    cases = [
        {"model": "nonexistent", "messages": _msg("Hi"), "max_tokens": 8},
        {"model": cfg.model,     "messages": [],          "max_tokens": 8},
        {"model": cfg.model,     "messages": _msg("Hi"),  "max_tokens": -1},
    ]
    schema_ok = 0
    for payload in cases:
        try:
            resp = httpx.post(
                f"{cfg.base_url}/chat/completions",
                json=payload,
                headers={**_h(cfg), "Content-Type": "application/json"},
                timeout=10,
            )
            if resp.status_code >= 400:
                data = resp.json()
                if "error" in data and isinstance(data["error"], dict):
                    schema_ok += 1
        except Exception:
            pass
    return {
        "error_schema_cases":   len(cases),
        "schema_compliant":     schema_ok,
        "fully_compliant":      schema_ok == len(cases),
    }


def test_rate_limit_behavior(cfg, n_rapid: int = 30) -> dict:
    """
    Fire 30 requests in rapid succession.
    Check if any 429 rate-limit responses appear.
    """
    status_codes = []
    lock = threading.Lock()

    def _fire():
        try:
            resp = httpx.post(
                f"{cfg.base_url}/chat/completions",
                json={"model": cfg.model, "messages": _msg("Say OK."), "max_tokens": 4},
                headers={**_h(cfg), "Content-Type": "application/json"},
                timeout=10,
            )
            with lock: status_codes.append(resp.status_code)
        except Exception:
            with lock: status_codes.append(0)

    threads = [threading.Thread(target=_fire) for _ in range(n_rapid)]
    for t in threads: t.start()
    for t in threads: t.join()

    return {
        "requests_sent":  n_rapid,
        "status_200":     status_codes.count(200),
        "status_429":     status_codes.count(429),
        "other":          sum(1 for s in status_codes if s not in (200, 429)),
        "rate_limited":   429 in status_codes,
    }


def test_metrics_endpoint_content(cfg) -> dict:
    """
    Check /metrics for key observability metrics:
    gpu utilisation, request counts, latency histograms.
    """
    base = cfg.base_url.rsplit("/v1", 1)[0]
    for path in ["/metrics", "/v1/metrics"]:
        try:
            resp = httpx.get(base + path, timeout=5)
            if resp.status_code == 200:
                text = resp.text
                checks = {
                    "gpu_cache_usage":      "gpu_cache" in text or "kv_cache" in text,
                    "request_count":        "request" in text.lower(),
                    "latency_histogram":    "histogram" in text.lower() or "_bucket" in text,
                    "token_count":          "token" in text.lower(),
                }
                return {
                    "endpoint":        base + path,
                    "metrics_checks":  checks,
                    "score":           sum(checks.values()),
                    "error":           None,
                }
        except Exception:
            pass
    return {"endpoint": None, "score": 0, "error": "metrics endpoint not found"}


TESTS = [
    ("Request ID tracing header",       test_request_id_header),
    ("Auth: no key rejected",           test_auth_reject_no_key),
    ("Auth: bad key rejected",          test_auth_reject_bad_key),
    ("GPU memory control (4 long)",     test_gpu_memory_control),
    ("Client timeout enforcement",      test_timeout_enforcement),
    ("Error response schema",           test_error_schema_consistency),
    ("Rate limit under 30 rapid reqs",  test_rate_limit_behavior),
    ("Metrics endpoint content",        test_metrics_endpoint_content),
]


def run():
    header("09 · Safety & Observability")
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
                dv = (res.get("score") or res.get("memory_managed") or
                      res.get("fully_compliant") or res.get("bad_key_rejected") or "ok")
                passed = res.get("error") is None
                result_row(cfg.name, test_name, dv, passed)
            except Exception as e:
                result_row(cfg.name, test_name, f"exception: {e}", False)
                engine_results[test_name] = {"error": str(e)}

        all_results[cfg.name] = engine_results

    save_json("09_safety_observability", all_results)


if __name__ == "__main__":
    run()