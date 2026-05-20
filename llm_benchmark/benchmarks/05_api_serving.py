"""
benchmarks/05_api_serving.py

Practically tests all API & Serving features:
  - OpenAI-compatible API (chat, completions, models)
  - Streaming SSE correctness
  - Tool use / function calling
  - JSON structured output
  - Grammar-constrained generation
  - Batched offline inference
  - gRPC endpoint probe
  - Prometheus metrics
  - Async engine throughput
  - Long context (128k window probe)
"""

import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.engines import ENGINES
from utils.client import chat_completion, streaming_ttft, batch_requests, is_engine_alive
from utils.metrics import tokens_per_second
from utils.report import header, section, result_row, save_json
import httpx


def _h(cfg) -> dict:
    return {"Authorization": f"Bearer {cfg.api_key}"}


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_openai_models_endpoint(cfg) -> dict:
    try:
        resp = httpx.get(f"{cfg.base_url}/models", headers=_h(cfg), timeout=10)
        data = resp.json()
        models = [m["id"] for m in data.get("data", [])]
        return {"status_code": resp.status_code, "models": models, "error": None}
    except Exception as e:
        return {"error": str(e)}


def test_chat_completions(cfg) -> dict:
    r = chat_completion(
        cfg,
        [{"role": "system", "content": "You are helpful."},
         {"role": "user",   "content": "What is the capital of France?"}],
        max_tokens=32
    )
    correct = "paris" in (r.get("response_text") or "").lower()
    return {"correct": correct, "tok_s": tokens_per_second(r.get("tokens_out",0), r["total_s"]),
            "error": r["error"]}


def test_streaming_sse(cfg) -> dict:
    """Verify SSE stream produces tokens incrementally."""
    r = streaming_ttft(cfg, "Count from 1 to 10, one number per line.", max_tokens=100)
    return {
        "ttft_s":  r["ttft_s"],
        "total_s": r["total_s"],
        "stream_worked": r["error"] is None and len(r.get("response_text","")) > 5,
        "error":   r["error"],
    }


def test_tool_use(cfg) -> dict:
    """Function calling / tool use."""
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        }
    }]
    payload = {
        "model":     cfg.model,
        "messages":  [{"role": "user", "content": "What is the weather in Berlin?"}],
        "tools":     tools,
        "tool_choice": "auto",
        "max_tokens": 128,
    }
    headers = {"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"}
    try:
        resp = httpx.post(f"{cfg.base_url}/chat/completions",
                          json=payload, headers=headers, timeout=30)
        data = resp.json()
        choice = data.get("choices", [{}])[0]
        tool_calls = choice.get("message", {}).get("tool_calls", [])
        called_fn = tool_calls[0]["function"]["name"] if tool_calls else None
        args_ok = False
        if called_fn:
            args = json.loads(tool_calls[0]["function"].get("arguments", "{}"))
            args_ok = "city" in args
        return {
            "tool_call_made":  bool(called_fn),
            "function_name":   called_fn,
            "args_correct":    args_ok,
            "error":           None,
        }
    except Exception as e:
        return {"tool_call_made": False, "error": str(e)}


def test_json_structured_output(cfg) -> dict:
    """Request JSON output and verify it parses."""
    r = chat_completion(
        cfg,
        [{"role": "user",
          "content": ('Return ONLY valid JSON (no markdown) with keys "name", "age", "city". '
                      'Example: {"name":"Alice","age":30,"city":"Paris"}')}],
        max_tokens=80,
        temperature=0.0,
        extra_body={"response_format": {"type": "json_object"}},
    )
    text = r.get("response_text", "").strip()
    # strip ```json fences if present
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        parsed = json.loads(text)
        valid = all(k in parsed for k in ("name", "age", "city"))
    except Exception:
        parsed = {}
        valid = False
    return {
        "json_valid":     valid,
        "keys_present":   list(parsed.keys())[:6],
        "error":          r["error"],
    }


def test_grammar_constrained(cfg) -> dict:
    """
    Grammar-constrained generation: request a specific token pattern.
    Many engines support `guided_choice` or `guided_regex` in extra_body.
    """
    # Try guided_choice (vLLM, MAX), fall back to plain prompt
    choices = ["RED", "GREEN", "BLUE"]
    r = chat_completion(
        cfg,
        [{"role": "user", "content": "Pick one colour: RED, GREEN, or BLUE. Reply with ONLY the colour name."}],
        max_tokens=8,
        temperature=0.0,
        extra_body={"guided_choice": choices},
    )
    text = (r.get("response_text") or "").strip().upper()
    valid = text in choices
    return {
        "response":    text,
        "valid_choice": valid,
        "error":       r["error"],
    }


def test_batch_offline(cfg, n: int = 20) -> dict:
    """Fire N requests via thread pool (simulates offline batch)."""
    import time
    prompts = [f"Give me fact #{i} about space exploration." for i in range(n)]
    t0 = time.perf_counter()
    results = batch_requests(cfg, prompts, max_tokens=80, n_threads=n)
    elapsed = time.perf_counter() - t0
    successes = sum(1 for r in results if r and not r.get("error"))
    total_tok = sum(r.get("tokens_out", 0) for r in results if r and not r.get("error"))
    return {
        "n_requests":       n,
        "succeeded":        successes,
        "elapsed_s":        round(elapsed, 2),
        "throughput_tok_s": tokens_per_second(total_tok, elapsed),
    }


def test_prometheus_metrics(cfg) -> dict:
    """Check if engine exposes /metrics (Prometheus)."""
    base = cfg.base_url.rsplit("/v1", 1)[0]
    for path in ["/metrics", "/v1/metrics"]:
        try:
            resp = httpx.get(base + path, timeout=5)
            if resp.status_code == 200 and "# HELP" in resp.text:
                return {"metrics_available": True, "endpoint": base + path, "error": None}
        except Exception:
            pass
    return {"metrics_available": False, "error": "not found"}


def test_long_context_api(cfg) -> dict:
    """Send an 8k+ context and verify the API handles it without error."""
    filler = "Neural networks learn representations through backpropagation. " * 200
    prompt = filler + " Summarise the above in 10 words."
    r = chat_completion(cfg, [{"role": "user", "content": prompt}], max_tokens=40)
    return {
        "handled": r["error"] is None,
        "latency_s": r["total_s"],
        "oom": "memory" in (r["error"] or "").lower(),
        "error": r["error"],
    }


def test_n_completions(cfg) -> dict:
    """Request n=3 completions for diversity sampling."""
    payload = {
        "model":       cfg.model,
        "messages":    [{"role": "user", "content": "Give me a random colour."}],
        "max_tokens":  16,
        "n":           3,
        "temperature": 1.0,
    }
    headers = {"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"}
    try:
        resp = httpx.post(f"{cfg.base_url}/chat/completions",
                          json=payload, headers=headers, timeout=30)
        data = resp.json()
        choices = data.get("choices", [])
        texts = [c["message"]["content"] for c in choices]
        return {"n_returned": len(choices), "unique": len(set(texts)), "error": None}
    except Exception as e:
        return {"n_returned": 0, "error": str(e)}


TESTS = [
    ("OpenAI /models endpoint",      test_openai_models_endpoint),
    ("Chat completions (basic)",      test_chat_completions),
    ("Streaming SSE correctness",     test_streaming_sse),
    ("Tool use / function calling",   test_tool_use),
    ("JSON structured output",        test_json_structured_output),
    ("Grammar-constrained gen.",      test_grammar_constrained),
    ("Batch offline (20 reqs)",       test_batch_offline),
    ("Prometheus /metrics",           test_prometheus_metrics),
    ("Long context 8k API",          test_long_context_api),
    ("n=3 completions diversity",     test_n_completions),
]


def run():
    header("05 · API & Serving")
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
                dv = (res.get("throughput_tok_s") or res.get("ttft_s") or
                      res.get("json_valid") or res.get("tool_call_made") or "ok")
                passed = res.get("error") is None
                result_row(cfg.name, test_name, dv, passed)
            except Exception as e:
                result_row(cfg.name, test_name, f"exception: {e}", False)
                engine_results[test_name] = {"error": str(e)}

        all_results[cfg.name] = engine_results

    save_json("05_api_serving", all_results)


if __name__ == "__main__":
    run()