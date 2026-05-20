"""
utils/client.py — Unified OpenAI-compatible HTTP client for all engines.
"""

import time
import json
import httpx
import subprocess
import threading
from typing import Optional, Generator
from configs.engines import EngineConfig


def is_engine_alive(cfg: EngineConfig, timeout: int = 5) -> bool:
    """Check if an engine's HTTP server is up."""
    try:
        r = httpx.get(f"{cfg.base_url}/models", timeout=timeout,
                      headers={"Authorization": f"Bearer {cfg.api_key}"})
        return r.status_code < 500
    except Exception:
        return False


def chat_completion(
    cfg: EngineConfig,
    messages: list[dict],
    max_tokens: int = 512,
    temperature: float = 0.0,
    stream: bool = False,
    extra_body: Optional[dict] = None,
) -> dict:
    """
    Send a chat completion request; return a result dict with:
      response_text, ttft_s, total_s, tokens_out, tokens_in, error
    """
    payload = {
        "model": cfg.model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
        **(extra_body or {}),
    }
    headers = {
        "Authorization": f"Bearer {cfg.api_key}",
        "Content-Type": "application/json",
        **cfg.extra_headers,
    }
    t0 = time.perf_counter()
    ttft = None
    text = ""
    tokens_in = tokens_out = 0
    error = None

    try:
        if stream:
            with httpx.stream(
                "POST", f"{cfg.base_url}/chat/completions",
                json=payload, headers=headers, timeout=cfg.timeout
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if line.startswith("data: ") and line != "data: [DONE]":
                        chunk = json.loads(line[6:])
                        delta = chunk["choices"][0]["delta"].get("content", "")
                        if delta and ttft is None:
                            ttft = time.perf_counter() - t0
                        text += delta
        else:
            resp = httpx.post(
                f"{cfg.base_url}/chat/completions",
                json=payload, headers=headers, timeout=cfg.timeout
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            tokens_in  = usage.get("prompt_tokens", 0)
            tokens_out = usage.get("completion_tokens", 0)
            ttft = time.perf_counter() - t0  # non-stream: ttft ≈ total

    except Exception as e:
        error = str(e)

    total_s = time.perf_counter() - t0
    return {
        "response_text": text,
        "ttft_s":        round(ttft or total_s, 4),
        "total_s":       round(total_s, 4),
        "tokens_in":     tokens_in,
        "tokens_out":    tokens_out,
        "error":         error,
    }


def batch_requests(
    cfg: EngineConfig,
    prompts: list[str],
    max_tokens: int = 256,
    n_threads: int = 8,
) -> list[dict]:
    """Fire N requests concurrently and collect results."""
    results = [None] * len(prompts)
    lock = threading.Lock()

    def _run(idx, prompt):
        msgs = [{"role": "user", "content": prompt}]
        res = chat_completion(cfg, msgs, max_tokens=max_tokens)
        with lock:
            results[idx] = res

    threads = []
    for i, p in enumerate(prompts):
        t = threading.Thread(target=_run, args=(i, p))
        threads.append(t)
        t.start()
        if len([x for x in threads if x.is_alive()]) >= n_threads:
            threads[0].join()

    for t in threads:
        t.join()
    return results


def streaming_ttft(cfg: EngineConfig, prompt: str, max_tokens: int = 200) -> dict:
    """Measure time-to-first-token specifically."""
    return chat_completion(
        cfg,
        [{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        stream=True,
    )