"""
benchmarks/04_model_support.py

Tests model-type support per engine:
  - Llama / Mistral / Mixtral / Qwen / DeepSeek / Gemma / Phi
  - VLM (vision input)
  - MoE behaviour (long reasoning)
  - Encoder / embedding endpoint
  - Long multimodal prompt

Note: each engine must be running the relevant model type.
      Configure ENGINE_MODEL_TYPE below to reflect what's running.
"""

import sys, os, base64
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.engines import ENGINES
from utils.client import chat_completion, is_engine_alive
from utils.metrics import tokens_per_second
from utils.report import header, section, result_row, save_json
import httpx

# Declare what model family each engine is serving during this run.
ENGINE_MODEL_TYPE = {
    "MAX":          "llama3",
    "vLLM":         "llama3",
    "llama.cpp":    "llama3",
    "TensorRT-LLM": "llama3",
}


def _msg(user: str, system: str = "You are a helpful assistant.") -> list[dict]:
    return [{"role": "system", "content": system},
            {"role": "user",   "content": user}]


def test_text_generation(cfg) -> dict:
    """Standard text generation — works for all model families."""
    r = chat_completion(cfg, _msg("Write a haiku about neural networks."),
                        max_tokens=64, temperature=0.7)
    return {
        "model_type": ENGINE_MODEL_TYPE.get(cfg.name, "?"),
        "output_len": r["tokens_out"],
        "tok_s":      tokens_per_second(r.get("tokens_out", 0), r["total_s"]),
        "error":      r["error"],
        "sample":     r["response_text"][:120] if r["response_text"] else None,
    }


def test_instruction_following(cfg) -> dict:
    """Models must follow explicit format instructions."""
    prompt = (
        "List exactly 5 programming languages. "
        "Respond ONLY with a numbered list, nothing else. "
        "Start each line with the number and a period."
    )
    r = chat_completion(cfg, _msg(prompt), max_tokens=80, temperature=0.0)
    text = r.get("response_text", "")
    # count lines starting with a digit
    lines = [l.strip() for l in text.splitlines() if l.strip() and l.strip()[0].isdigit()]
    return {
        "numbered_lines_found": len(lines),
        "pass":  len(lines) == 5,
        "error": r["error"],
    }


def test_moe_long_reasoning(cfg) -> dict:
    """
    MoE models excel at long chain-of-thought.
    Proxy: measure output length and coherence on a multi-step reasoning task.
    """
    prompt = (
        "Solve step by step: A train leaves city A at 9am at 80 km/h. "
        "Another train leaves city B (400 km away) at 10am at 100 km/h. "
        "When and where do they meet? Show all working."
    )
    r = chat_completion(cfg, _msg(prompt), max_tokens=400, temperature=0.0)
    text = r.get("response_text", "")
    # Check answer contains approximately correct answer (~215 km from A, ~11:41)
    has_distance = any(str(k) in text for k in range(210, 220))
    return {
        "output_tokens": r["tokens_out"],
        "has_correct_distance": has_distance,
        "tok_s": tokens_per_second(r.get("tokens_out", 0), r["total_s"]),
        "error": r["error"],
    }


def test_code_generation(cfg) -> dict:
    """All modern models should generate syntactically valid Python."""
    prompt = (
        "Write a Python function `fibonacci(n: int) -> list[int]` "
        "that returns the first n Fibonacci numbers. Include type hints. "
        "Return ONLY the function, no explanations."
    )
    r = chat_completion(cfg, _msg(prompt), max_tokens=200, temperature=0.0)
    text = r.get("response_text", "")
    has_def   = "def fibonacci" in text
    has_hint  = "list[int]" in text or "List[int]" in text
    has_return = "return" in text
    return {
        "has_function_def":  has_def,
        "has_type_hints":    has_hint,
        "has_return":        has_return,
        "quality_score":     sum([has_def, has_hint, has_return]),
        "tok_s":             tokens_per_second(r.get("tokens_out", 0), r["total_s"]),
        "error":             r["error"],
    }


def test_vlm_image_input(cfg) -> dict:
    """
    Vision-language model test.
    Downloads a small public domain image and sends it to the engine.
    Engines without VLM support will return an error.
    """
    # 1x1 red PNG as base64 (minimal valid image)
    tiny_png_b64 = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8"
        "z8BQDwADhQGAWjR9awAAAABJRU5ErkJggg=="
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{tiny_png_b64}"}},
                {"type": "text", "text": "What colour is this image?"},
            ],
        }
    ]
    r = chat_completion(cfg, messages, max_tokens=32)
    return {
        "vlm_supported":  r["error"] is None,
        "response":       r["response_text"][:80] if r["response_text"] else None,
        "error":          r["error"],
    }


def test_embeddings_endpoint(cfg) -> dict:
    """
    Encoder / embedding support via /v1/embeddings.
    """
    import httpx, json
    payload = {"model": cfg.model, "input": "Hello world"}
    headers = {"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"}
    try:
        resp = httpx.post(f"{cfg.base_url}/embeddings",
                          json=payload, headers=headers, timeout=10)
        data = resp.json()
        embedding = data.get("data", [{}])[0].get("embedding", [])
        return {
            "embeddings_supported": len(embedding) > 0,
            "embedding_dim":        len(embedding),
            "error":                None,
        }
    except Exception as e:
        return {"embeddings_supported": False, "error": str(e)}


def test_long_context_model(cfg) -> dict:
    """Push 4k context and verify output quality doesn't degrade."""
    needle = "The secret code is XZQR-4291."
    haystack = ("This is background text about machine learning and AI research. " * 100 +
                needle +
                " Continue reading about neural networks and deep learning. " * 100)
    prompt = f"{haystack}\n\nWhat is the secret code mentioned above?"
    r = chat_completion(cfg, [{"role": "user", "content": prompt}], max_tokens=40)
    found = "XZQR-4291" in (r.get("response_text") or "")
    return {
        "needle_found":  found,
        "latency_s":     r["total_s"],
        "error":         r["error"],
    }


TESTS = [
    ("Text generation",          test_text_generation),
    ("Instruction following",    test_instruction_following),
    ("MoE / long reasoning",     test_moe_long_reasoning),
    ("Code generation quality",  test_code_generation),
    ("VLM image input",          test_vlm_image_input),
    ("Embeddings endpoint",      test_embeddings_endpoint),
    ("Needle-in-haystack (4k)",  test_long_context_model),
]


def run():
    header("04 · Model Support")
    all_results = {}

    for cfg in ENGINES:
        if not cfg.enabled:
            continue
        section(f"{cfg.name} [{ENGINE_MODEL_TYPE.get(cfg.name,'?')}]")
        if not is_engine_alive(cfg):
            print("  Engine not reachable — skipping")
            continue

        engine_results = {}
        for test_name, test_fn in TESTS:
            try:
                res = test_fn(cfg)
                engine_results[test_name] = res
                dv = (res.get("quality_score") or res.get("tok_s") or
                      res.get("needle_found") or res.get("vlm_supported") or "ok")
                passed = res.get("error") is None
                result_row(cfg.name, test_name, dv, passed)
            except Exception as e:
                result_row(cfg.name, test_name, f"exception: {e}", False)
                engine_results[test_name] = {"error": str(e)}

        all_results[cfg.name] = engine_results

    save_json("04_model_support", all_results)


if __name__ == "__main__":
    run()