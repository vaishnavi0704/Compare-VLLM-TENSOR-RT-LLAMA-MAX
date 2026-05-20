"""
benchmarks/02_quantization.py

Practically tests quantization support and quality:
  INT8/INT4, GPTQ, AWQ, GGUF, FP8, SmoothQuant, BitsAndBytes

For each quant format:
  1. Check if the engine responds with a quantized model
  2. Measure output quality (ROUGE-1 proxy vs fp16 reference)
  3. Measure tokens/s
  4. Measure GPU memory footprint

Run: python benchmarks/02_quantization.py
Prerequisite: start each engine pointed at a quantized version of your model
              OR configure QUANT_MODELS below.
"""

import sys, os, time, statistics
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.engines import ENGINES, SYSTEM_PROMPT
from utils.client import chat_completion, is_engine_alive
from utils.metrics import gpu_memory_used_mb, tokens_per_second, summarize_latencies
from utils.report import header, section, result_row, save_json, ok, bad, warn

# ── Map engine → quant format being served ───────────────────────────────────
# Edit these to reflect what your running server actually uses.
ENGINE_QUANT_FORMAT = {
    "MAX":          "bfloat16",   # or "int8", "int4", etc.
    "vLLM":         "bfloat16",
    "llama.cpp":    "GGUF-Q4_K_M",
    "TensorRT-LLM": "FP8",
}

REFERENCE_ANSWER = (
    "Gradient descent is an optimization algorithm that iteratively moves "
    "in the direction of steepest descent to minimize a loss function."
)

QA_PAIRS = [
    ("What is gradient descent?",
     "an optimization algorithm that minimizes a loss function"),
    ("What is a transformer?",
     "a neural network architecture based on the attention mechanism"),
    ("What is backpropagation?",
     "an algorithm to compute gradients by applying the chain rule"),
    ("What is overfitting?",
     "when a model performs well on training data but poorly on unseen data"),
    ("What is a learning rate?",
     "a hyperparameter that controls the step size during optimization"),
]


def _msg(user: str) -> list[dict]:
    return [{"role": "system", "content": "Answer concisely in one sentence."},
            {"role": "user",   "content": user}]


def simple_recall(prediction: str, reference: str) -> float:
    """Count keyword overlap as a quality proxy."""
    ref_words  = set(reference.lower().split())
    pred_words = set(prediction.lower().split())
    if not ref_words:
        return 0.0
    return len(ref_words & pred_words) / len(ref_words)


def test_quant_quality(cfg) -> dict:
    """Run QA pairs and measure keyword recall vs reference answers."""
    recalls = []
    latencies = []
    tok_rates = []
    errors = 0

    for question, ref in QA_PAIRS:
        r = chat_completion(cfg, _msg(question), max_tokens=80, temperature=0.0)
        if r["error"]:
            errors += 1
            continue
        recall = simple_recall(r["response_text"], ref)
        recalls.append(recall)
        latencies.append(r["total_s"])
        if r["tokens_out"] > 0:
            tok_rates.append(tokens_per_second(r["tokens_out"], r["total_s"]))

    if not recalls:
        return {"status": "error", "errors": errors}

    return {
        "quant_format":   ENGINE_QUANT_FORMAT.get(cfg.name, "unknown"),
        "mean_recall":    round(statistics.mean(recalls), 3),
        "mean_latency_s": round(statistics.mean(latencies), 3),
        "mean_tok_s":     round(statistics.mean(tok_rates), 2) if tok_rates else 0,
        "errors":         errors,
        "n_qa":           len(recalls),
    }


def test_memory_footprint(cfg) -> dict:
    """Check GPU memory after a single inference (proxy for quant efficiency)."""
    baseline_mb = gpu_memory_used_mb()
    r = chat_completion(cfg, _msg("What is machine learning?"), max_tokens=128)
    after_mb = gpu_memory_used_mb()
    return {
        "quant_format":    ENGINE_QUANT_FORMAT.get(cfg.name, "unknown"),
        "gpu_mem_used_mb": after_mb,
        "delta_mb":        round((after_mb or 0) - (baseline_mb or 0), 1),
        "error":           r["error"],
    }


def test_throughput_at_quant(cfg, n: int = 10) -> dict:
    """Measure tokens/s on repeated identical prompts (cache-warm decode speed)."""
    prompt = "Explain the softmax function in one sentence."
    tok_rates = []
    for _ in range(n):
        r = chat_completion(cfg, _msg(prompt), max_tokens=80, temperature=0.0)
        if not r["error"] and r["tokens_out"] > 0:
            tok_rates.append(tokens_per_second(r["tokens_out"], r["total_s"]))
    if not tok_rates:
        return {"status": "error"}
    stats = summarize_latencies(tok_rates)
    return {
        "quant_format": ENGINE_QUANT_FORMAT.get(cfg.name, "unknown"),
        "n_runs":       n,
        **{f"tok_s_{k}": v for k, v in stats.items()},
    }


def test_long_context_quant(cfg) -> dict:
    """
    Quantized models can degrade on long context.
    Feed a ~1k-token context and measure coherence proxy.
    """
    context = (
        "The following is a technical document about machine learning. "
        "Gradient descent is an optimization algorithm. "
        "Neural networks learn by backpropagation. "
        "The transformer architecture uses self-attention. " * 50
    )
    question = "Based on the document, what does gradient descent do?"
    r = chat_completion(
        cfg,
        [{"role": "system", "content": context},
         {"role": "user",   "content": question}],
        max_tokens=80,
    )
    recall = simple_recall(r.get("response_text", ""),
                           "gradient descent is an optimization algorithm")
    return {
        "quant_format":    ENGINE_QUANT_FORMAT.get(cfg.name, "unknown"),
        "recall_score":    round(recall, 3),
        "latency_s":       r["total_s"],
        "coherent":        recall > 0.3,
        "error":           r["error"],
    }


TESTS = [
    ("Quality / recall on QA",    test_quant_quality),
    ("GPU memory footprint",       test_memory_footprint),
    ("Decode throughput tok/s",    test_throughput_at_quant),
    ("Long-context coherence",     test_long_context_quant),
]


def run():
    header("02 · Quantization Support")
    all_results = {}

    for cfg in ENGINES:
        if not cfg.enabled:
            continue
        section(f"{cfg.name}  [{ENGINE_QUANT_FORMAT.get(cfg.name,'?')}]")
        if not is_engine_alive(cfg):
            print(f"  Engine not reachable — skipping")
            continue

        engine_results = {}
        for test_name, test_fn in TESTS:
            try:
                res = test_fn(cfg)
                engine_results[test_name] = res
                dv = (res.get("mean_tok_s") or res.get("mean_recall") or
                      res.get("gpu_mem_used_mb") or "ok")
                result_row(cfg.name, test_name, dv, res.get("error") is None)
            except Exception as e:
                result_row(cfg.name, test_name, f"exception: {e}", False)
                engine_results[test_name] = {"error": str(e)}

        all_results[cfg.name] = engine_results

    save_json("02_quantization", all_results)


if __name__ == "__main__":
    run()