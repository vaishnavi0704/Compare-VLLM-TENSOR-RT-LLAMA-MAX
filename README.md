# LLM Inference Engine Practical Benchmark Suite

Compare **Modular MAX**, **vLLM**, **llama.cpp**, and **TensorRT-LLM** across every
factor category with real, runnable code.

## Structure

```
llm_benchmark/
├── run_all.py                  # Master runner — runs every category
├── configs/
│   └── engines.py              # Engine endpoints / paths / settings
├── benchmarks/
│   ├── 01_performance_optimizations.py
│   ├── 02_quantization.py
│   ├── 03_hardware_support.py
│   ├── 04_model_support.py
│   ├── 05_api_serving.py
│   ├── 06_developer_experience.py
│   ├── 07_deployment_production.py
│   ├── 08_throughput_latency.py
│   └── 09_safety_observability.py
├── utils/
│   ├── client.py               # Unified HTTP + subprocess client
│   ├── metrics.py              # Latency / throughput / memory helpers
│   └── report.py               # Console + JSON + Markdown reporter
└── results/                    # Auto-created; stores JSON result files
```

## Quick start

```bash
pip install openai httpx psutil gputil pandas tabulate rich requests

# 1. Edit configs/engines.py with your engine URLs / model paths
# 2. Start whichever engines you want to test
# 3. Run everything:
python run_all.py

# Or run a single category:
python benchmarks/08_throughput_latency.py
```

## Requirements per engine

| Engine        | Start command (example)                                              |
|---------------|----------------------------------------------------------------------|
| MAX           | `max serve --model-path=meta-llama/Llama-3.2-3B-Instruct`           |
| vLLM          | `python -m vllm.entrypoints.openai.api_server --model=...`           |
| llama.cpp     | `./llama-server -m model.gguf --port 8002`                           |
| TensorRT-LLM  | Start via Triton or `trtllm-serve` on port 8003                      |

All engines expose an OpenAI-compatible `/v1/chat/completions` endpoint.# Compare-VLLM-TENSOR-RT-LLAMA-MAX
