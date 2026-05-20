"""
Engine configuration — edit these to match your setup.
Each engine must be running before the benchmark starts.
"""

from dataclasses import dataclass, field
from typing import Optional

@dataclass
class EngineConfig:
    name: str
    base_url: str                        # OpenAI-compatible endpoint
    model: str                           # model name / alias the server uses
    api_key: str = "EMPTY"              # vLLM / MAX accept any non-empty string
    timeout: int = 120
    # llama.cpp specific
    llama_server_bin: Optional[str] = None   # path to llama-server binary
    llama_model_path: Optional[str] = None   # path to .gguf model file
    # TensorRT-LLM specific
    trt_engine_dir: Optional[str] = None
    # Extra headers / params
    extra_headers: dict = field(default_factory=dict)
    enabled: bool = True                 # set False to skip

ENGINES: list[EngineConfig] = [
    EngineConfig(
        name="MAX",
        base_url="http://localhost:8000/v1",
        model="meta-llama/Llama-3.2-3B-Instruct",
    ),
    EngineConfig(
        name="vLLM",
        base_url="http://localhost:8001/v1",
        model="meta-llama/Llama-3.2-3B-Instruct",
    ),
    EngineConfig(
        name="llama.cpp",
        base_url="http://localhost:8002/v1",
        model="llama-3.2-3b",          # alias used by llama-server
        llama_server_bin="/usr/local/bin/llama-server",
        llama_model_path="/models/llama-3.2-3b-instruct.Q4_K_M.gguf",
    ),
    EngineConfig(
        name="TensorRT-LLM",
        base_url="http://localhost:8003/v1",
        model="ensemble",               # Triton model name
        trt_engine_dir="/engines/llama3",
    ),
]

# Prompts reused across benchmarks
SHORT_PROMPT   = "What is 2+2? Answer in one word."
MEDIUM_PROMPT  = "Explain how a transformer neural network works in 3 paragraphs."
LONG_PROMPT    = ("You are a senior software engineer. Write a complete Python class "
                  "that implements a thread-safe LRU cache with a max size, get, put, "
                  "and delete methods, plus a full unit-test suite using pytest. "
                  "Include docstrings and type hints.")
CODE_PROMPT    = "Write a quicksort in Python with type hints and docstrings."
SYSTEM_PROMPT  = "You are a helpful assistant."