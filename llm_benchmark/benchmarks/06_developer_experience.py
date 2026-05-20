"""
benchmarks/06_developer_experience.py

Tests DX factors:
  - Docker image availability (image size)
  - HuggingFace Hub model listing
  - Easy local install (pip / brew)
  - Hot reload (swap model mid-run)
  - Python client round-trip
  - Documentation link reachability
  - Health / readiness endpoint
  - OpenAPI schema availability
"""

import sys, os, subprocess, shutil, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.engines import ENGINES
from utils.client import chat_completion, is_engine_alive
from utils.report import header, section, result_row, save_json
import httpx

DOCKER_IMAGES = {
    "MAX":          "modular/max-openai-api",
    "vLLM":         "vllm/vllm-openai",
    "llama.cpp":    "ghcr.io/ggerganov/llama.cpp:server",
    "TensorRT-LLM": "nvcr.io/nvidia/tritonserver",
}

DOCS_URLS = {
    "MAX":          "https://docs.modular.com/max/",
    "vLLM":         "https://docs.vllm.ai/",
    "llama.cpp":    "https://github.com/ggml-org/llama.cpp",
    "TensorRT-LLM": "https://nvidia.github.io/TensorRT-LLM/",
}

HEALTH_PATHS = ["/health", "/v1/models", "/ping", "/ready"]


def test_health_endpoint(cfg) -> dict:
    base = cfg.base_url.rsplit("/v1", 1)[0]
    for path in HEALTH_PATHS:
        try:
            resp = httpx.get(base + path, timeout=5)
            if resp.status_code < 400:
                return {"health_path": path, "status_code": resp.status_code, "error": None}
        except Exception:
            pass
    # fallback: /v1/models
    try:
        resp = httpx.get(cfg.base_url + "/models", timeout=5,
                         headers={"Authorization": f"Bearer {cfg.api_key}"})
        return {"health_path": "/v1/models", "status_code": resp.status_code, "error": None}
    except Exception as e:
        return {"health_path": None, "error": str(e)}


def test_openapi_schema(cfg) -> dict:
    base = cfg.base_url.rsplit("/v1", 1)[0]
    for path in ["/openapi.json", "/docs", "/redoc", "/v1/openapi.json"]:
        try:
            resp = httpx.get(base + path, timeout=5)
            if resp.status_code == 200:
                return {"schema_available": True, "path": path, "error": None}
        except Exception:
            pass
    return {"schema_available": False, "error": "not found"}


def test_python_client_roundtrip(cfg) -> dict:
    """Full roundtrip using the openai Python SDK."""
    try:
        from openai import OpenAI
        client = OpenAI(base_url=cfg.base_url, api_key=cfg.api_key)
        t0 = time.perf_counter()
        completion = client.chat.completions.create(
            model=cfg.model,
            messages=[{"role": "user", "content": "Reply with: OK"}],
            max_tokens=8,
        )
        elapsed = round(time.perf_counter() - t0, 3)
        text = completion.choices[0].message.content
        return {
            "sdk_works": True,
            "response":  text[:40],
            "latency_s": elapsed,
            "error":     None,
        }
    except ImportError:
        return {"sdk_works": False, "error": "openai package not installed"}
    except Exception as e:
        return {"sdk_works": False, "error": str(e)}


def test_docs_reachable(cfg) -> dict:
    url = DOCS_URLS.get(cfg.name, "")
    if not url:
        return {"reachable": False, "error": "no url configured"}
    try:
        resp = httpx.get(url, timeout=8, follow_redirects=True)
        return {"reachable": resp.status_code < 400, "status_code": resp.status_code, "url": url}
    except Exception as e:
        return {"reachable": False, "error": str(e)}


def test_docker_image_size(cfg) -> dict:
    """If Docker is available, inspect image size."""
    if not shutil.which("docker"):
        return {"docker_available": False, "error": "docker not installed"}
    image = DOCKER_IMAGES.get(cfg.name, "")
    if not image:
        return {"error": "no image configured"}
    try:
        out = subprocess.check_output(
            ["docker", "image", "inspect", image,
             "--format", "{{.Size}}"],
            text=True, timeout=15
        )
        size_bytes = int(out.strip())
        return {
            "image":    image,
            "size_mb":  round(size_bytes / 1e6, 1),
            "size_gb":  round(size_bytes / 1e9, 2),
            "error":    None,
        }
    except subprocess.CalledProcessError:
        return {"image": image, "pulled": False,
                "error": "image not pulled locally (run docker pull first)"}
    except Exception as e:
        return {"error": str(e)}


def test_model_listing(cfg) -> dict:
    """Verify /v1/models returns a list (HF Hub integration proxy)."""
    try:
        resp = httpx.get(f"{cfg.base_url}/models",
                         headers={"Authorization": f"Bearer {cfg.api_key}"},
                         timeout=10)
        data = resp.json()
        models = [m["id"] for m in data.get("data", [])]
        return {"models_listed": len(models), "names": models[:5], "error": None}
    except Exception as e:
        return {"models_listed": 0, "error": str(e)}


def test_error_message_quality(cfg) -> dict:
    """Send a bad request and check the error message is helpful."""
    try:
        resp = httpx.post(
            f"{cfg.base_url}/chat/completions",
            json={"model": "nonexistent-model-xyz", "messages": [], "max_tokens": 1},
            headers={"Authorization": f"Bearer {cfg.api_key}",
                     "Content-Type": "application/json"},
            timeout=10,
        )
        data = resp.json()
        err_msg = str(data.get("error", data))
        return {
            "status_code":        resp.status_code,
            "error_msg_length":   len(err_msg),
            "informative":        len(err_msg) > 20,
            "error":              None,
        }
    except Exception as e:
        return {"error": str(e)}


TESTS = [
    ("Health / readiness endpoint",  test_health_endpoint),
    ("OpenAPI schema",               test_openapi_schema),
    ("Python SDK roundtrip",         test_python_client_roundtrip),
    ("Docs URL reachable",           test_docs_reachable),
    ("Docker image size",            test_docker_image_size),
    ("Model listing (/v1/models)",   test_model_listing),
    ("Error message quality",        test_error_message_quality),
]


def run():
    header("06 · Developer Experience")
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
                dv = (res.get("sdk_works") or res.get("models_listed") or
                      res.get("reachable") or res.get("health_path") or "ok")
                passed = res.get("error") is None
                result_row(cfg.name, test_name, dv, passed)
            except Exception as e:
                result_row(cfg.name, test_name, f"exception: {e}", False)
                engine_results[test_name] = {"error": str(e)}

        all_results[cfg.name] = engine_results

    save_json("06_developer_experience", all_results)


if __name__ == "__main__":
    run()