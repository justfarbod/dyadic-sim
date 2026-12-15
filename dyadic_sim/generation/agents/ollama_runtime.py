"""Local Ollama API with explicit generation settings and GPU enforcement."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from urllib.parse import urlparse
from urllib.request import Request, urlopen


class OllamaRuntime:
    def __init__(self, base_url: str | None = None, *, require_gpu: bool = False):
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        if urlparse(self.base_url).hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("This local workflow requires an Ollama endpoint on localhost")
        self.require_gpu = require_gpu

    def request(self, path: str, body: dict | None = None) -> dict:
        payload = None if body is None else json.dumps(body).encode()
        request = Request(self.base_url + path, data=payload,
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=600 if body is not None else 15) as response:
                result = json.load(response)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Ollama request {path} failed: {exc}") from exc
        if result.get("error"):
            raise RuntimeError(f"Ollama request {path} failed: {result['error']}")
        return result

    @staticmethod
    def check_nvidia() -> str:
        if not shutil.which("nvidia-smi"):
            raise RuntimeError("GPU required: nvidia-smi is missing. Fix NVIDIA access before running.")
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20, check=False,
        )
        if result.returncode or not result.stdout.strip():
            raise RuntimeError("GPU required: NVIDIA driver is unavailable. "
                               "Fix GPU access and rerun; CPU execution is disabled.")
        return result.stdout.strip()

    def tags(self) -> dict[str, dict]:
        return {entry["name"]: entry for entry in self.request("/api/tags")["models"]}

    @staticmethod
    def canonical(model: str) -> str:
        return model if ":" in model else model + ":latest"

    def assert_gpu(self, model: str) -> dict:
        name = self.canonical(model)
        loaded = self.request("/api/ps").get("models", [])
        for entry in loaded:
            if (self.canonical(entry.get("name", entry.get("model", ""))) == name
                    and entry.get("size_vram", 0) > 0):
                return {key: entry.get(key) for key in ("size", "size_vram", "context_length")}
        raise RuntimeError(f"GPU required: {model} is not using GPU memory; refusing CPU inference.")

    def ensure_gpu(self, model: str) -> None:
        if not self.require_gpu:
            return
        try:
            self.assert_gpu(model)
        except RuntimeError:
            self.request("/api/generate", {"model": model, "stream": False,
                         "keep_alive": "10m", "options": {"num_ctx": 8192}})
            self.assert_gpu(model)

    def chat(self, model: str, messages: list[dict], *, max_tokens: int = 300,
             temperature: float = 0.7, top_p: float = 0.9, seed: int = 42) -> dict:
        from dyadic_sim.generation.agents.magnet import check_context, is_magnet

        if model.endswith(("-cloud", ":cloud")):
            raise ValueError("Cloud models are not allowed in the local comparison")
        messages = [{**message, "content": message["content"].strip()} for message in messages]
        if is_magnet(model):
            check_context(messages, max_tokens)
        self.ensure_gpu(model)
        started = time.perf_counter()
        result = self.request("/api/chat", {
            "model": model, "messages": messages, "stream": False, "keep_alive": "10m",
            "options": {"num_ctx": 8192, "num_predict": max_tokens,
                        "temperature": temperature, "top_p": top_p, "seed": seed},
        })
        result["wall_seconds"] = time.perf_counter() - started
        if self.require_gpu:
            result["gpu"] = self.assert_gpu(model)
        if not result.get("message", {}).get("content", "").strip():
            raise ValueError(f"{model} returned an empty response")
        return result
