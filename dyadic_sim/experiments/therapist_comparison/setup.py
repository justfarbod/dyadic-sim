"""Reproducible model installation and inference readiness checks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from dyadic_sim.experiments.therapist_comparison.gguf import (
    cached_conversion,
    gguf_path,
    prepare_gguf,
    valid_gguf,
)
from dyadic_sim.generation.agents import magnet
from dyadic_sim.generation.agents.ollama_runtime import OllamaRuntime

REQUIRED_MODELS = ("mistral-nemo", magnet.OLLAMA_MODEL, "qwen2.5:7b", "qwen2.5:14b")


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _disk_space(directory: Path, needed: int) -> None:
    ancestor = directory.resolve()
    while not ancestor.exists():
        ancestor = ancestor.parent
    free = shutil.disk_usage(ancestor).free
    if free < needed:
        raise RuntimeError(f"Insufficient disk space at {ancestor}: {free / 2**30:.1f} GiB free; "
                           f"need {needed / 2**30:.0f} GiB for setup/workspace.")


def _required_space(directory: Path, missing: list[str], verified: bool) -> int:
    """Estimate remaining peak space, so retries do not charge for cached weights."""
    gib = 2**30
    pulls = sum({"mistral-nemo": 8, "qwen2.5:7b": 6, "qwen2.5:14b": 10}.get(model, 0)
                for model in missing) * gib
    if verified:
        return pulls + 2 * gib
    index = directory / "model.safetensors.index.json"
    complete = False
    if index.exists():
        names = set(read_json(index).get("weight_map", {}).values())
        complete = bool(names) and all((directory / name).is_file() for name in names)
    downloaded = sum(path.stat().st_size for path in directory.glob("*.safetensors"))
    downloads = 0 if complete else max(17 * gib - downloaded, 0)
    intermediate = gguf_path(directory).parent / "Llama3-MAGneT-f16.gguf"
    fp16 = max(17 * gib - (intermediate.stat().st_size if valid_gguf(intermediate) else 0), 0)
    quantized = 6 * gib
    if cached_conversion(directory) is not None:
        fp16, quantized = 0, 0
    # FP16 is deleted before the Ollama blob and other model pulls are created.
    return max(downloads + fp16 + quantized, downloads + quantized + 6 * gib + pulls) + 2 * gib


def prepare_models(runtime: OllamaRuntime, *, check_only: bool = False) -> dict:
    gpu = runtime.check_nvidia()
    version = runtime.request("/api/version")["version"]
    tags = runtime.tags()
    missing = [model for model in REQUIRED_MODELS if runtime.canonical(model) not in tags]
    directory = magnet.model_directory()
    quantized_path = gguf_path(directory)
    receipt_path = directory / "ollama-import.json"
    receipt = read_json(receipt_path) if receipt_path.exists() else {}
    current = tags.get(magnet.OLLAMA_MODEL, {})
    verified = (bool(current) and receipt.get("revision") == magnet.REVISION
                and receipt.get("digest") == current.get("digest")
                and receipt.get("modelfile") == magnet.modelfile(quantized_path))
    tokenizer_ready = (directory / "tokenizer.json").exists()
    _disk_space(directory, _required_space(directory, missing, verified))
    if check_only and (missing or not verified or not tokenizer_ready):
        raise RuntimeError(f"Setup required. Missing: {', '.join(missing) or 'none'}; "
                           f"MAGneT import verified: {verified}; tokenizer: {tokenizer_ready}. "
                           "Run without --check to prepare models.")

    if not check_only:
        if not shutil.which("ollama"):
            raise RuntimeError("Install the Ollama CLI and start Ollama before running this command.")
        if not verified or not tokenizer_ready:
            from huggingface_hub import snapshot_download

            print("Downloading pinned MAGneT artifacts (first setup can take a while).", flush=True)
            snapshot_download(repo_id=magnet.MODEL_ID, revision=magnet.REVISION,
                              local_dir=directory,
                              allow_patterns=(None if not verified else ["*.json"]))
        if not verified:
            quantized_path, conversion = prepare_gguf(directory)
            path = directory / "Modelfile"
            path.write_text(magnet.modelfile(quantized_path), encoding="utf-8")
            print("Importing MAGneT into Ollama as Q4_K_M.", flush=True)
            subprocess.run(["ollama", "create", magnet.OLLAMA_MODEL, "-f", str(path)], check=True,
                           env={**os.environ, "OLLAMA_HOST": runtime.base_url})
            current = runtime.tags()[magnet.OLLAMA_MODEL]
            atomic_json(receipt_path, {"model_id": magnet.MODEL_ID, "revision": magnet.REVISION,
                                      "digest": current["digest"],
                                      "modelfile": magnet.modelfile(quantized_path),
                                      "conversion": conversion})
        for model in missing:
            if model != magnet.OLLAMA_MODEL:
                print(f"Pulling local model {model}.", flush=True)
                subprocess.run(["ollama", "pull", model], check=True,
                               env={**os.environ, "OLLAMA_HOST": runtime.base_url})

    tags = runtime.tags()
    # Parse the exact tokenizer before starting potentially expensive graph generation.
    magnet.check_context([{"role": "user", "content": "Readiness check"}], 1)
    provenance = {}
    for model in REQUIRED_MODELS:
        print(f"Checking GPU inference for {model}.", flush=True)
        runtime.ensure_gpu(model)
        details = runtime.request("/api/show", {"model": model})
        provenance[model] = {"digest": tags[runtime.canonical(model)]["digest"],
                             "details": details.get("details", {}),
                             "model_info": details.get("model_info", {}),
                             "template": details.get("template"),
                             "parameters": details.get("parameters")}
        if model == magnet.OLLAMA_MODEL:
            info = details.get("model_info", {})
            if (details.get("details", {}).get("quantization_level", "").upper() != "Q4_K_M"
                    or info.get("llama.context_length") != magnet.CONTEXT_LENGTH
                    or (details.get("template") or "").strip() != magnet.OLLAMA_TEMPLATE.strip()
                    or "num_ctx" not in (details.get("parameters") or "")):
                raise RuntimeError("Imported MAGneT has unexpected quantization, context, or template")
    return {"gpu": gpu, "ollama_version": version, "endpoint": runtime.base_url,
            "checkpoint": {"id": magnet.MODEL_ID, "revision": magnet.REVISION},
            "models": provenance}
