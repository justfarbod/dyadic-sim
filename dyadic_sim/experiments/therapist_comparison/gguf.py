"""Convert pinned HF weights to Q4_K_M before importing into modern Ollama."""

from __future__ import annotations

import hashlib
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

from dyadic_sim.generation.agents import magnet

# A full commit, not a moving branch: source and Python GGUF helpers stay in sync.
LLAMA_CPP_REVISION = "f5027fb21307eb264aed483242603d68c87b0fe3"
LLAMA_CPP_URL = "https://github.com/ggml-org/llama.cpp.git"


def gguf_path(directory: Path) -> Path:
    return directory / "gguf" / "Llama3-MAGneT-Q4_K_M.gguf"


def converter_source() -> Path:
    """Fetch the official converter; never overwrite an edited tooling checkout."""
    source = Path("data/tools") / f"llama.cpp-{LLAMA_CPP_REVISION[:12]}"
    if not shutil.which("git"):
        raise RuntimeError("GGUF conversion needs git. Install it with: sudo apt install git")
    if (source / ".git").exists():
        head = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=False)
        dirty = subprocess.run(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True)
        if dirty.stdout.strip():
            raise RuntimeError(f"Converter checkout was edited: {source}; restore it before retrying")
        if head.returncode == 0 and head.stdout.strip() == LLAMA_CPP_REVISION:
            return source
    print("Preparing pinned llama.cpp conversion tools.", flush=True)
    source.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "fetch", "--depth", "1", LLAMA_CPP_URL,
                    LLAMA_CPP_REVISION], check=True)
    subprocess.run(["git", "-C", str(source), "checkout", "--detach", LLAMA_CPP_REVISION], check=True)
    return source


def quantizer_binary(source: Path) -> Path:
    override = os.getenv("LLAMA_QUANTIZE")
    if override:
        path = Path(override)
        if not path.is_file() or not os.access(path, os.X_OK):
            raise RuntimeError(f"LLAMA_QUANTIZE is not an executable file: {path}")
        return path.resolve()
    executable = shutil.which("llama-quantize")
    if executable:
        return Path(executable)
    # Linux Ollama distributions ship a working quantizer beside their libraries.
    for path in (Path("/usr/local/lib/ollama/llama-quantize"),
                 Path("/usr/lib/ollama/llama-quantize"),
                 Path(".ollama-runtime/lib/ollama/llama-quantize")):
        if path.is_file() and os.access(path, os.X_OK):
            return path.resolve()
    if not shutil.which("cmake") or not shutil.which("c++"):
        raise RuntimeError("A llama-quantize executable is required. Install build tools with "
                           "sudo apt install cmake g++, or set LLAMA_QUANTIZE to its path.")
    build = source / "build-quantize"
    subprocess.run(["cmake", "-S", str(source), "-B", str(build), "-DGGML_CUDA=OFF",
                    "-DGGML_VULKAN=OFF", "-DGGML_METAL=OFF", "-DGGML_NATIVE=OFF",
                    "-DLLAMA_CURL=OFF"], check=True)
    subprocess.run(["cmake", "--build", str(build), "--target", "llama-quantize",
                    "--parallel", str(min(os.cpu_count() or 1, 4))], check=True)
    return (build / "bin" / "llama-quantize").resolve()


def valid_gguf(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        header = stream.read(24)
    return (len(header) == 24 and header[:4] == b"GGUF"
            and struct.unpack_from("<I", header, 4)[0] == 3
            and struct.unpack_from("<Q", header, 8)[0] > 0)


def conversion_recipe() -> dict:
    return {"model_id": magnet.MODEL_ID, "model_revision": magnet.REVISION,
            "converter_revision": LLAMA_CPP_REVISION, "quantization": "Q4_K_M"}


def cached_conversion(directory: Path) -> dict | None:
    from dyadic_sim.experiments.therapist_comparison.setup import read_json

    output = gguf_path(directory)
    receipt_path = output.with_suffix(".json")
    receipt = read_json(receipt_path) if receipt_path.exists() else {}
    if (all(receipt.get(key) == value for key, value in conversion_recipe().items())
            and valid_gguf(output) and output.stat().st_size == receipt.get("size")):
        return receipt
    return None


def prepare_gguf(directory: Path) -> tuple[Path, dict]:
    # Local import avoids a setup/conversion import cycle.
    from dyadic_sim.experiments.therapist_comparison.setup import atomic_json, read_json

    output = gguf_path(directory)
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt_path = output.with_suffix(".json")
    recipe = conversion_recipe()
    receipt = cached_conversion(directory)
    if receipt is not None:
        return output, receipt
    source = converter_source()
    quantizer = quantizer_binary(source)
    intermediate = output.parent / "Llama3-MAGneT-f16.gguf"
    intermediate_receipt = intermediate.with_suffix(".json")
    prior = read_json(intermediate_receipt) if intermediate_receipt.exists() else {}
    if not (prior.get("recipe") == recipe and valid_gguf(intermediate)
            and prior.get("size") == intermediate.stat().st_size):
        staged = intermediate.with_suffix(".gguf.part")
        print("Converting downloaded MAGneT weights to FP16 GGUF (CPU preprocessing).", flush=True)
        subprocess.run([sys.executable, str(source / "convert_hf_to_gguf.py"), str(directory),
                        "--outfile", str(staged), "--outtype", "f16"], check=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        if not valid_gguf(staged):
            raise RuntimeError("Converter did not produce a complete GGUF header")
        staged.replace(intermediate)
        atomic_json(intermediate_receipt, {"recipe": recipe, "size": intermediate.stat().st_size})
    staged = output.with_suffix(".gguf.part")
    print("Quantizing GGUF to Q4_K_M using llama-quantize.", flush=True)
    subprocess.run([str(quantizer), str(intermediate), str(staged), "Q4_K_M"], check=True)
    if not valid_gguf(staged):
        raise RuntimeError("Quantizer did not produce a complete GGUF header")
    staged.replace(output)
    with quantizer.open("rb") as stream:
        quantizer_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    with output.open("rb") as stream:
        output_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    receipt = {**recipe, "quantizer": str(quantizer), "quantizer_sha256": quantizer_hash,
               "size": output.stat().st_size, "sha256": output_hash}
    atomic_json(receipt_path, receipt)
    # This intermediate is reproducible and costs ~16 GB. Keep the original HF weights.
    intermediate.unlink()
    intermediate_receipt.unlink()
    return output, receipt
