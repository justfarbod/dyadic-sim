"""Regression checks for Ollama 0.35's separate Safetensors/GGUF quantizers."""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import pytest

from dyadic_sim.experiments.therapist_comparison import gguf
from dyadic_sim.experiments.therapist_comparison.setup import read_json
from dyadic_sim.generation.agents import magnet


def write_fake_gguf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 1, 1) + b"fixture content")


def test_conversion_quantization_and_cache_reuse(tmp_path, monkeypatch):
    source = tmp_path / "converter"
    quantizer = tmp_path / "llama-quantize"
    quantizer.write_bytes(b"fixture quantizer binary")
    monkeypatch.setattr(gguf, "converter_source", lambda: source)
    monkeypatch.setattr(gguf, "quantizer_binary", lambda source: quantizer)
    calls = []

    def command(argv, **kwargs):
        calls.append((argv, kwargs))
        if "--outfile" in argv:
            write_fake_gguf(Path(argv[argv.index("--outfile") + 1]))
        else:
            assert argv[-1] == "Q4_K_M"
            write_fake_gguf(Path(argv[2]))

    monkeypatch.setattr(gguf.subprocess, "run", command)
    output, receipt = gguf.prepare_gguf(tmp_path)
    assert len(calls) == 2
    assert calls[0][0][-2:] == ["--outtype", "f16"]
    assert calls[0][1]["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert receipt["model_revision"] == magnet.REVISION
    assert receipt["converter_revision"] == gguf.LLAMA_CPP_REVISION
    assert receipt["quantization"] == "Q4_K_M"
    assert len(receipt["sha256"]) == 64
    assert gguf.valid_gguf(output)
    assert not (output.parent / "Llama3-MAGneT-f16.gguf").exists()
    assert gguf.prepare_gguf(tmp_path) == (output, receipt)
    assert len(calls) == 2


def test_failed_quantizer_reuses_completed_fp16_and_rejects_partial_output(tmp_path, monkeypatch):
    quantizer = tmp_path / "quantizer"
    quantizer.write_bytes(b"binary")
    monkeypatch.setattr(gguf, "converter_source", lambda: tmp_path)
    monkeypatch.setattr(gguf, "quantizer_binary", lambda source: quantizer)
    calls = []

    def command(argv, **kwargs):
        calls.append(argv)
        if "--outfile" in argv:
            write_fake_gguf(Path(argv[argv.index("--outfile") + 1]))
        elif len(calls) == 2:
            Path(argv[2]).write_bytes(b"partial")
            raise subprocess.CalledProcessError(1, argv)
        else:
            write_fake_gguf(Path(argv[2]))

    monkeypatch.setattr(gguf.subprocess, "run", command)
    with pytest.raises(subprocess.CalledProcessError):
        gguf.prepare_gguf(tmp_path)
    assert not gguf.gguf_path(tmp_path).exists()
    assert (gguf.gguf_path(tmp_path).parent / "Llama3-MAGneT-f16.gguf").exists()
    output, _ = gguf.prepare_gguf(tmp_path)
    assert len(calls) == 3
    assert sum("--outfile" in call for call in calls) == 1
    assert gguf.valid_gguf(output)


@pytest.mark.parametrize("header", [b"", b"GGUF", b"Safetensors",
    struct.pack("<4sIQQ", b"GGUF", 3, 0, 1)])
def test_invalid_gguf_not_reused(tmp_path, header):
    path = tmp_path / "broken.gguf"
    path.write_bytes(header)
    assert not gguf.valid_gguf(path)


def test_artifact_size_change_forces_reconversion(tmp_path, monkeypatch):
    from dyadic_sim.experiments.therapist_comparison.setup import atomic_json

    path = gguf.gguf_path(tmp_path)
    write_fake_gguf(path)
    atomic_json(path.with_suffix(".json"), {"model_id": magnet.MODEL_ID,
        "model_revision": magnet.REVISION, "converter_revision": gguf.LLAMA_CPP_REVISION,
        "quantization": "Q4_K_M", "size": path.stat().st_size + 100})
    monkeypatch.setattr(gguf, "converter_source", lambda: (_ for _ in ()).throw(RuntimeError("convert again")))
    with pytest.raises(RuntimeError, match="convert again"):
        gguf.prepare_gguf(tmp_path)
    assert read_json(path.with_suffix(".json"))["size"] != path.stat().st_size


def test_space_check_accounts_for_completed_downloads_and_import(tmp_path):
    from dyadic_sim.experiments.therapist_comparison.setup import (
        _required_space,
        atomic_json,
    )

    missing = [magnet.OLLAMA_MODEL, "qwen2.5:7b", "qwen2.5:14b"]
    fresh = _required_space(tmp_path, missing, False)
    (tmp_path / "weights.safetensors").write_bytes(b"fixture")
    atomic_json(tmp_path / "model.safetensors.index.json", {"weight_map": {"tensor": "weights.safetensors"}})
    downloaded = _required_space(tmp_path, missing, False)
    assert downloaded < fresh
    assert _required_space(tmp_path, ["qwen2.5:7b"], True) == 8 * 2**30
