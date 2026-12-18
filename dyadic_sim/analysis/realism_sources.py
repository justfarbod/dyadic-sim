"""Hash-pinned published research resources. Read literal data only, never run remote code."""

import ast
import hashlib
import re
from pathlib import Path
from urllib.request import urlopen

PSI = "0c1cd498afe030cd96a43586a114877e8b4ec1f3"
G2C = "91df9951b41e6ab15272f43d6cef1b27214e513f"
_BASE = "https://raw.githubusercontent.com/"
_PSI = f"{_BASE}nguyenkhoihoang/PSI-Bench/{PSI}/psibench/"
_G2C = f"{_BASE}UKPLab/emnlp2026-graph2counsel/{G2C}/Therapy-Eval/prompts/"
SOURCES = {
    "flow": (
        _G2C + "flow.txt",
        "d62837b36a03a528997cf5a5e3ac1a3eddb430df8fa207051b1f04c47e8d75ca",
    ),
    "authenticity": (
        _G2C + "authenticity.txt",
        "7395274ec2bda41a2e2ea810edf1e6c617586e497d5865f4c556cc78089fe7de",
    ),
    "judge": (
        _PSI + "prompts/judge_prompt.py",
        "f7473dbfc928629fd29101c9cacbb8c28295c06fb831940f99a7fe705e442fc0",
    ),
    "markers": (
        _PSI + "eval/depressive_linguistic_markers.py",
        "5e63445cda1197f5bb45102f369aed4736d1507e15bb8659f15418b9805322f1",
    ),
}


def resource(cache: Path, name: str) -> str:
    url, digest = SOURCES[name]
    path = cache / digest
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=30) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected checksum for {name}")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data.decode()


def markers(cache: Path):
    for node in ast.parse(resource(cache, "markers")).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "DEPRESSIVE_MARKERS":
            return {
                key: [re.compile(p, re.IGNORECASE) for p in spec["patterns"]]
                for key, spec in ast.literal_eval(node.value).items()
            }
    raise ValueError("Missing PSI-Bench marker definitions")


def prompts(cache: Path):
    result = {k: [("user", resource(cache, k))] for k in ("flow", "authenticity")}
    functions = {
        "create_ptc_judge_single_turn_prompt": "ptc",
        "create_valence_judge_prompt": "valence",
    }
    for node in ast.parse(resource(cache, "judge")).body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            result[functions[node.name]] = ast.literal_eval(node.body[-1].value.args[0])
    if len(result) != 4:
        raise ValueError("Missing PSI-Bench prompts")
    return result
