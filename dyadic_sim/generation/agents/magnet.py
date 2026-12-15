"""Pinned MAGneT artifacts, public-only counselor inputs, and token budgeting."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dyadic_sim.generation.agents.base_agent import Message

MODEL_ID = "UKPLab/Llama3-MAGneT"
REVISION = "f58ba6d5e8ccf563ee1da54e7378213523cf2b26"
OLLAMA_MODEL = "llama3-magnet:q4_k_m"
CONTEXT_LENGTH = 8192
SYSTEM_PROMPT = (
    "You are playing the role of a counselor in a psychological counseling session. "
    "Your task is to use the provided client information to generate the next counselor "
    "response in the dialogue by combining psychological techniques like reflections, "
    "questioning, providing solutions, normalizing and psychoeducation. The goal is to "
    "create a natural and engaging response that builds on the previous conversation. "
    "Please ensure that the response is empathetic and understanding of the client's issues "
    "and builds trust between the counselor and the client. Please be mindful to only generate "
    "the counselor response for a single turn, and do not include extra text like \"here is the "
    "next counselor utterance\" or \"Here is a possible next utterance\" or anything mentioning "
    "the used technique."
)

# This mirrors the pinned tokenizer's template exactly, including the single BOS.
OLLAMA_TEMPLATE = '''{{- range $i, $message := .Messages }}{{ if eq $i 0 }}<|begin_of_text|>{{ end }}<|start_header_id|>{{ $message.Role }}<|end_header_id|>

{{ $message.Content }}<|eot_id|>{{ end }}<|start_header_id|>assistant<|end_header_id|>

'''


def model_directory() -> Path:
    return Path(os.getenv("MAGNET_MODEL_DIR", "data/models/Llama3-MAGneT"))


def is_magnet(model: str) -> bool:
    return model.split(":")[0] == "llama3-magnet"


def resolve_prompt(mode: str, model: str) -> str:
    if mode not in {"auto", "cbt", "magnet"}:
        raise ValueError(f"Unknown therapist prompt: {mode}")
    return ("magnet" if is_magnet(model) else "cbt") if mode == "auto" else mode


def counselor_context(history: list[tuple[str, str]], latest: str, opening: str | None = None) -> tuple[str, list[Message]]:
    """Accept ONLY the public transcript, never a PatientPrior or source profile."""
    from dyadic_sim.generation.opening import opening_utterance

    lines = [f"Counselor: {opening if opening is not None else opening_utterance()}"]
    for patient, therapist in history:
        lines.extend((f"Client: {patient}", f"Counselor: {therapist}"))
    lines.append(f"Client: {latest}")
    content = (
        "Client Information:\nNot provided\n"
        "Reason for seeking counseling:\nNot provided\n"
        "Counseling Dialogue:\n" + "\n".join(lines)
    )
    return SYSTEM_PROMPT, [Message(role="user", content=content)]


def render_chat(messages: list[dict]) -> str:
    return (
        "<|begin_of_text|>"
        + "".join(
            f"<|start_header_id|>{message['role']}<|end_header_id|>\n\n"
            f"{message['content'].strip()}<|eot_id|>" for message in messages
        )
        + "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


@lru_cache(maxsize=4)
def _tokenizer(directory: str):
    from tokenizers import Tokenizer

    path = Path(directory) / "tokenizer.json"
    if not path.exists():
        raise RuntimeError("MAGneT tokenizer is missing. Run: uv run python compare_therapists.py")
    return Tokenizer.from_file(str(path))


def check_context(messages: list[dict], max_tokens: int) -> int:
    count = len(_tokenizer(str(model_directory())).encode(
        render_chat(messages), add_special_tokens=False).ids)
    if max_tokens < 1 or count + max_tokens > CONTEXT_LENGTH:
        raise ValueError(
            f"MAGneT context overflow: {count} input + {max_tokens} output tokens "
            f"exceeds {CONTEXT_LENGTH}. Reduce session length; history was not truncated."
        )
    return count


def modelfile(source: Path) -> str:
    return (
        f'FROM "{source.resolve()}"\n'
        f'TEMPLATE """{OLLAMA_TEMPLATE}"""\n'
        f"PARAMETER num_ctx {CONTEXT_LENGTH}\n"
        'PARAMETER stop "<|eot_id|>"\n'
        'PARAMETER stop "<|end_of_text|>"\n'
        'PARAMETER stop "<|start_header_id|>"\n'
    )
