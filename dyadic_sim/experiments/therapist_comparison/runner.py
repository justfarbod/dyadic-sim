"""Checkpoint shared inputs and both therapist arms without private-information leaks."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from dyadic_sim.core.vocabulary import KEYS
from dyadic_sim.experiments.graph_profile import prompts
from dyadic_sim.experiments.graph_profile.llm import CompletionClient, Models
from dyadic_sim.experiments.graph_profile.pipeline import (
    construct_graph,
    generate_profiles,
    profile_text,
    source_units,
)
from dyadic_sim.experiments.therapist_comparison.setup import atomic_json, read_json
from dyadic_sim.generation.agents import magnet
from dyadic_sim.generation.agents.base_agent import Message
from dyadic_sim.generation.agents.ollama_runtime import OllamaRuntime
from dyadic_sim.generation.opening import opening_utterance
from dyadic_sim.generation.priors.loader import load_patient_case
from dyadic_sim.generation.priors.patient_prior import PatientPrior
from dyadic_sim.generation.priors.therapist_prior import build_therapist_prior
from dyadic_sim.generation.turn_manager import (
    build_patient_context,
    build_therapist_context,
)
from dyadic_sim.generation.utterance import GENERATION_VERSION, clean_utterance

CONDITIONS = ("no_symptoms", *KEYS)
ARMS = {"nemo": {"model": "mistral-nemo", "prompt": "cbt"},
        "magnet": {"model": magnet.OLLAMA_MODEL, "prompt": "magnet"}}
GRAPH_MODELS = Models(process="qwen2.5:7b", themes="qwen2.5:7b", edges=("qwen2.5:14b",),
                      profile="mistral-nemo", judge="qwen2.5:7b", mode="local")


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def default_design() -> dict:
    return {"schema_version": 1, "conditions": list(CONDITIONS), "profiles_per_condition": 2,
            "turns": 10, "max_tokens": 300, "temperature": 0.7, "top_p": 0.9,
            "seed": 42, "frequency": "nearly every day", "arms": ARMS,
            "patient_model": "mistral-nemo", "generation_version": GENERATION_VERSION,
            "opening": opening_utterance(), "graph_models": asdict(GRAPH_MODELS),
            "source_case": load_patient_case("no_complaint"),
            "prompt_hashes": {"cbt": fingerprint(build_therapist_prior("cbt").build_system_prompt()),
                              "magnet": fingerprint(magnet.SYSTEM_PROMPT),
                              "magnet_format": fingerprint(magnet.counselor_context([], "")[1][0].content),
                              "graph": fingerprint({key: value for key, value in vars(prompts).items()
                                                    if key.endswith("_SYSTEM")})}}


def lock_manifest(output: Path, design: dict, provenance: dict) -> None:
    path = output / "manifest.json"
    expected = json.loads(json.dumps({"design": design, "runtime": provenance}))
    if path.exists():
        prior = read_json(path)
        if any(prior[key] != value for key, value in expected.items()):
            raise ValueError("Output directory belongs to a different design or model/runtime version. "
                             "Use a new --output-dir; existing sessions will not be overwritten.")
    else:
        atomic_json(path, {**expected, "created_at": datetime.now(UTC).isoformat()})


def prepare_inputs(output: Path, design: dict) -> list[dict]:
    """Construct each graph/profile pool once; both arms consume the same objects."""
    index_path = output / "inputs" / "index.json"
    index = read_json(index_path) if index_path.exists() else {}
    records = []
    for condition in design["conditions"]:
        folder = output / "inputs" / condition
        graph_path, profiles_path = folder / "source_graph.json", folder / "profiles.json"
        symptom = None if condition == "no_symptoms" else condition
        client = CompletionClient(GRAPH_MODELS, folder / "llm_trace.jsonl", require_gpu=True)
        if condition in index:
            if (not graph_path.exists() or not profiles_path.exists()
                    or fingerprint(read_json(graph_path)) != index[condition]["graph_hash"]
                    or fingerprint(read_json(profiles_path)) != index[condition]["profiles_hash"]):
                raise ValueError(f"Shared inputs were changed or removed for {condition}")
        else:
            print(f"Preparing shared inputs: {condition}", flush=True)
            if not graph_path.exists():
                units = source_units(design["source_case"], symptom, design["frequency"])
                graph = construct_graph(client, units, json.dumps(design["source_case"]),
                                        source_kind="prior_plus_phq9")
                atomic_json(graph_path, graph)
            if not profiles_path.exists():
                profiles = generate_profiles(client, read_json(graph_path), design["source_case"],
                                             symptom, design["frequency"])
                if len(profiles) != 2:
                    raise ValueError("Expected exactly two shared profiles")
                atomic_json(profiles_path, profiles)
            index[condition] = {"graph_hash": fingerprint(read_json(graph_path)),
                                "profiles_hash": fingerprint(read_json(profiles_path))}
            atomic_json(index_path, index)
        profiles = read_json(profiles_path)
        if len(profiles) != 2:
            raise ValueError(f"Expected two profiles for {condition}")
        for number, profile in enumerate(profiles, 1):
            records.append({"id": f"{condition}_{number:02d}", "condition": condition,
                            "number": number, "profile": profile,
                            "profile_hash": fingerprint(profile),
                            "graph_hash": index[condition]["graph_hash"]})
    return records


def therapist_context(mode: str, history: list[tuple[str, str]], latest: str, opening: str):
    if mode == "magnet":
        return magnet.counselor_context(history, latest, opening)
    return build_therapist_context(build_therapist_prior("cbt"), opening, history, latest)


def _messages(system: str, messages: list[Message]) -> list[dict]:
    return [{"role": "system", "content": system.strip()},
            *[{"role": message.role, "content": message.content.strip()} for message in messages]]


def _completion(runtime: OllamaRuntime, model: str, system: str, messages: list[Message],
                design: dict, seed: int) -> dict:
    request = _messages(system, messages)
    response = runtime.chat(model, request, max_tokens=design["max_tokens"],
                            temperature=design["temperature"], top_p=design["top_p"], seed=seed)
    raw = response["message"]["content"].strip()
    return {"text": clean_utterance(raw), "raw": raw, "model": model, "seed": seed,
            "messages": request,
            "metrics": {key: response.get(key) for key in (
                "wall_seconds", "total_duration", "load_duration", "prompt_eval_count",
                "eval_count", "eval_duration", "done_reason", "gpu")}}


def _write_transcript(folder: Path, rows: list[dict]) -> None:
    path = folder / "transcript.jsonl"
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                         encoding="utf-8")
    temporary.replace(path)


def run_session(output: Path, record: dict, arm_name: str, design: dict,
                runtime: OllamaRuntime, profile_index: int) -> None:
    arm = design["arms"][arm_name]
    folder = output / "sessions" / record["id"] / arm_name
    state_path = folder / "state.json"
    identity = {"profile_hash": record["profile_hash"], "graph_hash": record["graph_hash"],
                "arm": arm, "design_hash": fingerprint(design)}
    state = read_json(state_path) if state_path.exists() else {
        "identity": identity, "turns": [], "pending_patient": None, "status": "pending"}
    if state["identity"] != identity:
        raise ValueError("Session identity changed; refusing to resume")
    if len(state["turns"]) > design["turns"]:
        raise ValueError("Saved session exceeds requested length")
    folder.mkdir(parents=True, exist_ok=True)
    metadata = {"session_id": f"{record['id']}_{arm_name}", "patient_id": record["id"],
                "case_name": "no_complaint", "therapist_model": arm["model"],
                "patient_model": design["patient_model"], "therapist_prompt": arm["prompt"],
                "orientation": "cbt", "generation_version": GENERATION_VERSION,
                "conversation_language": "en", "initial_patient_prompt": design["opening"],
                "condition": record["condition"], "profile_hash": record["profile_hash"],
                "source_profile": record["profile"], "settings": {
                    key: design[key] for key in ("max_tokens", "temperature", "top_p", "seed")}}
    atomic_json(folder / "metadata.json", metadata)
    prior = PatientPrior(case_name="no_complaint", profile_text=profile_text(record["profile"]))
    try:
        while len(state["turns"]) < design["turns"]:
            turn = len(state["turns"]) + 1
            history = [(row["patient_text"], row["therapist_text"]) for row in state["turns"]]
            # Same seed schedule across arms; patient responses can diverge with dialogue context.
            seed = design["seed"] + profile_index * 1000 + turn * 2
            if state["pending_patient"] is None:
                system, messages = build_patient_context(
                    prior, design["opening"], history)
                state["pending_patient"] = _completion(runtime, design["patient_model"], system,
                                                       messages, design, seed)
                state["status"] = "running"
                atomic_json(state_path, state)
            patient = state["pending_patient"]
            system, messages = therapist_context(arm["prompt"], history, patient["text"], design["opening"])
            therapist = _completion(runtime, arm["model"], system, messages, design, seed + 1)
            state["turns"].append({
                "turn": turn, "patient_text": patient["text"], "therapist_text": therapist["text"],
                "patient_text_raw": patient["raw"], "therapist_text_raw": therapist["raw"],
                "patient_model": design["patient_model"], "therapist_model": arm["model"],
                "patient_tokens": patient["metrics"]["eval_count"],
                "therapist_tokens": therapist["metrics"]["eval_count"],
                "patient_request": patient, "therapist_request": therapist,
            })
            state["pending_patient"] = None
            atomic_json(state_path, state)
            _write_transcript(folder, state["turns"])
            print(f"{record['id']} / {arm_name}: {turn}/{design['turns']}", flush=True)
        state["status"] = "completed"
        state.pop("error", None)
        atomic_json(state_path, state)
        _write_transcript(folder, state["turns"])
    except Exception as exc:
        state["status"] = "failed"
        state["error"] = {"type": type(exc).__name__, "message": str(exc),
                          "at": datetime.now(UTC).isoformat()}
        atomic_json(state_path, state)
        _write_transcript(folder, state["turns"])
        raise


def run_sessions(output: Path, records: list[dict], design: dict, runtime: OllamaRuntime) -> None:
    for index, record in enumerate(records):
        order = ["nemo", "magnet"] if index % 2 == 0 else ["magnet", "nemo"]
        for arm in order:
            run_session(output, record, arm, design, runtime, index)


def blind_assignments(records: list[dict], seed: int) -> list[dict]:
    records = sorted(records, key=lambda record: record["id"])
    rng = random.Random(seed)
    records = rng.sample(records, len(records))
    return [{"pair_id": f"P{index:03d}", "record": record,
             "A": "nemo" if rng.getrandbits(1) else "magnet"}
            for index, record in enumerate(records, 1)]
