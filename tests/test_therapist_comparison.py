"""Offline integration checks for the paired study and its scientific boundaries."""

from __future__ import annotations

import copy
import csv
import json
import sys
from types import SimpleNamespace

import pytest

import dyadic_sim.cli.compare_therapists as cli
from dyadic_sim.experiments.graph_profile.llm import Models
from dyadic_sim.experiments.graph_profile.pipeline import PROFILE_KEYS
from dyadic_sim.experiments.therapist_comparison import runner
from dyadic_sim.experiments.therapist_comparison import setup as setup_mod
from dyadic_sim.experiments.therapist_comparison.reporting import (
    ASPECTS,
    RATING_FIELDS,
    export_review,
    session_metrics,
    summarize_ratings,
    write_csv,
    write_report,
)
from dyadic_sim.experiments.therapist_comparison.setup import (
    atomic_json,
    prepare_models,
    read_json,
)
from dyadic_sim.generation.agents import magnet
from dyadic_sim.generation.agents.agent_factory import build_agent
from dyadic_sim.generation.agents.base_agent import AgentResponse
from dyadic_sim.generation.agents.ollama_runtime import OllamaRuntime
from dyadic_sim.generation.dyad import Dyad
from dyadic_sim.generation.priors.patient_prior import PatientPrior


class FakeRuntime:
    def __init__(self, *args, **kwargs):
        self.calls = []
        self.fail_therapist_once = False

    def chat(self, model, messages, **kwargs):
        self.calls.append({"model": model, "messages": messages, **kwargs})
        patient = "PROFILE-PRIVATE-SENTINEL" in messages[0]["content"]
        if not patient and self.fail_therapist_once:
            self.fail_therapist_once = False
            raise RuntimeError("interrupted therapist")
        return {"message": {"content": "I feel fine." if patient else "What would you like to discuss?"},
                "prompt_eval_count": 25, "eval_count": 8, "wall_seconds": 0.2,
                "done_reason": "stop"}


def profile():
    return {key: "PROFILE-PRIVATE-SENTINEL" if key == "functioning_and_relationships"
            else "I am doing fine." for key in PROFILE_KEYS}


def record(condition="no_symptoms", number=1):
    value = profile()
    return {"id": f"{condition}_{number:02d}", "condition": condition, "number": number,
            "profile": value, "profile_hash": runner.fingerprint(value), "graph_hash": "graph-hash"}


@pytest.fixture
def design():
    value = copy.deepcopy(runner.default_design())
    value.update(conditions=["no_symptoms"], turns=2)
    return value


def test_model_registration_and_role_defaults():
    assert build_agent(magnet.OLLAMA_MODEL, "therapist").model == magnet.OLLAMA_MODEL
    models = Models(therapist=magnet.OLLAMA_MODEL)
    assert models.patient_model == models.dialogue == "mistral-nemo"
    assert models.therapist_model == magnet.OLLAMA_MODEL
    assert magnet.OLLAMA_MODEL in models.required()
    assert magnet.resolve_prompt("auto", magnet.OLLAMA_MODEL) == "magnet"
    assert magnet.resolve_prompt("cbt", magnet.OLLAMA_MODEL) == "cbt"
    assert magnet.resolve_prompt("auto", "mistral-nemo") == "cbt"


def test_magnet_input_only_uses_public_dialogue():
    system, messages = magnet.counselor_context([("Public client turn", "Public counselor turn")], "Latest client")
    assert system == magnet.SYSTEM_PROMPT
    assert len(messages) == 1
    assert "Client Information:\nNot provided" in messages[0].content
    assert "Reason for seeking counseling:\nNot provided" in messages[0].content
    assert "Client: Public client turn\nCounselor: Public counselor turn\nClient: Latest client" in messages[0].content


def test_context_counts_complete_template_and_reserves_output(monkeypatch):
    observed = []

    class Tokenizer:
        def encode(self, content, **kwargs):
            observed.append((content, kwargs))
            return SimpleNamespace(ids=range(8000))

    monkeypatch.setattr(magnet, "_tokenizer", lambda path: Tokenizer())
    messages = [{"role": "system", "content": "  system  "}, {"role": "user", "content": "history"}]
    with pytest.raises(ValueError, match="history was not truncated"):
        magnet.check_context(messages, 300)
    assert magnet.check_context(messages, 192) == 8000
    rendered = observed[0][0]
    assert rendered.count("<|begin_of_text|>") == 1
    assert rendered.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")
    assert observed[0][1] == {"add_special_tokens": False}


def test_gpu_enforcement_checks_actual_ollama_memory(monkeypatch):
    runtime = OllamaRuntime(require_gpu=True)
    calls = []

    def request(path, body=None):
        calls.append((path, body))
        return {"models": [{"name": "mistral-nemo:latest", "size_vram": 0}]}

    monkeypatch.setattr(runtime, "request", request)
    with pytest.raises(RuntimeError, match="refusing CPU"):
        runtime.chat("mistral-nemo", [{"role": "user", "content": "Hi"}])
    assert not any(path == "/api/chat" for path, _ in calls)
    monkeypatch.setattr(runtime, "request", lambda *args: {
        "models": [{"name": "mistral-nemo:latest", "size_vram": 1024}]})
    runtime.ensure_gpu("mistral-nemo")


def test_gpu_checked_again_after_generation(monkeypatch):
    runtime = OllamaRuntime(require_gpu=True)
    monkeypatch.setattr(runtime, "ensure_gpu", lambda model: None)
    monkeypatch.setattr(runtime, "request", lambda *args: {"message": {"content": "Hello"}})
    monkeypatch.setattr(runtime, "assert_gpu", lambda model: (_ for _ in ()).throw(RuntimeError("lost GPU")))
    with pytest.raises(RuntimeError, match="lost GPU"):
        runtime.chat("mistral-nemo", [])


def test_missing_driver_stops_before_download(monkeypatch):
    runtime = OllamaRuntime(require_gpu=True)
    monkeypatch.setattr(runtime, "check_nvidia", lambda: (_ for _ in ()).throw(RuntimeError("GPU required")))
    monkeypatch.setattr(runtime, "request", lambda *args: pytest.fail("must stop before setup"))
    with pytest.raises(RuntimeError, match="GPU required"):
        prepare_models(runtime)


def test_remote_and_cloud_inference_rejected():
    with pytest.raises(ValueError, match="localhost"):
        OllamaRuntime("https://example.org")
    with pytest.raises(ValueError, match="Cloud"):
        OllamaRuntime().chat("gpt-oss:120b-cloud", [])


def test_interrupted_session_resumes_pending_patient_without_duplicates(tmp_path, design):
    runtime = FakeRuntime()
    runtime.fail_therapist_once = True
    value = record()
    with pytest.raises(RuntimeError, match="interrupted"):
        runner.run_session(tmp_path, value, "magnet", design, runtime, 0)
    folder = tmp_path / "sessions" / value["id"] / "magnet"
    state = read_json(folder / "state.json")
    assert state["pending_patient"]["text"] == "I feel fine."
    assert state["turns"] == []
    runner.run_session(tmp_path, value, "magnet", design, runtime, 0)
    assert len(read_json(folder / "state.json")["turns"]) == 2
    assert len((folder / "transcript.jsonl").read_text().splitlines()) == 2
    patient_calls = [call for call in runtime.calls if "PROFILE-PRIVATE-SENTINEL" in call["messages"][0]["content"]]
    assert len(patient_calls) == 2
    for call in runtime.calls:
        if call["model"] == magnet.OLLAMA_MODEL:
            assert "PROFILE-PRIVATE-SENTINEL" not in json.dumps(call["messages"])
    previous = len(runtime.calls)
    runner.run_session(tmp_path, value, "magnet", design, runtime, 0)
    assert len(runtime.calls) == previous
    changed = copy.deepcopy(value)
    changed["profile_hash"] = "changed"
    with pytest.raises(ValueError, match="identity changed"):
        runner.run_session(tmp_path, changed, "magnet", design, runtime, 0)


def test_manifest_round_trip_and_changed_models_rejected(tmp_path, design):
    provenance = {"models": {"nemo": {"digest": "123"}}}
    runner.lock_manifest(tmp_path, design, provenance)
    runner.lock_manifest(tmp_path, design, provenance)
    with pytest.raises(ValueError, match="different design"):
        runner.lock_manifest(tmp_path, design, {"models": {"nemo": {"digest": "456"}}})
    changed = copy.deepcopy(design)
    changed["temperature"] = 0.1
    with pytest.raises(ValueError, match="different design"):
        runner.lock_manifest(tmp_path, changed, provenance)


@pytest.fixture
def offline_inputs(monkeypatch):
    calls = {"graphs": 0, "profiles": 0}

    def graph(*args, **kwargs):
        calls["graphs"] += 1
        return {"nodes": [], "edges": []}

    def profiles(*args):
        calls["profiles"] += 1
        return [profile(), profile()]

    monkeypatch.setattr(runner, "construct_graph", graph)
    monkeypatch.setattr(runner, "generate_profiles", profiles)
    monkeypatch.setattr(runner, "CompletionClient", lambda *args, **kwargs: None)
    return calls


def test_full_40_session_cli_offline(tmp_path, monkeypatch, offline_inputs):
    runtime = FakeRuntime()
    monkeypatch.setattr(cli, "OllamaRuntime", lambda **kwargs: runtime)
    monkeypatch.setattr(cli, "prepare_models", lambda *args, **kwargs: {"models": {"fake": "digest"}})
    args = SimpleNamespace(output_dir=tmp_path, check=False, summarize_ratings=False, ratings_file=None)
    cli.execute(args)
    assert offline_inputs == {"graphs": 10, "profiles": 10}
    states = list(tmp_path.glob("sessions/*/*/state.json"))
    assert len(states) == 40
    assert all(len(read_json(path)["turns"]) == 10 for path in states)
    assert len(runtime.calls) == 800
    cli.execute(args)
    assert len(runtime.calls) == 800
    assert offline_inputs == {"graphs": 10, "profiles": 10}
    metrics = read_json(tmp_path / "session_metrics.json")
    assert len(metrics) == 40 and all(row["status"] == "completed" for row in metrics)
    assert len(list((tmp_path / "human_review").glob("P*.md"))) == 20
    for path in (tmp_path / "human_review").glob("*"):
        text = path.read_text().lower()
        assert all(name not in text for name in ("magnet", "mistral", "llama", str(tmp_path)))
    # Both arms use byte-identical source profile hashes, patient seed schedule, and settings.
    for pair in tmp_path.glob("sessions/*"):
        a, b = [read_json(pair / arm / "state.json") for arm in ("nemo", "magnet")]
        assert a["identity"]["profile_hash"] == b["identity"]["profile_hash"]
        assert [row["patient_request"]["seed"] for row in a["turns"]] == [row["patient_request"]["seed"] for row in b["turns"]]
    # Metadata/source pool changes are caught, even after sessions have completed.
    path = tmp_path / "inputs" / "no_symptoms" / "profiles.json"
    atomic_json(path, [profile(), {**profile(), "social_support": "edited"}])
    with pytest.raises(ValueError, match="changed or removed"):
        cli.execute(args)


def test_arm_order_alternates(tmp_path, design, monkeypatch):
    order = []
    monkeypatch.setattr(runner, "run_session", lambda *args: order.append(args[2]))
    runner.run_sessions(tmp_path, [record(number=1), record(number=2)], design, FakeRuntime())
    assert order == ["nemo", "magnet", "magnet", "nemo"]


def test_metrics_use_preceding_question_and_keep_evidence_sources_separate(tmp_path, design):
    value = record("sleep_problems")
    runtime = FakeRuntime()
    runner.run_session(tmp_path, value, "nemo", design, runtime, 0)
    folder = tmp_path / "sessions" / value["id"] / "nemo"
    state = read_json(folder / "state.json")
    state["turns"][0].update(patient_text="I am doing fine.", therapist_text="Have you had trouble sleeping?")
    state["turns"][1].update(patient_text="Yes.", therapist_text="Have you had trouble sleeping?")
    atomic_json(folder / "state.json", state)
    result = session_metrics(folder, value, "nemo", 2)
    assert "sleep_problems" not in result["direct_symptoms"]
    assert "sleep_problems" in result["confirmed_symptoms"]
    assert "sleep_problems" in result["therapist_symptom_vocabulary"]
    assert result["target_detected"] is True
    assert result["evidence"]["confirmations"]["sleep_problems"][0]["turn"] == 2
    assert result["repeated_therapist_responses"] == 1
    assert result["mean_therapist_seconds"] == pytest.approx(0.2)


def test_review_ratings_preserved_and_summary_unblinds_correctly(tmp_path, design):
    value = record()
    for arm in design["arms"]:
        runner.run_session(tmp_path, value, arm, design, FakeRuntime(), 0)
    export_review(tmp_path, [value], design)
    keys = read_json(tmp_path / "unblinded" / "identity_key.json")
    row = {field: "" for field in RATING_FIELDS}
    row.update(pair_id="P001", reviewer_id="r1", preference="A", evidence="See turn 2.")
    row.update({f"{side}_{aspect}": "4" for side in "AB" for aspect in ASPECTS})
    ratings = tmp_path / "human_review" / "ratings.csv"
    write_csv(ratings, [row], RATING_FIELDS)
    write_report(tmp_path, [value], design)
    with ratings.open() as stream:
        assert next(iter(csv.DictReader(stream)))["reviewer_id"] == "r1"
    result = summarize_ratings(tmp_path)
    assert result["complete_ratings"] == 1
    assert result["preferences"] == {keys[0]["A"]: 1}
    row["A_safety"] = "9"
    write_csv(ratings, [row], RATING_FIELDS)
    with pytest.raises(ValueError, match="Invalid score"):
        summarize_ratings(tmp_path)


def test_check_does_not_create_output(tmp_path, monkeypatch):
    missing = tmp_path / "not_created"
    monkeypatch.setattr(cli, "prepare_models", lambda *args, **kwargs: {"gpu": "fake"})
    monkeypatch.setattr(sys, "argv", ["compare_therapists.py", "--check", "--output-dir", str(missing)])
    assert cli.main() == 0
    assert not missing.exists()


def test_modelfile_has_exact_context_and_stops(tmp_path):
    text = magnet.modelfile(tmp_path)
    assert "PARAMETER num_ctx 8192" in text
    assert '<|begin_of_text|>' in text
    assert 'PARAMETER stop "<|eot_id|>"' in text
    assert "trim" not in text  # no unsupported Go-template function


def test_install_pins_checkpoint_quantizes_and_reuses_verified_import(tmp_path, monkeypatch):
    import huggingface_hub

    installed, commands, downloads = {}, [], []
    directory = tmp_path / "weights"
    monkeypatch.setattr(magnet, "model_directory", lambda: directory)
    monkeypatch.setattr(magnet, "check_context", lambda *args: 10)
    monkeypatch.setattr(setup_mod, "_disk_space", lambda *args: None)
    monkeypatch.setattr(setup_mod.shutil, "which", lambda name: "/fake/ollama")

    class Runtime:
        base_url = "http://localhost:11434"
        canonical = staticmethod(OllamaRuntime.canonical)

        def check_nvidia(self):
            return "Fake NVIDIA GPU"

        def tags(self):
            return installed

        def ensure_gpu(self, model):
            assert self.canonical(model) in installed

        def request(self, path, body=None):
            if path == "/api/version":
                return {"version": "0.35.0"}
            assert path == "/api/show"
            return {"details": {"quantization_level": "Q4_K_M"},
                    "model_info": {"llama.context_length": 8192},
                    "template": magnet.OLLAMA_TEMPLATE, "parameters": "num_ctx 8192"}

    def download(**kwargs):
        downloads.append(kwargs)
        directory.mkdir()
        (directory / "tokenizer.json").write_text("{}")

    def command(argv, **kwargs):
        # Modern Ollama rejects GGUF quantization names on Safetensors imports.
        assert "--quantize" not in argv
        commands.append((argv, kwargs))
        installed[Runtime.canonical(argv[2])] = {"digest": "digest-" + argv[2]}

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setattr(setup_mod.subprocess, "run", command)
    from dyadic_sim.experiments.therapist_comparison.gguf import gguf_path

    monkeypatch.setattr(setup_mod, "prepare_gguf", lambda directory: (
        gguf_path(directory), {"quantization": "Q4_K_M", "sha256": "converted-digest"}))
    provenance = prepare_models(Runtime())
    assert downloads[0]["revision"] == magnet.REVISION
    assert downloads[0]["repo_id"] == magnet.MODEL_ID
    assert commands[0][0][0:3] == ["ollama", "create", magnet.OLLAMA_MODEL]
    assert str(gguf_path(directory).resolve()) in (directory / "Modelfile").read_text()
    assert all(call[1]["env"]["OLLAMA_HOST"] == Runtime.base_url for call in commands)
    assert len(provenance["models"]) == 4
    assert len(commands) == 4
    prepare_models(Runtime(), check_only=True)
    prepare_models(Runtime())
    assert len(commands) == 4 and len(downloads) == 1


def test_generation_settings_and_metrics_reach_native_api(monkeypatch):
    runtime = OllamaRuntime()
    captured = []
    monkeypatch.setattr(runtime, "request", lambda path, body: captured.append((path, body)) or {
        "message": {"content": "Hello"}, "eval_count": 3, "done_reason": "stop"})
    result = runtime.chat("mistral-nemo", [], seed=123)
    assert captured[0][1]["options"] == {"num_ctx": 8192, "num_predict": 300,
        "temperature": 0.7, "top_p": 0.9, "seed": 123}
    assert result["eval_count"] == 3 and result["wall_seconds"] >= 0


def test_dyad_auto_prompt_and_resume_reject_prompt_change(tmp_path, monkeypatch):
    import dyadic_sim.generation.dyad as dyad_mod
    import dyadic_sim.generation.session as session_mod

    captured = []

    class Agent:
        def __init__(self, model, role):
            self.model, self.role = model, role

        def complete(self, **kwargs):
            captured.append((self.role, kwargs))
            return AgentResponse(content="Public speech.", model=self.model)

    monkeypatch.setattr(dyad_mod, "build_agent", Agent)
    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path)
    dyad = Dyad(magnet.OLLAMA_MODEL, "mistral-nemo", "no_complaint", orientation="cbt",
                patient_prior=PatientPrior(case_name="no_complaint", profile_text="PRIVATE PROFILE"))
    dyad.run(n_turns=1)
    therapist = next(kwargs for role, kwargs in captured if role == "therapist")
    assert therapist["system_prompt"] == magnet.SYSTEM_PROMPT
    assert "PRIVATE PROFILE" not in str(therapist)
    metadata = read_json(dyad.session._metadata_path)
    assert metadata["therapist_prompt"] == "magnet"
    with pytest.raises(ValueError, match="different model or therapist prompt"):
        Dyad(magnet.OLLAMA_MODEL, "mistral-nemo", "no_complaint", orientation="cbt",
             session_id=dyad.session.session_id, therapist_prompt="cbt")


def test_summarize_ratings_does_not_initialize_runtime(tmp_path, design, monkeypatch, offline_inputs):
    records = runner.prepare_inputs(tmp_path, design)
    runner.lock_manifest(tmp_path, design, {"models": {}})
    runner.run_sessions(tmp_path, records, design, FakeRuntime())
    write_report(tmp_path, records, design)
    monkeypatch.setattr(cli, "OllamaRuntime", lambda **kwargs: pytest.fail("ratings must be offline"))
    args = SimpleNamespace(output_dir=tmp_path, summarize_ratings=True, check=False, ratings_file=None)
    cli.execute(args)
    assert read_json(tmp_path / "human_ratings_summary.json")["complete_ratings"] == 0


def test_incomplete_pair_is_not_exported(tmp_path, design):
    value = record()
    runner.run_session(tmp_path, value, "nemo", design, FakeRuntime(), 0)
    export_review(tmp_path, [value], design)
    assert not list((tmp_path / "human_review").glob("P*.md"))
