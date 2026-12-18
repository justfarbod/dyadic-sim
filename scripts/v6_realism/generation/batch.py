"""Generate or verify the 540-session v6 replication study in an isolated root."""

import csv
import fcntl
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "snapshot"))
from dyadic_sim.cli.run_symptom_experiments import (
    build_single_symptom_case,
    load_case,
    write_case,
)
from dyadic_sim.core.vocabulary import KEYS
from dyadic_sim.generation.dyad import Dyad, console
from dyadic_sim.generation.priors.patient_prior import build_patient_prior
from dyadic_sim.generation.utterance import GENERATION_VERSION, clean_utterance
from dyadic_sim.scoring.config import FREQUENCY_VALUES

console.quiet = True
Q = "qwen3.5-397b-a17b"
M = "mistral-nemo"
L = "llama3.1"
pairs = {"mistral": (M, M), "llama": (L, L), "qwen": (Q, M)}
anchors = {0: "not at all", 3: "nearly every day"}
sessions = Path("data/sessions")
assert GENERATION_VERSION == 6 and len(KEYS) == 9
assert all(FREQUENCY_VALUES[v] == k for k, v in anchors.items())


def log(*args):
    print(datetime.now().astimezone().isoformat(timespec="seconds"), *args, flush=True)


def write(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def design():
    for pair, (patient, therapist) in pairs.items():
        for rep in range(1, 11):
            conditions = [(k, l) for k in KEYS for l in anchors]
            random.Random(20261216 + rep).shuffle(conditions)
            for symptom, level in conditions:
                name = f"v6_{pair}_l{level}_no_complaint_{symptom}_run_{rep}"
                yield {
                    "case_name": name,
                    "pair": pair,
                    "patient_model": patient,
                    "therapist_model": therapist,
                    "target": symptom,
                    "level": level,
                    "replication": rep,
                }


def levels(cell):
    return {
        k: anchors[cell["level"]] if k == cell["target"] else anchors[0] for k in KEYS
    }


def prepare():
    grid = list(design())
    assert len({c["case_name"] for c in grid}) == len(grid) == 540
    assert not Path("design.csv").exists()
    base = load_case("no_complaint")
    for cell in grid:
        name = cell["case_name"]
        write_case(
            name,
            build_single_symptom_case(base, cell["target"], anchors[cell["level"]]),
        )
        assert build_patient_prior(name).symptom_levels == levels(cell)
    with Path("design.csv").open("x") as out:
        writer = csv.DictWriter(out, fieldnames=grid[0])
        writer.writeheader()
        writer.writerows(grid)
    models = httpx.get("http://127.0.0.1:11434/api/tags").json()["models"]
    digests = {
        m["name"].removesuffix(":latest"): m["digest"]
        for m in models
        if m["name"] in (L + ":latest", M + ":latest")
    }
    assert set(digests) == {M, L}
    write(
        Path("design.json"),
        {
            "version": 6,
            "commit": "c247ba3f19d8571fc70bac2fa008a22d0fa0b153",
            "pairs": pairs,
            "local_models": digests,
            "turns": 10,
            "temperature": 0.7,
            "max_tokens": 300,
            "orientation": "cbt",
            "anchors": anchors,
            "case": "no_complaint",
            "injection": "all_nine",
            "control": "all nine explicitly absent, separate sessions by target",
            "sessions": 540,
        },
    )
    sessions.mkdir(parents=True, exist_ok=True)
    log("Prepared", len(grid), "sessions")


def existing():
    found = {}
    for path in sessions.glob("*/metadata.json"):
        m = json.loads(path.read_bytes())
        assert m["session_id"] == path.parent.name and m["case_name"] not in found
        found[m["case_name"]] = m
    return found


def validate(c, m):
    assert all(c[k] == m[k] for k in ("case_name", "therapist_model", "patient_model"))
    assert m["generation_version"] == 6 and m["orientation"] == "cbt"
    assert m["patient_symptom_levels"] == levels(c)
    assert m["patient_symptoms"] == build_patient_prior(c["case_name"]).symptoms
    if "replication_design" in m:
        assert c == m["replication_design"]
    path = sessions / m["session_id"] / "transcript.jsonl"
    rows = (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )
    assert len(rows) <= 10
    for i, r in enumerate(rows, 1):
        assert (
            r["turn"] == i and r["patient_text"].strip() and r["therapist_text"].strip()
        )
        assert (
            r["patient_model"] == c["patient_model"]
            and r["therapist_model"] == c["therapist_model"]
        )
    return len(rows)


def guard(agent):
    original = agent.complete

    def complete(**kwargs):
        for _ in range(4):
            answer = original(**kwargs)
            if answer.content and clean_utterance(answer.content.strip()).strip():
                return answer
            log("Retry blank local output", agent.model)
        raise RuntimeError("Several blank local outputs")

    agent.complete = complete


def work(worker):
    with open(worker + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_queue(worker)


def run_queue(worker):
    remote = None
    if worker == "saia":
        from remote import Saia

        remote = Saia()
        os.environ["OPENAI_API_KEY"] = "unused"
        os.environ["OPENAI_BASE_URL"] = "https://chat-ai.academiccloud.de/v1"
    found = existing()
    config = json.loads(Path("design.json").read_text())
    for c in design():
        if (c["pair"] == "qwen") != (worker == "saia"):
            continue
        name = c["case_name"]
        m = found.get(name)
        if (
            m
            and validate(c, m) == 10
            and m["turn_count"] == 10
            and m.get("replication_design") == c
        ):
            continue
        local = {
            entry["name"]: entry["digest"]
            for entry in httpx.get(
                "http://127.0.0.1:11434/api/tags", timeout=40
            ).json()["models"]
        }
        assert all(local[k + ":latest"] == v for k, v in config["local_models"].items())
        assert build_patient_prior(name).symptom_levels == levels(c)
        d = Dyad(
            therapist_model=c["therapist_model"],
            patient_model=c["patient_model"],
            case_name=name,
            orientation="cbt",
            session_id=m["session_id"] if m else None,
        )
        assert d.therapist_agent.base_url == "http://127.0.0.1:11434"
        guard(d.therapist_agent)
        if remote:
            assert d.patient_agent.model == Q
            d.patient_agent.complete = remote.complete
        else:
            assert d.patient_agent.base_url == "http://127.0.0.1:11434"
            guard(d.patient_agent)
        d.session.save_metadata(
            {
                "replication_design": c,
                "patient_provider": "saia" if remote else "ollama",
                "therapist_provider": "ollama",
            }
        )
        log("Starting", name, d.session.session_id, "saved turns", d.session.turn_count)
        while d.session.turn_count < 10:
            d.run(n_turns=1, max_tokens=300)
            write(
                Path(worker + ".json"),
                {
                    "updated": datetime.now().astimezone().isoformat(),
                    "case": name,
                    "session": d.session.session_id,
                    "turn": d.session.turn_count,
                },
            )
        saved = json.loads((d.session.session_dir / "metadata.json").read_text())
        assert validate(c, saved) == saved["turn_count"] == 10
        log("Verified", name)
    if remote:
        remote.finish()
    log("Complete", worker)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "prepare":
        prepare()
    elif mode in ("local", "saia"):
        work(mode)
    else:
        raise SystemExit("Expected prepare/local/saia")
