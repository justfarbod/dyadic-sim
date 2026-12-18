"""Score a fixed copy of the verification index. Run from the repository root."""

import csv
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dyadic_sim.analysis.realism import LOCAL, measure, summarize, window
from dyadic_sim.analysis.realism_judge import LABELS, OPTIONS, rate, resolve
from dyadic_sim.analysis.realism_sources import G2C, PSI, markers, prompts
from dyadic_sim.cli.compare_realism import write_csv

out = Path(__file__).parent
base = Path("data/results/realism")
cache = Path("data/realism_cache")
previous = json.loads((base / "report.json").read_text())
judge = previous["judge"]
assert (
    previous["patient_turns"],
    judge["options"],
    judge["therapy_eval_revision"],
    previous["psi_bench_revision"],
) == (10, OPTIONS, G2C, PSI)
templates = prompts(cache)
patterns = markers(cache)
model = judge["model"]
digest = resolve(model)
assert digest == judge["digest"]
sessions = Path("data/v6_replications/data/sessions")
grid = list(csv.DictReader((out / "index.csv").open()))
records = [r for r in grid if r["status"] == "verified"]
assert len(grid) == len({i["case_name"] for i in grid}) == 540
assert len({i["session_id"] for i in records}) == len(records)
messages = {}
for r in records:
    sid = r["session_id"]
    folder = sessions / sid
    meta = json.loads((folder / "metadata.json").read_text())
    assert (
        meta["generation_version"] == 6
        and meta["turn_count"] == 10
        and r["turns"] == "10"
    )
    assert all(str(v) == r[k] for k, v in meta["replication_design"].items())
    assert meta["case_name"] == r["case_name"] and all(
        meta[k] == r[k] for k in ("patient_model", "therapist_model")
    )
    assert (
        hashlib.sha256((folder / "transcript.jsonl").read_bytes()).hexdigest()
        == r["transcript_sha256"]
    )
    assert len(meta["patient_symptom_levels"]) == 9 and all(
        v
        == (
            "nearly every day"
            if r["level"] == "3" and k == r["target"]
            else "not at all"
        )
        for k, v in meta["patient_symptom_levels"].items()
    )
    messages[sid] = window(folder, LOCAL, 10)
    assert len(messages[sid]) == 21
print("validated", len(records), flush=True)
rows = [r | measure(messages[r["session_id"]], patterns) for r in records]
write_csv(out / "sessions.csv", rows)
stats = [
    summarize(
        name, [r for r in rows if name == "all" or r["pair"] == name], patterns, 10
    )[0]
    for name in ["all", "llama", "mistral", "qwen"]
]
write_csv(out / "text.csv", stats)
if "--text-only" in sys.argv:
    sys.exit()


def one(sid):
    for attempt in range(3):
        try:
            val = rate(messages[sid], templates, model, digest, cache / "predictions")
            for k, labels in LABELS.items():
                assert len(val[k]) == 10 and set(val[k]) <= set(labels)
            assert all(
                type(val[k]) is int and val[k] in range(5)
                for k in ("flow", "authenticity")
            )
            return val
        except Exception as e:
            print("retry", sid, repr(e)[:95], flush=True)
            if attempt == 2:
                raise
            time.sleep(2**attempt)


start = time.monotonic()
ids = list(messages)
random.Random(42).shuffle(ids)
ok = {}
with ThreadPoolExecutor(max_workers=int(os.environ.get("WORKERS", "7"))) as pool:
    jobs = {pool.submit(one, sid): sid for sid in ids}
    with (out / "ratings.partial").open("w") as stream:
        for fut in as_completed(jobs):
            sid = jobs[fut]
            try:
                ok[sid] = fut.result()
            except (ValueError, KeyError, TypeError, AssertionError, OSError):
                print("failed", sid, flush=True)
                continue
            print(json.dumps(dict(session_id=sid, **ok[sid])), file=stream, flush=True)
            if len(ok) % 10 == 0 or len(ok) <= 3:
                print("rated", len(ok), round(time.monotonic() - start, 1), flush=True)
assert len(ok) == len(records)
(out / "ratings.partial").replace(out / "ratings.jsonl")
print("finished", len(ok), round(time.monotonic() - start, 1))
