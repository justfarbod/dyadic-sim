"""Audit exact patient repeats without saving patient text."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import median

from dyadic_sim.analysis.realism import DATASETS, LOCAL, window
from dyadic_sim.cli.compare_realism import write_csv

out = Path(__file__).parent
base = out.parent / "realism"
external = Path(json.loads((base / "report.json").read_text())["external_dir"])
native = Path("data/v6_replications/data/sessions")
events = []
totals = []


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


rows = read(out / "sessions.csv")
others = read(base / "sessions.csv")
for dataset in ("llama", "mistral", "qwen", *DATASETS):
    ext = dataset in DATASETS
    group = [
        r
        for r in (others if ext else rows)
        if r.get("pair", r.get("dataset")) == dataset
    ]
    repeats = []
    for r in group:
        count = round(float(r["patient_repeat_pct"]) / 10)
        if not count:
            continue
        sid = r["session_id"]
        folder = (external / dataset if ext else native) / sid
        if not ext:
            assert (
                hashlib.sha256((folder / "transcript.jsonl").read_bytes()).hexdigest()
                == r["transcript_sha256"]
            )
        p = [
            t
            for k, t in window(folder, dataset if ext else LOCAL, 10)
            if k == "patient"
        ]
        assert len(p) == 10 and len(set(p)) == 10 - count
        for i, t in enumerate(p):
            if t not in p[:i]:
                continue
            repeats.append(
                {
                    "dataset": dataset,
                    "session_id": sid,
                    "turn": i + 1,
                    "first_occurrence": p.index(t) + 1,
                    "immediate": t == p[i - 1],
                    "words": len(t.split()),
                }
            )
    lengths = [e["words"] for e in repeats]
    totals.append(
        {
            "dataset": dataset,
            "eligible": len(group),
            "sessions_with_repeat": len({r["session_id"] for r in repeats}),
            "duplicate_turns": len(repeats),
            "immediate": sum(e["immediate"] for e in repeats),
            "median_words": median(lengths) if lengths else None,
            "min_words": min(lengths, default=None),
            "max_words": max(lengths, default=None),
        }
    )
    events.extend(repeats)
write_csv(out / "repeats.csv", totals)
write_csv(out / "repeat_events.csv", events)
