"""Reproduce the v6 finished-session summary from the frozen files and reference tables."""

import csv
import hashlib
import json
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

from dyadic_sim.analysis.realism import DATASETS, compare, summarize
from dyadic_sim.analysis.realism_judge import (
    LABELS,
    progression_distance,
    summarize_ratings,
)
from dyadic_sim.analysis.realism_sources import markers
from dyadic_sim.cli.compare_realism import write_csv

out = Path(__file__).parent
base = Path("data/results/realism")
ref = json.loads((base / "report.json").read_text())
cache = Path("data/realism_cache")
patterns = markers(cache)
turns = 10
groups = ["llama", "mistral", "qwen"]


def readcsv(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def readratings(p):
    raw = [json.loads(line) for line in p.read_text().splitlines()]
    result = {r["session_id"]: r for r in raw}
    assert len(raw) == len(result)
    for r in raw:
        for key, labels in LABELS.items():
            assert len(r[key]) == 10 and set(r[key]) <= set(labels)
        assert all(
            type(r[k]) is int and r[k] in range(5) for k in ("flow", "authenticity")
        )
    return result


def numeric(row):
    d = dict(row)
    for k in list(d)[list(d).index("therapist_words_per_message") :]:
        d[k] = float(d[k]) if d[k] else None
    return d


records = readcsv(out / "index.csv")
rows = [numeric(row) for row in readcsv(out / "sessions.csv")]
assert len(rows) == len({r["session_id"] for r in rows})
assert {r["session_id"] for r in rows} == {
    r["session_id"] for r in records if r["status"] == "verified"
}
assert all(r["turns"] == "10" and r["status"] == "verified" for r in rows)
ratings = readratings(out / "ratings.jsonl")
assert set(ratings) == {r["session_id"] for r in rows}
assert len({r["transcript_sha256"] for r in rows}) == len(rows)


def extend(stats, p):
    for k in ("P", "T", "C", "F", "negative", "neutral", "positive"):
        stats[k + "_pct"] = 100 * statistics.mean(r[k] for r in p)
    for k in ("C", "positive"):
        stats[k + "_first3_pct"] = 100 * statistics.mean(r[k] for r in p[:3])
        stats[k + "_last3_pct"] = 100 * statistics.mean(r[k] for r in p[-3:])
    return stats


def compute(name, sample):
    s, dist = summarize(name, sample, patterns, 10)
    r, p = summarize_ratings(name, [ratings[x["session_id"]] for x in sample], 10)
    return extend(s | r, p), dist, p


def match(row):
    return row["target"], row["level"], row["replication"]


def group(row):
    return row["pair"]


common = set.intersection(
    *[{match(row) for row in rows if group(row) == g} for g in groups]
)
tables = {}
distributions = {}
progression = {}


def make(name, subset):
    s, d, p = compute(name, subset)
    tables[name] = s
    distributions[name] = d
    progression[name] = p


for g in ["v6", *groups]:
    sample = [row for row in rows if g == "v6" or g == group(row)]
    make(g, sample)
    make(g + "_matched", [r for r in sample if match(r) in common])
    for level in ("0", "3"):
        make(g + "_level" + level, [r for r in sample if r["level"] == level])
external = readcsv(base / "sessions.csv")
extratings = readratings(base / "ratings.jsonl")
external_keys = {}
for name in DATASETS:
    src = Path(ref["external_dir"]) / name
    assert ref["imports"][name] == json.loads((src / "import_summary.json").read_text())
    reference = [numeric(r) for r in external if r["dataset"] == name]
    golden = ref["summary"][name]
    selected = [r for r in extratings.values() if r["dataset"] == name]
    external_keys[name] = [r["session_id"] for r in selected]
    assert len(selected) == 20 and external_keys[name] == [
        r["session_id"] for r in reference[:20]
    ]
    s, d = summarize(name, reference, patterns, 10)
    js, p = summarize_ratings(name, selected, 10)
    assert p == ref["progression"][name]
    for key, v in (s | js).items():
        if isinstance(v, str):
            assert golden[key] == v
        else:
            assert abs(v - golden[key]) < 1e-8
    tables[name] = extend(s | js, p)
    distributions[name] = d
    progression[name] = p


def comparison(name, other):
    return compare(
        tables[name], tables[other], distributions[name], distributions[other]
    ) | progression_distance(progression[name], progression[other])


comps = [
    comparison(name, other)
    for name in tables
    if name not in DATASETS
    for other in DATASETS
]
main = ["v6", *groups, *DATASETS]
write_csv(out / "summary.csv", [tables[g] for g in main])
write_csv(out / "matched.csv", [tables[g + "_matched"] for g in main[:4]])
write_csv(
    out / "levels.csv", [tables[g + "_level" + l] for g in main[:4] for l in ["0", "3"]]
)
write_csv(out / "comparisons.csv", comps)
write_csv(out / "progression.csv", [r for rows_ in progression.values() for r in rows_])
cells = []
for pair, target, level in sorted({(r["pair"], r["target"], r["level"]) for r in rows}):
    subset = [
        r for r in rows if (r["pair"], r["target"], r["level"]) == (pair, target, level)
    ]
    s, _, _ = compute(pair, subset)
    cells.append(dict(pair=pair, target=target, level=level, **s))
write_csv(out / "cells.csv", cells)
full = []
for r in rows:
    a = ratings[r["session_id"]]
    full.append(
        r
        | {
            "fully_matched": match(r) in common,
            "flow": a["flow"],
            "authenticity": a["authenticity"],
            "change_pct": a["ptc"].count("C") * 10,
            "positive_pct": a["valence"].count("positive") * 10,
        }
    )
write_csv(out / "scored_sessions.csv", full)
result = {
    "cutoff": datetime.fromtimestamp((out / "index.csv").stat().st_mtime)
    .astimezone()
    .isoformat(timespec="seconds"),
    "eligible": len(rows),
    "index_counts": dict(Counter(r["status"] for r in records)),
    "common_conditions": len(common),
    "cohort": "Primary v6 replication study only, all verified sessions at snapshot time",
    "judge": ref["judge"],
    "reference_seed": ref["sampling_seed"],
    "external_rating_ids": external_keys,
    "reference_hashes": {
        name: hashlib.sha256((base / name).read_bytes()).hexdigest()
        for name in ["report.json", "sessions.csv", "ratings.jsonl"]
    },
    "imports": ref["imports"],
    "psi_bench_revision": ref["psi_bench_revision"],
    "summary": tables,
    "comparison": comps,
    "progression": progression,
}
(out / "report.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
for name, s in tables.items():
    print(
        name,
        *(
            round(s[k], 2)
            for k in (
                "eligible",
                "words_per_message",
                "median_mtld",
                "authenticity",
                "flow",
                "C_pct",
                "C_first3_pct",
                "C_last3_pct",
                "positive_pct",
            )
        ),
    )
