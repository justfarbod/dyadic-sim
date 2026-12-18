"""Write a live index and audit all 540 outputs without including dialogue text."""

import csv
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import batch

expected = list(batch.design())
with Path("design.csv").open() as f:
    assert list(csv.DictReader(f)) == [
        {k: str(v) for k, v in c.items()} for c in expected
    ]
cells = Counter((c["pair"], c["target"], c["level"]) for c in expected)
assert len(cells) == 54 and set(cells.values()) == {10}
for cell in expected:
    assert batch.build_patient_prior(cell["case_name"]).symptom_levels == batch.levels(
        cell
    )
cache = {}


def update():
    found = batch.existing()
    assert set(found) <= {c["case_name"] for c in expected}
    index = []
    tally = Counter()
    for c in expected:
        name = c["case_name"]
        m = found.get(name)
        state = "pending"
        sid = ""
        digest = ""
        turns = 0
        if m:
            sid = m["session_id"]
            folder = batch.sessions / sid
            transcript = folder / "transcript.jsonl"
            stamp = (
                (folder / "metadata.json").stat().st_mtime_ns,
                transcript.stat().st_mtime_ns if transcript.exists() else None,
            )
            if name in cache and cache[name][0] == stamp:
                turns = 10
                digest = cache[name][1]
            else:
                turns = batch.validate(c, m)
                if turns == m["turn_count"] == 10:
                    assert m["replication_design"] == c
                    assert m["patient_provider"] == (
                        "saia" if c["pair"] == "qwen" else "ollama"
                    )
                    assert m["therapist_provider"] == "ollama"
                    assert (
                        Path(m["pdf_transcript_path"]).read_bytes().startswith(b"%PDF")
                    )
                    digest = hashlib.sha256(transcript.read_bytes()).hexdigest()
                    cache[name] = (stamp, digest)
            state = "verified" if digest else "in progress"
        tally[c["pair"], state] += 1
        index.append(
            {
                **c,
                "session_id": sid,
                "turns": turns,
                "status": state,
                "transcript_sha256": digest,
            }
        )
    total = sum(1 for r in index if r["status"] == "verified")
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    lines = [
        "# Generation v6 · replication progress",
        "",
        f"**{total} of 540 sessions verified** · {sum(r['turns'] for r in index):,} of 5,400 turns saved",
        "",
        f"Updated {now}",
        "",
        "| Patient | Therapist | Level 0 | Level 3 | Active |",
        "|---|---|---:|---:|---:|",
    ]
    for pair, (patient, therapist) in batch.pairs.items():
        counts = [
            sum(
                1
                for r in index
                if r["pair"] == pair
                and r["level"] == level
                and r["status"] == "verified"
            )
            for level in [0, 3]
        ]
        lines.append(
            f"| {patient} | {therapist} | {counts[0]} / 90 | {counts[1]} / 90 | {tally[pair, 'in progress']} |"
        )
    lines += [
        "",
        "Each completed session contains ten patient and therapist exchanges. The target, level and replication are recorded in [the session index](index.csv). All nine symptoms are explicitly absent at level 0. Only the target is present nearly every day at level 3.",
        "",
    ]
    if Path("quota.json").exists():
        q = json.loads(Path("quota.json").read_text())
        lines += [
            f"SAIA last reported at {q['checked']} with demand {q['demand']} ({q['reason']}).",
            "",
        ]
        for k in ("hour", "day"):
            v = q["limits"][k]
            if "remaining" in v:
                lines.append(
                    f"- {v['remaining']} of {v.get('limit', '?')} requests left for the {k}"
                )
        lines += [
            "",
            f"Next SAIA request allowed by the local limiter at {q['resume_local']}.",
        ]
    with open("index.tmp", "w") as f:
        writer = csv.DictWriter(f, fieldnames=index[0])
        writer.writeheader()
        writer.writerows(index)
    Path("index.tmp").replace("index.csv")
    Path("progress.tmp").write_text("\n".join(lines) + "\n")
    Path("progress.tmp").replace("progress.md")
    if total == 540:
        assert len(found) == 540
        batch.write(
            Path("verified.json"),
            {
                "completed": now,
                "sessions": total,
                "turns": 5400,
                "combinations": 54,
                "repetitions": 10,
                "index_sha256": hashlib.sha256(
                    Path("index.csv").read_bytes()
                ).hexdigest(),
            },
        )
        return True
    return False


while True:
    try:
        if update() or "--once" in sys.argv:
            break
    except (json.JSONDecodeError, FileNotFoundError):
        time.sleep(2)
        continue
    time.sleep(30)
