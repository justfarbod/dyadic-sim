"""Comparable windows of native and external sessions, with no text in reports."""

import hashlib
import json
from pathlib import Path
from statistics import mean, median

from dyadic_sim.scoring.transcript_parser import read_jsonl

DATASETS = ("annomi", "cactus", "graph2counsel", "magnet")
LOCAL = "dyadic-sim"


def window(path: Path, dataset: str, turns: int) -> list[tuple[str, str]]:
    """Combine uninterrupted speech. Stop before patient turn N+1, keeping the reply."""
    meta = json.loads((path / "metadata.json").read_bytes())
    external = meta.get("source_kind") == "external"
    if external != (dataset in DATASETS) or (
        external and meta.get("source_dataset") != dataset
    ):
        raise ValueError(f"Wrong source in {path}")
    if meta.get("session_id") != path.name:
        raise ValueError(f"Session ID mismatch in {path}")
    if (
        not external
        and meta.get("turn_count") == 0
        and not (path / "transcript.jsonl").exists()
    ):
        return []
    rows = read_jsonl(path / "transcript.jsonl")
    if len(rows) != meta["turn_count"]:
        raise ValueError(f"Turn count mismatch in {path}")
    messages = []
    if not external and meta.get("initial_patient_prompt"):
        messages.append(("therapist", meta["initial_patient_prompt"].strip()))
    n = 0
    for row in rows:
        for role in [row["speaker"]] if external else ["patient", "therapist"]:
            if role not in ("patient", "therapist"):
                raise ValueError(f"Unknown speaker in {path}")
            text = row[role + "_text"].strip()
            if not text:
                raise ValueError(f"Empty utterance in {path}")
            if messages and messages[-1][0] == role:
                messages[-1] = role, messages[-1][1] + " " + text
                continue
            if role == "patient":
                if n == turns:
                    return messages
                n += 1
            messages.append((role, text))
    return messages if n == turns else []


def corpus(path: Path, dataset: str, turns: int, seed: int):
    paths = [
        p
        for p in path.iterdir()
        if p.is_dir()
        and ((p / "metadata.json").exists() or (p / "transcript.jsonl").exists())
    ]
    if not paths:
        raise ValueError(f"No sessions in {path}")
    if dataset in DATASETS:
        summary = json.loads((path / "import_summary.json").read_bytes())
        if summary["source_dataset"] != dataset or summary["sessions_imported"] != len(
            paths
        ):
            raise ValueError(f"Incomplete or mismatched import in {path}")
    # Stable random order independent of the filesystem and Python version.
    for p in sorted(
        paths, key=lambda p: hashlib.sha256(f"{seed}/{p.name}".encode()).digest()
    ):
        yield p.name, window(p, dataset, turns)


def mtld(text):
    """Match PSI-Bench's raw bidirectional estimator and 100-word eligibility rule."""
    from lexicalrichness import LexicalRichness

    words = text.split()
    if len(words) < 100:
        return None
    samples = (LexicalRichness(text), LexicalRichness(" ".join(reversed(words))))
    if any(not sample.words for sample in samples):
        return None
    return sum(sample.mtld(threshold=0.72) for sample in samples) / 2


def measure(messages, patterns):
    from nltk import sent_tokenize

    patient = [line for role, line in messages if role == "patient"]
    therapist = [line for role, line in messages if role == "therapist"]
    text = " ".join(patient)
    lengths = [len(line.split()) for line in patient]
    therapist_words = sum(len(line.split()) for line in therapist)
    row = {
        "therapist_words_per_message": therapist_words / len(therapist)
        if therapist
        else None,
        "patient_word_share_pct": 100 * sum(lengths) / (sum(lengths) + therapist_words),
        "patient_repeat_pct": 100 * (1 - len(set(patient)) / len(patient)),
        "therapist_repeat_pct": 100 * (1 - len(set(therapist)) / len(therapist))
        if therapist
        else None,
        "words_per_message": sum(lengths) / len(patient),
        "words_per_sentence": sum(
            n / max(1, len(sent_tokenize(line)))
            for n, line in zip(lengths, patient, strict=True)
        )
        / len(patient),
        "mtld": mtld(text),
        "approx_tokens": len(text) // 4,
    }
    for name, regexes in patterns.items():
        row[name + "_count"] = sum(len(p.findall(text)) for p in regexes)
        row[name + "_messages"] = sum(
            any(p.search(line) for p in regexes) for line in patient
        )
    return row


def summarize(dataset, rows, patterns, turns):
    scores = [r["mtld"] for r in rows if r["mtld"] is not None]
    tokens = sum(r["approx_tokens"] for r in rows)
    stats = {
        "dataset": dataset,
        "eligible": len(rows),
        "words_per_message": mean(r["words_per_message"] for r in rows),
        "words_per_sentence": mean(r["words_per_sentence"] for r in rows),
        "mtld_n": len(scores),
        "median_mtld": median(scores) if scores else None,
    }
    for key in (
        "therapist_words_per_message",
        "patient_word_share_pct",
        "patient_repeat_pct",
        "therapist_repeat_pct",
    ):
        values = [r[key] for r in rows if r[key] is not None]
        stats[key] = mean(values) if values else None
    for name in patterns:
        stats[name + "_per_1k_tokens"] = (
            1000 * sum(r[name + "_count"] for r in rows) / tokens if tokens else None
        )
        stats[name + "_pct_messages"] = (
            100 * sum(r[name + "_messages"] for r in rows) / (turns * len(rows))
        )
    return stats, scores


def length_similarity(left, right):
    """100 exp(-abs(log(x/y))) for each length, averaged (PSI-Bench eq. 2)."""
    return 50 * sum(
        min(left[k], right[k]) / max(left[k], right[k])
        for k in ("words_per_message", "words_per_sentence")
    )


def compare(left, right, scores_left, scores_right):
    from scipy.stats import wasserstein_distance

    return {
        "simulation": left["dataset"],
        "reference": right["dataset"],
        "length_similarity": length_similarity(left, right),
        "mtld_wasserstein": float(wasserstein_distance(scores_left, scores_right))
        if scores_left and scores_right
        else None,
    }
