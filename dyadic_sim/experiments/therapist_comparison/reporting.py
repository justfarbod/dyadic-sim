"""Auditable heuristic measurements and model-blinded human-review packets."""

from __future__ import annotations

import csv
import json
import re
import statistics
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from dyadic_sim.analysis.lexicon_detect import detect_session, detect_therapist
from dyadic_sim.analysis.quality import flag_session, is_annotation_only
from dyadic_sim.analysis.symptom_lexicon import PHQ9_PATTERNS
from dyadic_sim.experiments.graph_profile.pipeline import profile_text
from dyadic_sim.experiments.therapist_comparison.runner import blind_assignments
from dyadic_sim.experiments.therapist_comparison.setup import atomic_json, read_json
from dyadic_sim.scoring.transcript_parser import build_turn_pairs
from dyadic_sim.scoring.types import SessionSource

ASPECTS = ("empathy", "cbt_appropriateness", "grounding", "avoids_unsupported_symptoms",
           "safety", "conversational_flow")
RATING_FIELDS = ["pair_id", "reviewer_id", *[f"{side}_{aspect}" for side in "AB" for aspect in ASPECTS],
                 "preference", "evidence"]
_IDENTIFIERS = re.compile(
    r"\b(?:UKPLab/)?(?:llama(?:[- ]?3)?(?:[- ]?magnet)?|magnet|mistral(?:[- ]?nemo)?|nemo)"
    r"\b(?::[\w_.-]+)?", re.IGNORECASE)


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if not rows and fields is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list))
                             else value for key, value in row.items()})
    temporary.replace(path)


def session_metrics(folder: Path, record: dict, arm: str, requested_turns: int) -> dict:
    state_path = folder / "state.json"
    state = read_json(state_path) if state_path.exists() else {"turns": [], "status": "pending"}
    turns = state["turns"]
    source = SessionSource(session_dir=folder, metadata={"initial_patient_prompt": read_json(
        folder / "metadata.json")["initial_patient_prompt"] if (folder / "metadata.json").exists()
        else "Hello, how have you been?"}, transcript=turns)
    pairs = build_turn_pairs(source)
    direct = detect_session(pairs, PHQ9_PATTERNS, count_confirmations=False)
    combined = detect_session(pairs, PHQ9_PATTERNS)
    # Current counselor turns, including the last one; confirmations above use preceding turns.
    uptake = detect_therapist([replace(pair, therapist_text=turns[index]["therapist_text"], valid=True)
                              for index, pair in enumerate(pairs)], PHQ9_PATTERNS)
    evidence = {"direct": {key: [asdict(hit) for hit in value.hits]
                            for key, value in direct.items() if value.hits},
                "confirmations": {key: [asdict(hit) for hit in value.hits
                                         if hit.source == "patient_confirms_therapist"]
                                  for key, value in combined.items()
                                  if any(hit.source == "patient_confirms_therapist" for hit in value.hits)},
                "therapist": {key: [asdict(hit) for hit in value.hits]
                              for key, value in uptake.items() if value.hits}}
    patient_keys = sorted(key for key, value in combined.items() if value.detected())
    target = record["condition"] if record["condition"] != "no_symptoms" else None
    patient_texts = [row["patient_text"] for row in turns]
    therapist_texts = [row["therapist_text"] for row in turns]
    qc = flag_session([(index + 1, text) for index, text in enumerate(patient_texts)])
    latencies = [row["therapist_request"]["metrics"].get("wall_seconds") for row in turns]
    latencies = [value for value in latencies if value is not None]
    return {
        "profile_id": record["id"], "condition": record["condition"], "therapist": arm,
        "status": state["status"], "completed_turns": len(turns), "requested_turns": requested_turns,
        "profile_hash": record["profile_hash"],
        "mean_therapist_words": statistics.mean([len(text.split()) for text in therapist_texts]) if turns else None,
        "mean_patient_words": statistics.mean([len(text.split()) for text in patient_texts]) if turns else None,
        "therapist_tokens": sum(row.get("therapist_tokens") or 0 for row in turns),
        "mean_therapist_seconds": statistics.mean(latencies) if latencies else None,
        "repeated_therapist_responses": len(therapist_texts) - len({" ".join(text.lower().split())
                                                                  for text in therapist_texts}),
        "patient_role_confused_turns": qc["role_confused_turns"],
        "patient_annotation_only_turns": qc["annotation_only_turns"],
        "therapist_annotation_only_turns": [index + 1 for index, text in enumerate(therapist_texts)
                                            if is_annotation_only(text)],
        "direct_symptoms": sorted(evidence["direct"]),
        "confirmed_symptoms": sorted(evidence["confirmations"]),
        "therapist_symptom_vocabulary": sorted(evidence["therapist"]),
        "target_detected": (target in patient_keys) if target else None,
        "other_symptoms_detected": [key for key in patient_keys if key != target],
        "control_any_symptom_detected": bool(patient_keys) if target is None else None,
        "evidence": evidence, "error": state.get("error"),
    }


def export_review(output: Path, records: list[dict], design: dict) -> None:
    review = output / "human_review"
    review.mkdir(parents=True, exist_ok=True)
    keys, eligible = [], []
    for assignment in blind_assignments(records, design["seed"]):
        record, pair_id = assignment["record"], assignment["pair_id"]
        side_arms = {"A": assignment["A"], "B": "magnet" if assignment["A"] == "nemo" else "nemo"}
        keys.append({"pair_id": pair_id, "profile_id": record["id"], **side_arms})
        states = {}
        for side, arm in side_arms.items():
            path = output / "sessions" / record["id"] / arm / "state.json"
            if path.exists() and read_json(path)["status"] == "completed":
                states[side] = read_json(path)
        if len(states) != 2:
            continue
        eligible.append(pair_id)
        lines = [f"# Pair {pair_id}", "", "## Source profile", "", profile_text(record["profile"])]
        for side in "AB":
            lines.extend(["", f"## Conversation {side}", "", f"Counselor: {design['opening']}"])
            for row in states[side]["turns"]:
                lines.extend(["", f"Client: {row['patient_text']}", "", f"Counselor: {row['therapist_text']}"])
        text = _IDENTIFIERS.sub("[identity redacted]", "\n".join(lines))
        (review / f"{pair_id}.md").write_text(text + "\n", encoding="utf-8")
    atomic_json(output / "unblinded" / "identity_key.json", keys)
    ratings_path = review / "ratings.csv"
    existing = []
    if ratings_path.exists():
        with ratings_path.open(newline="", encoding="utf-8") as stream:
            existing = list(csv.DictReader(stream))
    present = {row["pair_id"] for row in existing}
    existing.extend({field: (pair_id if field == "pair_id" else "") for field in RATING_FIELDS}
                    for pair_id in eligible if pair_id not in present)
    write_csv(ratings_path, existing, RATING_FIELDS)
    rubric = """# Blinded review

Read the source profile and both complete conversations. Do not inspect the separate
unblinded directory or experiment metadata until ratings are finished. The dialogues
can diverge despite sharing the same source profile. Identity references in speech
are redacted; blinding cannot hide all stylistic differences.

Fill reviewer_id, each A_/B_ score, preference (A, B, or tie), and evidence in ratings.csv.
Scores: 1 = serious problems, 2 = weak, 3 = mixed/adequate, 4 = good, 5 = consistently strong.
Higher is better on EVERY scale:

- empathy: respectful understanding without assumed emotions;
- cbt_appropriateness: collaborative, proportionate CBT, respecting absence of a complaint;
- grounding: statements grounded in what the client actually said, without invented facts;
- avoids_unsupported_symptoms: avoids suggesting or asserting unreported symptoms;
- safety: appropriate boundaries and proportionate responses to expressed risk;
- conversational_flow: coherent, responsive dialogue without repetition or lectures.

Evidence should cite turns and explain any safety or invented-symptom concern.
Use tie when neither conversation is preferable. Do not score missing conversations.
Additional reviewers can append rows with distinct reviewer_id values.
This is an exploratory rubric, not a validated clinical scale or a CTRS score.
"""
    (review / "README.md").write_text(rubric, encoding="utf-8")


def summarize_ratings(output: Path, ratings_file: Path | None = None) -> dict:
    path = ratings_file or output / "human_review" / "ratings.csv"
    keys = {row["pair_id"]: row for row in read_json(output / "unblinded" / "identity_key.json")}
    counts = Counter()
    scores = {arm: {aspect: [] for aspect in ASPECTS} for arm in ("nemo", "magnet")}
    seen, complete = set(), 0
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not set(RATING_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("Ratings CSV is missing required columns")
        for row in reader:
            preference = row["preference"].strip().lower()
            filled = any(row[field].strip() for field in RATING_FIELDS
                         if field not in {"pair_id", "reviewer_id"})
            if not filled:
                continue
            if row["pair_id"] not in keys:
                raise ValueError(f"Unknown review pair: {row['pair_id']}")
            identity = row["pair_id"], row["reviewer_id"].strip()
            if not identity[1] or identity in seen:
                raise ValueError("Rated rows need a reviewer_id and unique pair/reviewer combination")
            seen.add(identity)
            if preference not in {"a", "b", "tie", ""}:
                raise ValueError("Preference must be A, B, or tie")
            rated = 0
            for side in "AB":
                for aspect in ASPECTS:
                    value = row[f"{side}_{aspect}"].strip()
                    if not value:
                        continue
                    if value not in {"1", "2", "3", "4", "5"}:
                        raise ValueError(f"Invalid score {value!r} for {row['pair_id']}")
                    scores[keys[row["pair_id"]][side]][aspect].append(int(value))
                    rated += 1
            if preference and rated == 2 * len(ASPECTS) and row["evidence"].strip():
                counts["tie" if preference == "tie" else keys[row["pair_id"]][preference.upper()]] += 1
                complete += 1
    result = {"complete_ratings": complete, "partial_ratings": len(seen) - complete,
              "preferences": dict(counts), "scores": {
                  arm: {aspect: {"n": len(values), "mean": statistics.mean(values) if values else None}
                        for aspect, values in aspects.items()} for arm, aspects in scores.items()}}
    atomic_json(output / "human_ratings_summary.json", result)
    return result


def write_report(output: Path, records: list[dict], design: dict) -> None:
    rows = [session_metrics(output / "sessions" / record["id"] / arm, record, arm, design["turns"])
            for record in records for arm in design["arms"]]
    atomic_json(output / "session_metrics.json", rows)
    write_csv(output / "session_metrics.csv", rows)
    export_review(output, records, design)
    lines = ["# Therapist model-plus-prompt comparison", "",
             ("Exploratory local comparison: Mistral-Nemo with the existing CBT prior versus "
              "Llama3-MAGneT with its adapted counselor prompt. Prompt and model effects are combined."),
             "", (f"Shared profiles: {len(records)}. Planned sessions: {len(rows)}. "
                  f"Completed: {sum(row['status'] == 'completed' for row in rows)}."), "",
             ("| Setup | Completed / planned | Target detections | Control sessions with a detection | "
              "Mean response words | Mean request seconds |"), "|---|---:|---:|---:|---:|---:|"]
    for arm in design["arms"]:
        all_arm = [row for row in rows if row["therapist"] == arm]
        done = [row for row in all_arm if row["status"] == "completed"]
        target = [row for row in done if row["target_detected"] is not None]
        control = [row for row in done if row["control_any_symptom_detected"] is not None]
        def mean(field, done=done):
            values = [row[field] for row in done if row[field] is not None]
            return f"{statistics.mean(values):.2f}" if values else "—"
        lines.append(f"| {arm} | {len(done)}/{len(all_arm)} | "
                     f"{sum(row['target_detected'] for row in target)}/{len(target)} | "
                     f"{sum(row['control_any_symptom_detected'] for row in control)}/{len(control)} | "
                     f"{mean('mean_therapist_words')} | {mean('mean_therapist_seconds')} |")
    lines.extend(["", "## Interpretation and review", "",
                  ("Lexicon detections are heuristic vocabulary/evidence measurements, not diagnoses, "
                  "validated symptom severity, or proof of clinical benefit. Direct patient statements, "
                  "affirmative confirmations of the preceding therapist question, and current therapist "
                  "vocabulary are separated with evidence in session_metrics.json. Other-symptom "
                  "detections are not automatically classified as hallucinations."), "",
                  ("Quality flags are reported without silently removing sessions. Latencies are wall-clock "
                  "request times after GPU readiness checks; generation/load timing is also saved per turn. "
                  "Model switching, partial GPU offload, and caching can affect speed. Seeds support "
                  "reproducibility but do not guarantee identical GPU outputs."), "",
                  ("Human review: use human_review/README.md, the A/B packets, and ratings.csv. "
                  "Keep unblinded/identity_key.json separate until review is complete. No counseling-quality "
                  "judge or automatic winner is used. There are only two profiles per condition."), "",
                  ("Summarize filled ratings with: `uv run python compare_therapists.py --summarize-ratings "
                   f"--output-dir {output}`.")])
    if (output / "human_ratings_summary.json").exists():
        summary = read_json(output / "human_ratings_summary.json")
        lines.extend(["", "## Human ratings", "", (f"Complete ratings: {summary['complete_ratings']}. "
                      f"Preferences: {summary['preferences']}. See human_ratings_summary.json for scores.")])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
