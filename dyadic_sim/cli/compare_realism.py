"""Compare dyadic-sim sessions to imported corpora using automatic realism measures."""

import argparse
import csv
import json
from pathlib import Path

from dyadic_sim.analysis.realism import (
    DATASETS,
    LOCAL,
    compare,
    corpus,
    measure,
    summarize,
)
from dyadic_sim.analysis.realism_judge import (
    OPTIONS,
    progression_distance,
    rate,
    resolve,
    summarize_ratings,
)
from dyadic_sim.analysis.realism_sources import G2C, PSI, markers, prompts


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    patterns = markers(args.cache)
    templates = prompts(args.cache) if args.judge_sample else None
    digest = resolve(args.model) if templates else None
    summary, distributions, progress = {}, {}, {}
    details, judged, excluded, imports, samples = [], [], [], {}, {}
    for name in (LOCAL, *DATASETS):
        base = args.sessions_dir if name == LOCAL else args.external_dir / name
        if name != LOCAL:
            imports[name] = json.loads((base / "import_summary.json").read_bytes())
        print(f"Reading {name}", flush=True)
        rows, sample = [], []
        for sid, messages in corpus(base, name, args.turns, args.seed):
            if not messages:
                excluded.append(
                    {
                        "dataset": name,
                        "session_id": sid,
                        "reason": "insufficient_patient_turns",
                    }
                )
                continue
            row = {"dataset": name, "session_id": sid, **measure(messages, patterns)}
            rows.append(row)
            if templates and (
                args.judge_sample == -1 or len(sample) < args.judge_sample
            ):
                sample.append((sid, messages))
        if not rows:
            raise ValueError(f"No eligible sessions in {base}")
        details.extend(rows)
        stats, distributions[name] = summarize(name, rows, patterns, args.turns)
        stats["excluded"] = sum(x["dataset"] == name for x in excluded)
        summary[name] = stats
        samples[name] = sample
        print(f"{len(rows)} eligible, {len(sample)} selected for rating", flush=True)

    for name, sample in samples.items():
        ratings = []
        for sid, messages in sample:
            r = rate(messages, templates, args.model, digest, args.cache / "predictions")
            ratings.append(r)
            judged.append({"dataset": name, "session_id": sid, **r})
        judge_stats, progress[name] = summarize_ratings(name, ratings, args.turns)
        summary[name].update(judge_stats)
        if ratings:
            print(f"{name}: {len(ratings)} judged", flush=True)

    comparisons = []
    for name in DATASETS:
        row = compare(
            summary[LOCAL], summary[name], distributions[LOCAL], distributions[name]
        )
        if templates:
            row.update(progression_distance(progress[LOCAL], progress[name]))
        comparisons.append(row)

    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "sessions.csv", details)
    write_csv(out / "summary.csv", list(summary.values()))
    write_csv(out / "comparison.csv", comparisons)
    report = {
        "patient_turns": args.turns,
        "sampling_seed": args.seed,
        "judge_sample": args.judge_sample,
        "sessions_dir": str(args.sessions_dir),
        "external_dir": str(args.external_dir),
        "psi_bench_revision": PSI,
        "imports": imports,
        "exclusions": excluded,
        "summary": summary,
        "comparison": comparisons,
    }
    if templates:
        report["judge"] = {
            "model": args.model,
            "digest": digest,
            "options": OPTIONS,
            "therapy_eval_revision": G2C,
        }
        report["progression"] = progress
        write_csv(
            out / "progression.csv",
            [row for group in progress.values() for row in group],
        )
        with (out / "ratings.jsonl").open("w", encoding="utf-8") as handle:
            for rating in judged:
                print(json.dumps(rating), file=handle)
    (out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions-dir", type=Path, default=Path("data/sessions"))
    parser.add_argument(
        "--external-dir", type=Path, default=Path("data/external/converted")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/results/realism"))
    parser.add_argument("--cache", type=Path, default=Path("data/realism_cache"))
    parser.add_argument(
        "--turns", type=int, default=10, help="Common number of patient turns"
    )
    parser.add_argument(
        "--judge-sample",
        type=int,
        default=0,
        help="Rate up to N eligible sessions per corpus with Ollama (0 disables, -1 rates all)",
    )
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed")
    args = parser.parse_args(argv)
    if args.turns < 1 or args.judge_sample < -1:
        parser.error("Use positive --turns and --judge-sample >= -1")
    if not args.judge_sample and any(
        (args.output_dir / file).exists()
        for file in ("ratings.jsonl", "progression.csv")
    ):
        parser.error(
            "Choose another output directory to avoid mixing old ratings with text-only results"
        )
    run(args)


if __name__ == "__main__":
    main()
