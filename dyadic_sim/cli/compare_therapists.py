"""Prepare local models and run the GPU-required, 40-session therapist comparison."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from filelock import FileLock, Timeout

from dyadic_sim.experiments.therapist_comparison.reporting import (
    summarize_ratings,
    write_report,
)
from dyadic_sim.experiments.therapist_comparison.runner import (
    default_design,
    lock_manifest,
    prepare_inputs,
    run_sessions,
)
from dyadic_sim.experiments.therapist_comparison.setup import (
    atomic_json,
    prepare_models,
    read_json,
)
from dyadic_sim.generation.agents.ollama_runtime import OllamaRuntime

DEFAULT_OUTPUT = Path("data/therapist_comparisons/magnet_vs_nemo_v2")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check readiness without downloading or running sessions")
    mode.add_argument("--summarize-ratings", action="store_true", help="Summarize human ratings without inference")
    parser.add_argument("--ratings-file", type=Path, help="Optional alternative human ratings CSV")
    return parser.parse_args()


def execute(args: argparse.Namespace) -> None:
    output = args.output_dir
    if args.summarize_ratings:
        manifest = read_json(output / "manifest.json")
        records = prepare_saved_records(output, manifest["design"])
        result = summarize_ratings(output, args.ratings_file)
        write_report(output, records, manifest["design"])
        print(json.dumps(result, indent=2))
        return
    if args.ratings_file:
        raise ValueError("--ratings-file requires --summarize-ratings")
    runtime = OllamaRuntime(require_gpu=True)
    if args.check:
        prepare_models(runtime, check_only=True)
        print("All required local models and GPU inference are ready.")
        return
    design = default_design()
    # Reject changed source/prompts/settings BEFORE potentially expensive setup.
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path)["design"] != json.loads(json.dumps(design)):
        raise ValueError("Output directory belongs to a different design. Use a new --output-dir.")
    stage, records = "model setup", []
    try:
        provenance = prepare_models(runtime)
        lock_manifest(output, design, provenance)
        stage = "shared graph/profile preparation"
        records = prepare_inputs(output, design)
        stage = "paired sessions"
        try:
            run_sessions(output, records, design, runtime)
        finally:
            write_report(output, records, design)
    except Exception as exc:
        atomic_json(output / "failure.json", {"stage": stage, "type": type(exc).__name__,
                    "message": str(exc), "at": datetime.now(UTC).isoformat()})
        raise
    (output / "failure.json").unlink(missing_ok=True)
    print(f"Completed 40 sessions. Results: {(output / 'report.md').resolve()}")
    print(f"Blinded review: {(output / 'human_review').resolve()}")


def prepare_saved_records(output: Path, design: dict) -> list[dict]:
    """Read the frozen pool for reporting, without initializing any LLM client."""
    from dyadic_sim.experiments.therapist_comparison.runner import fingerprint

    index = read_json(output / "inputs" / "index.json")
    records = []
    for condition in design["conditions"]:
        profiles = read_json(output / "inputs" / condition / "profiles.json")
        if fingerprint(profiles) != index[condition]["profiles_hash"]:
            raise ValueError(f"Shared profiles changed for {condition}")
        for number, profile in enumerate(profiles, 1):
            records.append({"id": f"{condition}_{number:02d}", "condition": condition,
                            "number": number, "profile": profile,
                            "profile_hash": fingerprint(profile),
                            "graph_hash": index[condition]["graph_hash"]})
    return records


def main() -> int:
    args = arguments()
    try:
        if args.check:
            execute(args)
        else:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            with FileLock(str(args.output_dir / ".comparison.lock"), timeout=0):
                execute(args)
    except Timeout:
        print("Another comparison/review writer is using this output directory.", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary: errors are recorded; never continue a failed study
        print(f"Comparison stopped: {exc}\nFix the issue and rerun the same command to resume.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
