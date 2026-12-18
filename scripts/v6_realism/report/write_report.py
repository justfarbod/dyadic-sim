"""Write the short, human-readable summary for the December v6 replication study."""

import csv
import json
from datetime import datetime
from pathlib import Path

out = Path(__file__).parent
report = json.loads((out / "report.json").read_text())
s = report["summary"]
n = report["eligible"]
cutoff = datetime.fromisoformat(report["cutoff"]).strftime("%d %B %Y at %H:%M:%S CET")


def read(p):
    with (out / p).open() as f:
        return list(csv.DictReader(f))


rows = read("scored_sessions.csv")
with (out / "qwen_sessions.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(x for x in rows if x["pair"] == "qwen")
reps = {r["dataset"]: r for r in read("repeats.csv")}
groups = {
    "llama": "Llama / Llama",
    "mistral": "Mistral / Mistral",
    "qwen": "Qwen / Mistral",
}
refs = {
    "annomi": "AnnoMI",
    "cactus": "CACTUS",
    "graph2counsel": "Graph2Counsel",
    "magnet": "MAGneT",
}


def table(header, records):
    return "\n".join(
        ["| " + " | ".join(header) + " |", "|" + "---|" + "---:|" * (len(header) - 1)]
        + ["| " + " | ".join(str(v) for v in row) + " |" for row in records]
    )


def profiles():
    for key, name in ({"v6": "All v6"} | groups | refs).items():
        r = s[key]
        yield (
            name,
            f"{r['eligible']:,}",
            r["rated"],
            f"{r['words_per_message']:.1f}",
            f"{r['words_per_sentence']:.1f}",
            f"{r['median_mtld']:.1f}",
            f"{r['C_pct']:.1f}%",
            f"{r['authenticity']:.2f}",
            f"{r['flow']:.2f}",
        )


def distances(simulation="v6"):
    for row in report["comparison"]:
        if row["simulation"] != simulation:
            continue
        yield (
            refs[row["reference"]],
            f"{row['length_similarity']:.1f}",
            f"{row['mtld_wasserstein']:.1f}",
            f"{row['ptc_mean_js_distance']:.3f}",
            f"{row['valence_mean_js_distance']:.3f}",
        )


def context(groups):
    for key, name in groups.items():
        r = s[key]
        yield (
            name,
            r["eligible"],
            f"{r['words_per_message']:.1f}",
            f"{r['C_first3_pct']:.1f}%",
            f"{r['C_last3_pct']:.1f}%",
            f"{r['negative_pct']:.1f}%",
            f"{r['positive_pct']:.1f}%",
            f"{r['authenticity']:.2f}",
        )


def repeats():
    for key, name in (groups | refs).items():
        r = reps[key]
        yield (
            name,
            f"{r['sessions_with_repeat']} / {int(r['eligible']):,}",
            r["duplicate_turns"],
            r["immediate"],
            r["median_words"] or "—",
        )


matched = {g + "_matched": label for g, label in groups.items()}
levels = {
    g + "_level" + l: label + " · " + l
    for g, label in groups.items()
    for l in ["0", "3"]
}
context_header = [
    "Pair",
    "N",
    "Words/turn",
    "Change 1–3",
    "Change 8–10",
    "Negative",
    "Positive",
    "Authenticity",
]
v = s["v6"]
a = s["annomi"]
m = reps["mistral"]
dup = [r for r in rows if float(r["patient_repeat_pct"]) > 0]
mm = report["common_conditions"]
text = f"""# Realism of the completed v6 sessions

**{n} of 540 replications verified on {cutoff}.** The analysis covers {10 * n:,} patient turns. It excludes the pilot, earlier versions, partial sessions and pending runs. Each included transcript passed the ten-turn, model, symptom assignment and SHA-256 checks.

[Interactive figures](figures/viewer.html) · [Download all charts](figures/v6-figures.zip)

## Qwen patients with Mistral Nemo therapists

The complete set includes 180 sessions and 1,800 patient turns. Qwen averaged {s["qwen"]["words_per_message"]:.1f} words per turn, {s["qwen"]["words_per_message"] / s["annomi"]["words_per_message"]:.1f} times the AnnoMI average. The judge labeled {s["qwen_level0"]["C_pct"]:.1f}% of level 0 turns and {s["qwen_level3"]["C_pct"]:.1f}% of level 3 turns as change. It labeled {s["qwen_level0"]["negative_pct"]:.1f}% and {s["qwen_level3"]["negative_pct"]:.1f}% as negative, respectively.

![Qwen speech at both symptom levels](figures/speech_qwen.png)

{table(["Reference", "Length similarity ↑", "MTLD distance ↓", "Progression distance ↓", "Valence distance ↓"], distances("qwen"))}

The distance definitions are below. [Qwen session results](qwen_sessions.csv) include both levels and all nine targets.

![Qwen by target symptom](figures/symptoms_qwen.png)

## Main findings across all three pairings

- **Patient turns are long.** V6 averaged {v["words_per_message"]:.1f} words per patient turn, {v["words_per_message"] / a["words_per_message"]:.1f} times AnnoMI's {a["words_per_message"]:.1f}. The large differences between pairings persist when the comparison uses the same symptom, level and replication numbers.
- **The judge marks change more often in v6 than in AnnoMI.** It labeled {v["C_pct"]:.1f}% of v6 patient turns and {a["C_pct"]:.1f}% of sampled AnnoMI turns as change. MAGneT reached {s["magnet"]["C_pct"]:.1f}%. A change label can mean insight, planning or acceptance. It does not establish clinical improvement.
- **Full replies recur in Mistral sessions.** The Mistral patient repeated a previous reply in {m["sessions_with_repeat"]} of {m["eligible"]} sessions. Its median duplicated turn was {m["median_words"]} words long. The AnnoMI median was one word. Check these repeated exchanges before relying on flow ratings.
- **Flow has little resolving power here.** The judge gave exactly 3 out of 4 to {v["flow_3_n"]} of {n} simulations, including {sum(r["flow"] == "3" for r in dup)} of the {len(dup)} sessions with a repeated patient reply. Authenticity scores refer to the counselor. Neither score independently validates patient realism.

![Patient turn length, vocabulary diversity and change labels](comparison.png)

## All completed sessions and reference data

{table(["Source", "N", "Rated", "Words/turn", "Words/sentence", "MTLD", "Change", "Authenticity", "Flow"], profiles())}

Patient measures use the first ten patient turns. MTLD is median lexical diversity among sessions with at least 100 patient words, including 79 AnnoMI sessions and every eligible session elsewhere. Higher MTLD means more varied vocabulary. The last three columns use the rated subset. Flow and counselor authenticity range from 0 to 4.

AnnoMI contains human-performed demonstrations of motivational interviewing. The other three references are synthetic. Conversation topics, transcription conventions and therapy approaches vary. The measures describe different aspects of similarity, so no single ranking or clinical cutoff is implied.

### Comparison with each reference

{table(["Reference", "Length similarity ↑", "MTLD distance ↓", "Progression distance ↓", "Valence distance ↓"], distances())}

Length similarity averages the smaller-to-larger ratios for mean words per turn and per sentence, scaled to 100. MTLD distance is the Wasserstein distance between session distributions. Progression and valence use the mean Jensen–Shannon distance across turns. Progression covers problem, transition, change and filler labels. Only 20 sessions per external source contributed to these two distances, so small differences are uncertain.

## Matched model pairs

Every pairing covers all {mm} symptom, level and replication combinations. All sessions contribute to both the pooled and matched results. Each row lists the patient first. Llama denotes Llama 3.1, Mistral denotes Mistral Nemo and Qwen denotes Qwen 3.5 397B-A17B. Turn labels describe patient speech. Negative and positive refer to all ten turns.

{table(context_header, context(matched))}

## Symptom levels across all completed runs

At level 0 all nine symptoms are absent. At level 3 only the target symptom occurs nearly every day. Level 0 targets identify design slots with the same symptom profile. Each pairing has 90 sessions per level, with ten replications for every target.

{table(context_header, context(levels))}

## Exact repetition

A duplicate is a trimmed patient turn that exactly matches any earlier patient turn in the same conversation. Immediate means that the previous patient turn was identical, separated by the therapist's response.

{table(["Source", "Sessions affected", "Duplicate turns", "Immediate", "Median duplicate words"], repeats())}

## Methods and files

The local Qwen 2.5 7B judge ran the project's PSI-Bench and Therapy-Eval prompts with temperature 0. The comparison reuses the same four reference tables and seeded samples of 20 rated sessions each. The model digest, prompt revisions, sample IDs and aggregate values were checked against the prior benchmark. Using a different judge from the original publications limits direct comparisons with their scores. No SAIA requests were used for this evaluation.

- [Overall measures](summary.csv) and [reference distances](comparisons.csv)
- [Matched groups](matched.csv), [symptom levels](levels.csv) and [pair by target and level](cells.csv)
- [Individual sessions](scored_sessions.csv), [judge outputs](ratings.jsonl) and [turn-by-turn distributions](progression.csv)
- [Duplicate turn locations](repeat_events.csv) and [repetition summary](repeats.csv)
- [Frozen generation index](index.csv), [machine-readable results](report.json) and [methods](../../../REALISM.md)

To reproduce the snapshot from the project root, run `score.py`, `summarize.py`, `repeats.py`, `plot.py` `figures/draw.py` and `write_report.py` in this directory using the project's Python environment. Keep the frozen index and the reference results in place. The scoring script uses cached local predictions when available.
"""
(out / "README.md").write_text(text)
