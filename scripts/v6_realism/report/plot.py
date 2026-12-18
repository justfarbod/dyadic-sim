"""Generate the comparison graphic from the verified cohort and benchmark results."""

import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

out = Path(__file__).parent
report = json.loads((out / "report.json").read_text())
s = report["summary"]
names = {
    "v6": "All v6 sessions",
    "llama": "Llama 3.1 / Llama 3.1",
    "mistral": "Mistral / Mistral",
    "qwen": "Qwen 3.5 / Mistral",
    "annomi": "AnnoMI",
    "cactus": "CACTUS",
    "graph2counsel": "Graph2Counsel",
    "magnet": "MAGneT",
}


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


rows = read(out / "sessions.csv")
others = read(out.parent / "realism" / "sessions.csv")
ink = "#152f42"
quiet = "#445e70"
teal = "#006c69"
ochre = "#aa5312"
blue = "#54738e"
pale = "#e0e9ee"
fig = plt.figure(figsize=(14, 8.35), facecolor="white")


def label(x, y, t, size=11, weight="normal", color=ink, **opts):
    fig.text(x, y, t, fontsize=size, weight=weight, color=color, va="center", **opts)


def box(x, y, w, h, tone):
    fig.add_artist(Rectangle((x, y), w, h, facecolor=tone, edgecolor="none"))


def rule(y):
    box(0.038, y, 0.922, 0.0016, pale)


n = report["eligible"]
cutoff = datetime.fromisoformat(report["cutoff"]).strftime("%d %b %Y   /   %H:%M CET")
label(0.04, 0.946, "Patient speech across the v6 replications", 22, "bold")
label(0.96, 0.945, cutoff, 10, "bold", quiet, ha="right")
label(
    0.04,
    0.89,
    f"{n} verified sessions   •   10 patient turns per conversation   •   Four reference datasets",
    12,
    color=quiet,
)
rule(0.849)
label(0.04, 0.798, "Patient / therapist", 11, "bold")
label(0.247, 0.798, "Sessions", 10, "bold", ha="right")
label(0.282, 0.798, "Words per turn", 12, "bold")
label(0.282, 0.761, "Mean and middle 50% of session averages", 9.4, color=quiet)
label(0.552, 0.798, "Lexical diversity", 12, "bold")
label(0.552, 0.761, "Median MTLD", 9.4, color=quiet)
label(0.769, 0.798, "Change labels", 12, "bold")
label(0.769, 0.761, "% of patient turns", 9.4, color=quiet)
scale = 110
for i, (key, name) in enumerate(names.items()):
    row = s[key]
    y = 0.695 - i * 0.059 - (0.044 if i >= 4 else 0)
    color = teal if i < 4 else ochre if i == 4 else blue
    if i == 0:
        box(0.032, y - 0.026, 0.94, 0.052, "#edf6f5")
    label(
        0.04,
        y,
        name,
        10.8,
        "bold" if i in (0, 4) else "normal",
        color if i <= 4 else ink,
    )
    label(0.247, y, f"{row['eligible']:,}", 10.6, color=quiet, ha="right")
    vals = [
        float(r["words_per_message"])
        for r in (rows if i < 4 else others)
        if key == "v6" or key == r.get("pair", r.get("dataset"))
    ]
    assert len(vals) == row["eligible"]
    a, b = np.quantile(vals, [0.25, 0.75])

    def at(x):
        return 0.282 + 0.183 * x / scale

    box(at(0), y - 0.001, at(scale) - at(0), 0.002, pale)
    box(at(a), y - 0.005, at(b) - at(a), 0.010, color)
    fig.add_artist(
        Line2D(
            [at(row["words_per_message"])],
            [y],
            transform=fig.transFigure,
            marker="o",
            ms=9,
            mfc=color,
            mec="white",
            mew=1.3,
            linestyle="",
        )
    )
    label(0.511, y, f"{row['words_per_message']:.1f}", 10.8, "bold", ha="right")
    for x, k, limit, suffix in (
        (0.552, "median_mtld", 100, ""),
        (0.769, "C_pct", max(40, max(s[d]["C_pct"] for d in names)), "%"),
    ):
        width = 0.129 * row[k] / limit
        box(x, y - 0.009, width, 0.018, color)
        label(
            x + width + 0.007,
            y,
            f"{row[k]:.1f}{suffix}",
            10.5,
            "bold" if i == 0 else "normal",
        )
rule(0.466)
rule(0.182)
label(
    0.04,
    0.14,
    "The dot marks the mean. The line spans the 25th to 75th percentiles. MTLD requires 100 patient words, leaving 79 AnnoMI sessions.",
    10,
    color=quiet,
)
label(
    0.04,
    0.101,
    f"Qwen 2.5 7B labeled all {n} v6 sessions and 20 per reference. Change includes insight, planning or acceptance and does not establish recovery.",
    10,
    color=quiet,
)
label(
    0.04,
    0.062,
    "AnnoMI contains human demonstrations of motivational interviewing. The other references are synthetic. Mistral refers to Mistral Nemo.",
    10,
    color=quiet,
)
fig.savefig(out / "comparison.png", dpi=155)
