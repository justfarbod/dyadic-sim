"""Rebuild the figure set and standalone viewer from the fixed v6 outputs."""

import csv
import json
import zipfile
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

here = Path(__file__).parent
root = here.parent
r = json.loads((root / "report.json").read_text())
s = r["summary"]
assert r["eligible"] == 540 and r["common_conditions"] == 180


def read(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


reps = {x["dataset"]: x for x in read("repeats.csv")}
events = read("repeat_events.csv")
rows = read("scored_sessions.csv")
dup = [x for x in rows if float(x["patient_repeat_pct"])]
repeat_flow = sum(x["flow"] == "3" for x in dup)
assert len(rows) == 540 and all(x["fully_matched"] == "True" for x in rows)
keys = ["v6", "llama", "mistral", "qwen", "annomi", "cactus", "graph2counsel", "magnet"]
labels = [
    "V6 pooled",
    "Llama / Llama",
    "Mistral / Mistral",
    "Qwen / Mistral",
    "AnnoMI",
    "CACTUS",
    "Graph2Counsel",
    "MAGneT",
]
ink = "#112d40"
quiet = "#415b6e"
teal = "#006d67"
amber = "#ac5011"
blue = "#496d8c"
rule = "#d7e2e8"
light = "#ecf5f3"
purple = "#574593"
mpl.rcParams.update(
    {"font.family": "Lato", "svg.hashsalt": "v6", "axes.unicode_minus": False}
)


def txt(x, y, text, size=18, c=ink, w="normal", ha="left"):
    return ax.text(
        x, y, text, fontsize=size * 0.72, va="center", ha=ha, color=c, fontweight=w
    )


def rect(x, y, width, height, color):
    ax.add_patch(Rectangle((x, y), width, height, fc=color, ec="none"))


def dot(x, y, c, size=10, marker="o"):
    ax.plot(x, y, marker=marker, ms=size * 0.72, mec="white", mew=0.7, mfc=c, ls="none")


def line(x, y, x2, y2, c=rule, lw=1):
    ax.plot([x, x2], [y, y2], color=c, lw=lw, solid_capstyle="butt", zorder=0.75)


def begin(idx, tag, title, sub):
    global fig, ax
    fig = plt.figure(figsize=(11, 6), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1100), ylim=(600, 0))
    ax.set_axis_off()
    txt(32, 26, f"V6   /   {idx:02d}      {tag.upper()}", 15, teal, "heavy")
    txt(1067, 26, "18 DEC 2026     •     COMPLETE", 14, quiet, "bold", "right")
    txt(31, 65, title, 31, ink, "heavy")
    txt(32, 102, sub, 18, quiet)
    line(32, 124, 1068, 124)


def finish(name, notes):
    line(32, 524, 1068, 524)
    for i, n in enumerate(notes):
        txt(32, 548 + 24 * i, n, 16, quiet)
    fig.canvas.draw()
    extents = [t.get_window_extent() for t in ax.texts]
    for i, b in enumerate(extents):
        assert b.x0 >= 0 and b.x1 < 1100 and b.y0 > 0 and b.y1 < 600, (
            name,
            ax.texts[i].get_text(),
            b,
        )
        for j in range(i):
            assert not b.overlaps(extents[j]), (
                name,
                ax.texts[i].get_text(),
                ax.texts[j].get_text(),
            )
    fig.savefig(here / (name + ".png"), dpi=180)
    fig.savefig(here / (name + ".svg"), metadata={"Date": None})
    plt.close(fig)


focus_keys = ["qwen", "qwen_level0", "qwen_level3", "v6"] + keys[4:]
focus_names = [
    "Qwen / Mistral",
    "Qwen · level 0",
    "Qwen · level 3",
    "All v6 pairs",
] + labels[4:]


def source(i, focus):
    return (focus_keys if focus else keys)[i]


def row(i, focus):
    y = 203 + 39 * i + (17 if i >= 4 else 0)
    if i == 0:
        rect(24, y - 18, 1052, 36, light)
    if i == 4:
        line(32, y - 28, 1068, y - 28)
    c = teal if i < 4 else amber if i == 4 else blue
    if focus and i == 2:
        c = purple
    if focus and i == 3:
        c = quiet
    txt(
        32,
        y,
        (focus_names if focus else labels)[i],
        18,
        c,
        "heavy" if i in (0, 4) else "bold",
    )
    return y, c


def heading(n):
    txt(32, 155, "Patient / therapist", 17, ink, "bold")
    txt(241, 155, n, 17, ink, "bold", "right")


def overview(focus):
    begin(
        1,
        "Patient speech",
        f"Qwen patients averaged {s['qwen']['words_per_message']:.1f} words per turn across 180 sessions"
        if focus
        else "Patient replies were longer in every v6 pairing than in AnnoMI",
        "Qwen 3.5 397B-A17B played the patient and Mistral Nemo played the therapist. Each symptom level has 90 sessions."
        if focus
        else "Each pairing covers all 180 combinations of symptom, frequency and replication. The pooled mean gives each pairing equal weight.",
    )
    heading("N")
    columns = [
        (276, 194, "Words per turn", "Mean", "words_per_message", 105),
        (552, 176, "Lexical diversity", "Median MTLD", "median_mtld", 100),
        (818, 173, "Change labels", "Share of patient turns", "C_pct", 26),
    ]
    for x, _width, title, unit, *_ in columns:
        txt(x, 146, title, 19, ink, "heavy")
        txt(x, 169, unit, 16, quiet)
    for i in range(8):
        y, c = row(i, focus)
        d = s[source(i, focus)]
        txt(241, y, f"{d['eligible']:,}", 17, quiet, ha="right")
        for x, width, _title, _unit, k, cap in columns:
            v = d[k]
            rect(x, y - 8, width * v / cap, 16, c)
            txt(
                x + width * v / cap + 9,
                y,
                f"{v:.1f}" + ("%" if k == "C_pct" else ""),
                17,
                ink,
                "bold",
            )
    finish(
        "speech" + ("_qwen" if focus else ""),
        [
            "AnnoMI contains human demonstrations. The other references are synthetic. MTLD requires 100 patient words, leaving 79 AnnoMI sessions.",
            "The judge labeled all displayed v6 sessions and 20 per reference. Change includes insight, planning or acceptance.",
        ],
    )


def ratings(focus):
    v = s[source(0, focus)]
    begin(
        2,
        "Automatic ratings",
        f"Flow scored 3 out of 4 in {v['flow_3_n']} of {v['rated']} {'Qwen' if focus else 'v6'} sessions",
        "Each bar shows how the local Qwen 2.5 7B judge distributed its scores. Numbers at right are means.",
    )
    heading("Rated")
    cols = ["#9d4248", "#d88556", "#e5c992", "#077772", "#293856"]
    for x, t in [(275, "Counselor authenticity"), (693, "Conversation flow")]:
        txt(x, 149, t, 19, ink, "heavy")
        for k, c in enumerate(cols):
            rect(x + k * 55, 166, 19, 11, c)
            txt(x + k * 55 + 24, 171, str(k), 15, quiet, "bold")
    for i in range(8):
        y, _ = row(i, focus)
        d = s[source(i, focus)]
        txt(241, y, d["rated"], 17, quiet, ha="right")
        for x, metric in [(275, "authenticity"), (693, "flow")]:
            offset = x
            for k, c in enumerate(cols):
                n = d[f"{metric}_{k}_n"]
                width = 308 * n / d["rated"]
                rect(offset, y - 11, width, 22, c)
                if width > 54:
                    txt(
                        offset + width / 2,
                        y,
                        f"{100 * n / d['rated']:.0f}%",
                        15,
                        "white" if k in [0, 3, 4] else ink,
                        "heavy",
                        "center",
                    )
                offset += width
            assert abs(offset - x - 308) < 0.01
            txt(x + 367, y, f"{d[metric]:.2f}", 18, ink, "bold", "right")
    finish(
        "ratings" + ("_qwen" if focus else ""),
        [
            "Authenticity evaluates the counselor’s empathy and genuineness. Flow evaluates continuity and phrasing. Both scales run from 0 to 4.",
            "All Qwen sessions use Mistral Nemo as the therapist. Each reference has 20 rated sessions."
            if focus
            else f"{repeat_flow} of {len(dup)} v6 sessions containing an exact patient repeat received a flow score of 3. Each reference has 20 rated sessions.",
        ],
    )


def repetition():
    begin(
        3,
        "Exact repetition",
        "Mistral patients repeated entire replies in 33 of 180 sessions",
        "Repeated turns had a median length of 44.5 words for Mistral and one word for AnnoMI.",
    )
    txt(32, 153, "Patient / therapist", 17, ink, "bold")
    txt(226, 153, "Sessions with a repeat", 19, ink, "heavy")
    txt(562, 153, "Affected / total", 16, quiet, "bold", "right")
    txt(625, 153, "Length of repeated replies", 19, ink, "heavy")
    txt(1066, 153, "Median", 16, quiet, "bold", "right")
    for j in range(7):
        i = j + 1
        key = keys[i]
        d = reps[key]
        y = 200 + 41 * j + (16 if j >= 3 else 0)
        if j == 3:
            line(32, y - 29, 1068, y - 29)
        c = teal if j < 3 else amber if j == 3 else blue
        txt(32, y, labels[i], 18, c, "bold")
        n = int(d["eligible"])
        a = int(d["sessions_with_repeat"])
        rect(226, y - 7, 185 * a / n / 0.45, 14, c)
        txt(226 + 185 * a / n / 0.45 + 7, y, f"{100 * a / n:.1f}%", 16, ink, "bold")
        txt(562, y, f"{a:,} / {n:,}", 17, quiet, ha="right")
        vals = [int(e["words"]) for e in events if e["dataset"] == key]
        assert len(vals) == int(d["duplicate_turns"])
        if vals:
            q = np.quantile(vals, [0, 0.25, 0.5, 0.75, 1])
            low, p25, med, p75, high = 625 + q * 2.35
            line(low, y, high, y, c, 1.3)
            for x in (low, high):
                line(x, y - 5, x, y + 5, c, 1)
            rect(p25, y - 6, p75 - p25, 12, c)
            dot(med, y, c, 15, "D")
            txt(1066, y, f"{q[2]:g}", 18, ink, "bold", "right")
        else:
            txt(625, y, "No repeats", 16, quiet)
            txt(1066, y, "—", 18, quiet, ha="right")
    for v in range(0, 141, 20):
        txt(625 + v * 2.35, 496, str(v), 15, quiet, ha="center")
    txt(1066, 496, "words", 15, quiet, ha="right")
    finish(
        "repetition",
        [
            "The diamond marks the median, the thick bar spans the middle 50% and the thin line shows the full range. Qwen had one repeat.",
            "A repeat matches an earlier patient turn word for word. In 31 of 36 Mistral repeats, the immediately preceding patient reply was identical.",
        ],
    )


def levels():
    assert all(s[k + "_level3"]["C_pct"] < s[k + "_level0"]["C_pct"] for k in keys[:4])
    begin(
        4,
        "Symptom frequency",
        "Change labels were less frequent at level 3 in all three pairs",
        "Each bar shows the percentage of patient turns that the judge assigned the indicated label.",
    )
    headings = [
        (261, "Change", "C_pct"),
        (542, "Negative tone", "negative_pct"),
        (823, "Positive tone", "positive_pct"),
    ]
    txt(32, 151, "Patient / therapist", 17, ink, "bold")
    for x, title, _k in headings:
        txt(x, 151, title, 19, ink, "heavy")
    for i in range(4):
        y = 205 + 87 * i
        if not i:
            rect(24, y - 36, 1052, 72, light)
        txt(32, y - 11, labels[i], 18, ink, "bold")
        a, b = [s[keys[i] + "_level" + l] for l in ["0", "3"]]
        txt(32, y + 13, f"{a['eligible']} / {b['eligible']} sessions", 16, quiet)
        for j, (d, c) in enumerate([(a, teal), (b, purple)]):
            y1 = y - 13 + j * 26
            txt(230, y1, str(j * 3), 17, c, "heavy", "right")
            for x, _title, k in headings:
                width = d[k] * 6.25
                rect(x, y1 - 8, width, 16, c)
                txt(x + width + 8, y1, f"{d[k]:.1f}%", 17, c, "heavy")
    rect(32, 541, 18, 13, teal)
    txt(58, 548, "Level 0  ·  All nine symptoms absent", 16, teal, "bold")
    rect(453, 541, 18, 13, purple)
    txt(
        479,
        548,
        "Level 3  ·  Only the target symptom occurs nearly every day",
        16,
        purple,
        "bold",
    )
    txt(
        32,
        573,
        "Counts follow level 0 / level 3. The judge labeled ten patient turns per session. A change label does not establish clinical improvement.",
        16,
        quiet,
    )
    finish("levels", [])


def progression(focus, metric):
    desc = {"C": "change", "positive": "positive tone", "negative": "negative tone"}[
        metric
    ]
    begin(
        5,
        "Conversation progression",
        f"How often the judge identified {desc} at each patient turn",
        "Each cell shows the percentage of rated sessions carrying this label at that turn. Darker cells indicate higher shares.",
    )
    heading("Rated")
    cmap = LinearSegmentedColormap.from_list(
        "scale", ["#f2f6f7", "#92d4c6", "#057873", "#072f45"]
    )
    for j in range(10):
        txt(304 + 80 * j, 155, f"{j + 1}", 18, ink, "bold", "center")
    for i in range(8):
        y, _ = row(i, focus)
        src = source(i, focus)
        d = s[src]
        txt(241, y, d["rated"], 17, quiet, ha="right")
        vals = r["progression"][src]
        assert [p["turn"] for p in vals] == list(range(1, 11))
        for j, p in enumerate(vals):
            v = 100 * p[metric]
            x = 304 + 80 * j
            col = cmap(min(v / 60 if metric != "negative" else v / 100, 1.0))
            rect(x - 39, y - 18, 78, 36, col)
            txt(
                x,
                y,
                f"{v:.0f}%",
                17,
                "white" if col[1] < 0.56 else ink,
                "bold",
                "center",
            )
    finish(
        f"turns_{metric}" + ("_qwen" if focus else ""),
        [
            "Change can reflect insight, planning or acceptance. It does not establish recovery."
            if metric == "C"
            else "The local judge labels each patient turn as positive, neutral or negative. Percentages are rounded to the nearest whole number.",
            "Each external source has 20 rated sessions, so one session moves a cell by 5 percentage points. Values are rounded.",
        ],
    )


def symptoms():
    names = {
        "lack_of_pleasure": "Loss of pleasure",
        "depressed_mood": "Depressed mood",
        "sleep_problems": "Sleep problems",
        "low_energy": "Low energy",
        "appetite_changes": "Appetite changes",
        "feelings_of_failure_or_guilt": "Failure or guilt",
        "concentration_problems": "Difficulty concentrating",
        "psychomotor_changes": "Psychomotor changes",
        "thoughts_of_death_or_self_harm": "Thoughts of death or self-harm",
    }
    cells = {
        a["target"]: a
        for a in read("cells.csv")
        if a["pair"] == "qwen" and a["level"] == "3"
    }
    assert cells.keys() == names.keys() and all(
        int(c["rated"]) == 10 for c in cells.values()
    )
    begin(
        6,
        "Qwen by symptom",
        "Qwen patient speech across the nine target symptoms",
        "The baseline pools all 90 level 0 sessions. Each level 3 row contains 10 sessions with only the named symptom present.",
    )
    cols = [
        (342, "Words per turn", "words_per_message", 115),
        (596, "Change labels", "C_pct", 50),
        (840, "Negative tone", "negative_pct", 60),
    ]
    txt(32, 152, "Qwen / Mistral", 18, ink, "heavy")
    ref = s["qwen_level0"]
    for x, title, _k, _limit in cols:
        txt(x, 152, title, 18, ink, "heavy")
    for j, key in enumerate([None, *names]):
        d = ref if j == 0 else cells[key]
        y = 189 + j * 33 + (12 if j else 0)
        if j == 0:
            rect(24, y - 16, 1052, 32, light)
        c = purple if j else teal
        txt(
            32,
            y,
            names[key] if j else "All symptoms absent",
            17,
            ink if j else teal,
            "bold",
        )
        for x, _title, k, limit in cols:
            scale = 158 / max(
                limit, max(float(v[k]) for v in cells.values()), float(ref[k])
            )
            v = float(d[k])
            rect(x, y - 6, scale * v, 12, c)
            if j:
                tick = x + scale * float(ref[k])
                ax.plot([tick, tick], [y - 10, y + 10], lw=3.0, color="white", zorder=2)
                ax.plot([tick, tick], [y - 10, y + 10], lw=1.5, color=teal, zorder=3)
            txt(
                x + 168,
                y,
                f"{v:.1f}" + ("%" if k != "words_per_message" else ""),
                16,
                ink,
                "bold",
            )
    finish(
        "symptoms_qwen",
        [
            "Teal marks the baseline. Purple shows sessions with one symptom present nearly every day. Percentages refer to patient turns.",
            "These are descriptive results from small groups. Each session contributes ten turns, which may be related within a conversation.",
        ],
    )


def build():
    for m in (False, True):
        overview(m)
        ratings(m)
        for k in ("C", "positive", "negative"):
            progression(m, k)
    repetition()
    levels()
    symptoms()
    files = [
        "speech",
        "ratings",
        "repetition",
        "levels",
        "turns_C",
        "turns_positive",
        "turns_negative",
    ]
    files += [k + "_qwen" for k in files if k not in ("repetition", "levels")]
    files.append("symptoms_qwen")
    import base64

    images = {
        k: "data:image/svg+xml;base64,"
        + base64.b64encode((here / (k + ".svg")).read_bytes()).decode()
        for k in files
    }
    (here / "viewer.html").write_text(
        (here / "template.html").read_text().replace("/*DATA*/null", json.dumps(images))
    )
    with zipfile.ZipFile(here / "v6-figures.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for stem in files:
            for ext in (".png", ".svg"):
                z.write(here / (stem + ext), ext[1:] + "/" + stem + ext)
        z.write(here / "viewer.html", "viewer.html")


if __name__ == "__main__":
    build()
