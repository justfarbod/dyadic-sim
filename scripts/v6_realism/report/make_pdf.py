"""Generate the three-page v6 report from the complete replication tables."""

import csv
import json
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

base = Path(__file__).resolve().parent
dst = base.parents[2] / "output/pdf/v6-realism-report.pdf"
dst.parent.mkdir(parents=True, exist_ok=True)
r = json.loads((base / "report.json").read_text())
s = r["summary"]


def load(n):
    with (base / n).open() as f:
        return list(csv.DictReader(f))


reps = {x["dataset"]: x for x in load("repeats.csv")}
cells = {
    x["target"]: x
    for x in load("cells.csv")
    if x["pair"] == "qwen" and x["level"] == "3"
}
pairs = ["llama", "mistral", "qwen"]
ref = ["annomi", "cactus", "graph2counsel", "magnet"]
titles = {
    "v6": "All v6 sessions",
    "llama": "Llama / Llama",
    "mistral": "Mistral / Mistral",
    "qwen": "Qwen / Mistral",
    "annomi": "AnnoMI",
    "cactus": "CACTUS",
    "graph2counsel": "Graph2Counsel",
    "magnet": "MAGneT",
}
assert r["eligible"] == 540 and r["common_conditions"] == 180
assert all(s[k]["eligible"] == s[k]["rated"] == 180 for k in pairs)
assert len(cells) == 9 and all(int(row["rated"]) == 10 for row in cells.values())
assert all(s[k]["rated"] == 20 for k in ref)
assert s["v6"]["flow_3_n"] == 534
assert sum(int(reps[k]["sessions_with_repeat"]) for k in pairs) == 34
assert all(
    row["flow"] == "3"
    for row in load("scored_sessions.csv")
    if float(row["patient_repeat_pct"])
)
for name, f in [
    ("L", "lato/Lato-Regular"),
    ("B", "lato/Lato-Bold"),
    ("H", "lato/Lato-Heavy"),
    ("S", "charis/CharisSIL-Bold"),
]:
    fm.registerFont(TTFont(name, "/usr/share/fonts/truetype/" + f + ".ttf"))
W, H = A4
M = 39
R = W - M
A = R - M
navy = "#102D41"
muted = "#465F70"
teal = "#006E66"
violet = "#64439A"
blue = "#486B87"
orange = "#A44F11"
hair = "#CBD9DF"
tint = "#EAF5F2"
pale = "#F2F6F8"
c = canvas.Canvas(str(dst), pagesize=A4, pageCompression=1)
c.setTitle("Realism in simulated therapy conversations | dyadic-sim v6")
c.setAuthor("dyadic-sim")
c.setCreator("dyadic-sim research reports")
c.setSubject("Complete v6 replication study, 18 December 2026")


def box(x, y, w, h, fill):
    c.setFillColor(HexColor(fill))
    c.rect(x, H - y - h, w, h, fill=1, stroke=0)


def line(y, x=M, x2=R, color=hair, width=0.55):
    c.setLineWidth(width)
    c.setStrokeColor(HexColor(color))
    c.line(x, H - y, x2, H - y)


def text(x, y, t, z=11, f="L", color=navy, align="left", maxw=None):
    t = str(t)
    w = fm.stringWidth(t, f, z)
    if align == "right":
        x -= w
    if align == "center":
        x -= w / 2
    assert x > 0 and x + w <= W - M + 2 and (maxw is None or w <= maxw), (
        t,
        w,
        x + w,
        maxw,
    )
    c.setFont(f, z)
    c.setFillColor(HexColor(color))
    c.drawString(x, H - y, t)
    return w


def para(y, t, x=M, w=A, z=11.4, lead=15.4, color=navy, f="L", end=790):
    lines = simpleSplit(t, f, z, w)
    for i, ss in enumerate(lines):
        text(x, y + i * lead, ss, z, f, color)
    bottom = y + (len(lines) - 1) * lead
    assert bottom <= end, (t[:25], bottom, end)
    return bottom


def page(n, section):
    c.bookmarkPage("page" + str(n))
    c.addOutlineEntry(section, "page" + str(n))
    box(M, 24, 17, 3.8, teal)
    text(M + 24, 29, "DYADIC-SIM     /     V6", 9.4, "H", teal)
    text(R, 29, section.upper(), 9.2, "B", muted, "right")
    line(41)
    line(801)
    text(M, 819, "Conversation realism study     /     18 December 2026", 9, "B", muted)
    text(R, 819, f"{n}   /   3", 9.5, "H", teal, "right")


def h(y, t):
    text(M, y, t, 16.3, "S")


def fig(y, num, t):
    text(M, y, "FIG.  " + str(num), 9.2, "H", teal)
    text(M + 43, y, t, 15.2, "S")


def note(y, t, end=789):
    return para(y, t, z=9.6, lead=12.4, color=muted, end=end)


def hrow(y, parts):
    box(M, y - 13, A, 19, pale)
    for x, txt, align in parts:
        text(x, y, txt, 9.3, "H", muted, align)


def link(x, y, txt, url):
    w = text(x, y, txt, 9.6, "B", teal)
    line(y + 2, x, x + w, teal, 0.5)
    c.linkURL(url, (x, H - y - 3, x + w, H - y + 10), relative=0, thickness=0)
    return x + w


page(1, "Data and methods")
text(M, 82, "Realism in simulated therapy", 28.6, "S")
text(M, 113, "conversations", 28.6, "S")
para(
    141,
    "How closely does simulated patient speech resemble the speech in four counseling datasets? We compared 540 complete v6 sessions and examined how the patient’s assigned symptoms affected the language of the conversation.",
    z=12.3,
    lead=16.5,
    color=muted,
    end=181,
)
h(207, "How we generated the sessions")
para(
    228,
    "Two AI agents took turns as patient and therapist. Each English conversation began with the same therapist greeting and followed a cognitive behavioral therapy format. We checked the models, symptom assignments and ten patient replies in every session.",
    end=264,
)
para(
    286,
    "For each model pair, we ran ten sessions per symptom and frequency using the nine items of the Patient Health Questionnaire (PHQ-9). At level 0 all symptoms were absent. At level 3 only the target symptom occurred nearly every day. Each pair had 90 sessions per level.",
    end=322,
)
hrow(
    349,
    [
        (M + 6, "Patient model", "left"),
        (241, "Therapist model", "left"),
        (R - 95, "Sessions", "right"),
        (R - 6, "Patient turns", "right"),
    ],
)
for i, (pat, ther) in enumerate(
    [
        ("Llama 3.1", "Llama 3.1"),
        ("Mistral Nemo", "Mistral Nemo"),
        ("Qwen 3.5 397B-A17B", "Mistral Nemo"),
    ]
):
    y = 371 + i * 21
    text(M + 6, y, pat, 10.8, "B")
    text(241, y, ther, 10.8)
    text(R - 95, y, "180", 10.8, align="right")
    text(R - 6, y, "1,800", 10.8, align="right")
    line(y + 6)
h(451, "What we compared")
para(
    472,
    "We combined consecutive messages from the same speaker and compared the first ten patient turns in each eligible session. Text measures used every eligible transcript. For judge ratings, we sampled 20 sessions from each external dataset using the same random seed.",
    end=511,
)
hrow(
    539,
    [
        (M + 6, "Reference", "left"),
        (174, "Conversation source", "left"),
        (R - 82, "Eligible", "right"),
        (R - 6, "Rated", "right"),
    ],
)
for i, k in enumerate(ref):
    y = 560 + i * 20
    text(M + 6, y, titles[k], 10.6, "B")
    text(
        174,
        y,
        "Human motivational interviewing demos"
        if not i
        else "Synthetic counseling conversations",
        10.3,
    )
    text(R - 82, y, f"{s[k]['eligible']:,}", 10.6, align="right")
    text(R - 6, y, 20, 10.6, align="right")
    line(y + 6)
h(659, "How we measured realism")
para(
    680,
    "We counted words and exact repeats, and used PSI-Bench measures for vocabulary diversity and patient language. A local Qwen 2.5 7B judge labeled emotional tone and signs of change in each turn. It also used Therapy-Eval prompts to rate counselor authenticity and dialogue flow from 0 to 4 in all 540 simulations and 80 reference sessions.",
    end=735,
)
note(
    754,
    "A change label can reflect insight, acceptance or a plan. It does not show clinical improvement. We report each measure separately because the datasets differ in purpose and recording style.",
    end=771,
)
text(M, 787, "Methods", 9.6, "H", muted)
x = link(M + 48, 787, "PSI-Bench", "https://aclanthology.org/2026.multipsyche-1.10/")
link(
    x + 16,
    787,
    "Therapy-Eval",
    "https://github.com/UKPLab/emnlp2026-graph2counsel/tree/91df9951b41e6ab15272f43d6cef1b27214e513f/Therapy-Eval",
)
c.showPage()


def color(k):
    return orange if k == "annomi" else blue if k in ref else teal


def bar(x, y, val, cap, width, maxx, col, suffix="", digits=1):
    assert 0 <= val <= cap
    length = width * val / cap
    if val:
        box(x, y - 6.8, length, 7.2, col)
    text(maxx, y, f"{val:.{digits}f}" + suffix, 10.5, "B", navy, "right")


def colhead(x, y, title, sub):
    text(x, y, title, 10.5, "H")
    text(x, y + 13, sub, 9.3, "L", muted)


page(2, "Comparison with reference data")
text(M, 80, "Patient speech across datasets", 23.8, "S")
para(
    102,
    "The first model in each pair plays the patient. Teal marks the simulations, orange the human demonstrations in AnnoMI and blue the three synthetic references.",
    z=11.6,
    lead=15.3,
    color=muted,
    end=121,
)
fig(154, 1, "Turn length, vocabulary and signs of change")
colhead(M, 180, "Source", "Patient / therapist")
colhead(167, 180, "Turn length", "Mean words")
colhead(299, 180, "Vocabulary diversity", "Median MTLD")
colhead(434, 180, "Change labels", "% of patient turns")
line(203)
for i, k in enumerate(["v6"] + pairs + ref):
    y = 222 + i * 23 + (10 if i >= 4 else 0)
    if i == 0:
        box(M - 4, y - 15, A + 8, 22, tint)
    if i == 4:
        line(y - 20)
    text(M, y, titles[k], 10.7, "H" if i in (0, 4) else "B", color(k))
    bar(167, y, s[k]["words_per_message"], 100, 81, 279, color(k))
    bar(299, y, s[k]["median_mtld"], 100, 81, 411, color(k))
    bar(434, y, s[k]["C_pct"], 30, 80, R, color(k), "%")
line(404)
note(
    422,
    "MTLD measures lexical diversity. Higher values mean more varied vocabulary. The 100-word minimum left 79 AnnoMI sessions and all sessions elsewhere. Change labels use the rated samples on page 1.",
    end=439,
)
fig(474, 2, "How often patients repeated themselves")
para(
    494,
    "A reply counts as a repeat when it matches an earlier patient reply in the same session word for word. The two panels distinguish how often repeats occur from how long they are.",
    z=10.6,
    lead=14.2,
    color=muted,
    end=513,
)
colhead(M, 537, "Source", "Patient / therapist")
colhead(167, 537, "Sessions with a repeat", "Share and count")
colhead(378, 537, "Length of repeated replies", "Median words")
line(558)
for i, k in enumerate(pairs + ref):
    y = 577 + i * 23 + (9 if i >= 3 else 0)
    if i == 3:
        line(y - 19)
    d = reps[k]
    a = int(d["sessions_with_repeat"])
    n = int(d["eligible"])
    text(M, y, titles[k], 10.7, "B", color(k))
    bar(167, y, 100 * a / n, 45, 78, 281, color(k), "%")
    text(357, y, f"{a} / {n:,}", 9.8, "L", muted, "right")
    if a:
        bar(378, y, float(d["median_words"]), 120, 131, R, color(k))
    else:
        text(378, y, "No repeats", 10, "L", muted)
line(736)
note(
    754,
    "Qwen repeated a reply only once, so its 117-word median represents a single turn. In 31 of Mistral’s 36 duplicate turns, the patient repeated their immediately preceding reply.",
    end=781,
)
c.showPage()
page(3, "Symptom levels and interpretation")
text(M, 80, "Speech by symptom frequency", 23.8, "S")
fig(115, 3, "Patient tone and signs of change by model pair")
para(
    136,
    "Each pairing contributed 900 patient turns at each level. The bars show the share of turns the judge labeled as negative or as expressing change.",
    z=10.6,
    lead=13.7,
    color=muted,
    end=151,
)
for x, col, t in [
    (M, teal, "Level 0  /  All symptoms absent"),
    (245, violet, "Level 3  /  One symptom nearly every day"),
]:
    box(x, 166, 10, 7, col)
    text(x + 15, 173, t, 10.1, "B", col)
text(M, 198, "Patient / therapist", 10.6, "H")
text(181, 198, "Negative tone", 10.6, "H")
text(386, 198, "Change labels", 10.6, "H")
line(206)
for i, k in enumerate(pairs):
    y = 230 + 39 * i
    text(M, y, titles[k], 10.8, "B")
    for l, dy, col in [("0", -7, teal), ("3", 7, violet)]:
        d = s[k + "_level" + l]
        bar(181, y + dy, d["negative_pct"], 30, 125, 350, col, "%")
        bar(386, y + dy, d["C_pct"], 30, 125, R, col, "%")
line(329)
fig(361, 4, "Negative tone in Qwen sessions by target symptom")
para(
    382,
    "Each level 3 row represents 10 sessions and 100 patient turns. The baseline pools the 90 level 0 sessions because all nine symptoms were absent in each one.",
    z=10.6,
    lead=13.7,
    color=muted,
    end=400,
)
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
order = sorted(names, key=lambda k: -float(cells[k]["negative_pct"]))
for i, k in enumerate([None] + order):
    y = 421 + i * 17.8 + (6 if i else 0)
    if not i:
        box(M - 4, y - 13.2, A + 8, 19, tint)
    text(
        M,
        y,
        names[k] if k else "Level 0 baseline",
        10.2,
        "B" if not i else "L",
        navy if i else teal,
    )
    v = float(cells[k]["negative_pct"]) if k else s["qwen_level0"]["negative_pct"]
    bar(210, y, v, 75, 296, R, violet if i else teal, "%", 0 if i else 1)
line(602)
h(630, "What the results mean")


def finding(y, label, desc):
    text(M, y, label, 11, "H", teal)
    para(y, desc, x=139, w=R - 139, z=10.9, lead=13.5, end=y + 28)


finding(
    651,
    "Turn length",
    "All three pairings produced longer replies than AnnoMI. Qwen averaged 98.4 words per turn, 5.4 times the AnnoMI average of 18.3.",
)
finding(
    688,
    "Symptom levels",
    "From level 0 to level 3, Qwen’s share of negative turns rose from 14.2% to 29.9%. Its share of change labels fell from 26.1% to 15.2%.",
)
finding(
    725,
    "Flow ratings",
    "The judge scored flow 3 out of 4 in 534 of 540 sessions, including all 34 with repeats. This score did little to distinguish sessions with long duplicate replies.",
)
note(
    768,
    "Interpret symptom differences cautiously. Each target has just ten Qwen sessions at level 3. AnnoMI uses demonstrations, and the judge rated only 20 sessions per reference. These data cannot establish clinical realism.",
    end=784,
)
c.showPage()
c.save()
