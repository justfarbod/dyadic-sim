# Automatic conversation comparisons

Run from the project root after importing the four releases into
`data/external/converted/{annomi,cactus,graph2counsel,magnet}`. The command
reads those session directories directly. The importer lives on
`feature/external-dataset-importers`.

```bash
uv sync --extra realism
uv run --extra realism python -m nltk.downloader punkt_tab
# All eligible sessions, no model needed
uv run --extra realism dyadic-sim compare-realism --output-dir data/results/realism-text
# Same measures plus local model ratings on up to 20 sessions per source
uv run --extra realism dyadic-sim compare-realism --judge-sample 20 --seed 42
```

For model ratings, start Ollama with the selected model available locally
(default `qwen2.5:7b`). Set `--judge-sample -1` for every eligible session.
Each ten-turn window takes 22 requests before caching. The judge contacts
only the local Ollama endpoint at 127.0.0.1. Use a local model, as cloud
models can relay transcripts. On first use the command retrieves public research
resources from GitHub by commit and SHA-256. It reads literal prompt and marker
definitions without executing downloaded Python. The cache in
`data/realism_cache` stores these resources and individual scores or labels
keyed by model digest and request hash. Rerunning reuses completed predictions.

## Cohorts and units

The default simulation cohort is the immediate children of `data/sessions`.
Use `--sessions-dir` to evaluate a different run and `--output-dir` to save a
separate result. Consecutive utterances by one speaker become a single turn.
The window starts with the first recorded speech (including a saved therapist
opener) and ends before patient turn 11, retaining the therapist's reply when
present. The default `--turns 10` matches the local runs, shortening PSI-Bench's
16-turn comparison. Repetitions and cross-speaker echoes are retained. The
sample orders eligible sessions by SHA-256 of `seed/session_id` within each
source. Matching controls the number of patient turns only. Topics, clinical
modalities, transcription conventions and shared profiles can differ.

## Interpreting the outputs

- `summary.csv` has the eligible, excluded, MTLD and rated sample sizes,
  language measures and 0–4 score distributions. `sessions.csv` contains the
  underlying text statistics without transcripts.
- `comparison.csv` compares the simulation with each reference. Higher length
  similarity (0–100) means closer means for patient words per turn and words per
  sentence. Each component is 100 times the smaller mean divided by the larger.
  Smaller Wasserstein distance means closer distributions of per-session MTLD.
  No rescaling by the worst corpus is applied.
- With a judge, `ratings.jsonl` contains both scores and patient turn labels.
  `progression.csv` gives label proportions at each turn. P, T, C and F mean
  problem, transition, change and filler. Valence is negative, neutral or positive.
  The average of the per-turn SciPy Jensen–Shannon **distances** (natural log)
  compares each trajectory with the simulation. Zero means identical proportions.
- `report.json` includes the settings, upstream revisions, import summaries,
  exclusions, aggregate results and judge identity when enabled. Use a distinct
  output directory to retain earlier results.

## Methods and limits

[PSI-Bench](https://aclanthology.org/2026.multipsyche-1.10/) and its
[reference code](https://github.com/nguyenkhoihoang/PSI-Bench/tree/0c1cd498afe030cd96a43586a114877e8b4ec1f3/psibench/eval)
provide the patient measures. Word counts split on whitespace. English NLTK
Punkt segments each message, then words per sentence are averaged over messages.
MTLD measures vocabulary diversity using LexicalRichness at 0.72 in both
directions, for sessions with at least 100 patient words. Marker rates count
matches per 1,000 approximate tokens (joined patient characters divided by four,
rounded down per session). Prevalence counts the percentage of messages with
a match. The nonfluency list includes ellipses, so punctuation conventions matter.
The turn judges use PSI-Bench's single-turn prompts and CLI history defaults
(last four prior messages for PTC, first four for valence). The individual labels
are model predictions. Out-of-vocabulary turn labels trigger one retry with
constrained decoding over the allowed labels. A change label can reflect planning or insight and does
not establish recovery.

[Graph2Counsel's Therapy-Eval](https://github.com/UKPLab/emnlp2026-graph2counsel/tree/91df9951b41e6ab15272f43d6cef1b27214e513f/Therapy-Eval)
provides the automatic prompts for dialogue flow and counselor authenticity.
The former assesses continuity and natural phrasing. The latter addresses
counselor genuineness, acceptance and empathy. The local judge replaces the
authors' GPT-4o, so published scores and expert rankings are separate benchmarks.
CAMI's human ratings are excluded.

Additional descriptive checks average each session's therapist words per
turn, patient share of all words, and percentage of same-speaker turns that
duplicate earlier trimmed text exactly. These checks are sensitive to formatting.
All measures are reported separately. AnnoMI contains human-performed
motivational interviewing demonstrations, and the other three references are
synthetic. None supplies clinical ground truth for patient realism.

## V6 replication study

See the [study scripts](scripts/v6_realism/README.md) for generation, verification,
scoring, symptom-level results, figures and the PDF report.
