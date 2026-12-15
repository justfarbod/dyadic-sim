# MAGneT versus Mistral-Nemo

From the project directory, run:

```bash
uv run python compare_therapists.py
```

The command prepares missing models and then runs **40 sessions**. It requires a
working NVIDIA driver, a running local Ollama server, and the Ollama CLI. It refuses
CPU-only inference, checks actual Ollama GPU memory use before and after requests,
and never changes drivers or services. Partial GPU offload is allowed and recorded
as a performance limitation. Automated tests use stub agents; use `--check` to
verify the actual local inference setup before running the study.

First-time setup downloads the pinned, ungated
[UKPLab/Llama3-MAGneT checkpoint](https://huggingface.co/UKPLab/Llama3-MAGneT)
(`f58ba6d5e8ccf563ee1da54e7378213523cf2b26`), converts it to FP16 GGUF with a
pinned official llama.cpp converter, quantizes it using `llama-quantize` to Q4_K_M,
and imports the resulting GGUF using `ollama create` **without** `--quantize`.
It also pulls any missing `mistral-nemo`,
`qwen2.5:7b`, and `qwen2.5:14b` models. Allow at least 55 GiB free for first setup,
including temporary import files. Downloads and outputs live under ignored `data/`;
Ollama also stores its imported models in its configured model store. If that store
is on another disk, make sure it has sufficient space too. Set `MAGNET_MODEL_DIR`
to relocate the checkpoint and tokenizer, and `OLLAMA_BASE_URL` for a different
localhost port. Remote inference endpoints and Ollama cloud models are rejected.
The model download does not upload transcripts; all generation and analysis run locally.

This GGUF path supports Ollama 0.35, whose Safetensors import accepts different
quantization names (`int4`, `int8`, etc.). Those formats are not interchangeable with
GGUF Q4_K_M. Conversion reuses existing HF downloads, caches completed stages, and
removes the temporary FP16 GGUF after successful quantization. CPU preprocessing is
allowed; the experiment's model inference still requires GPU use.
The converter checkout is pinned at `f5027fb21307eb264aed483242603d68c87b0fe3`.
The command uses an installed `llama-quantize` (including Ollama's bundled Linux
binary), or builds it from that checkout if CMake and a C++ compiler are available.
Use `LLAMA_QUANTIZE` to select an explicit executable. The quantizer identity and
output SHA-256 are recorded with the import. Build prerequisites, if needed:
`sudo apt install git cmake g++`.

## What is compared

- Ten conditions: no symptoms and all nine PHQ-9 conditions, at “nearly every day.”
- One graph and two patient profiles per condition, generated once and shared by both arms.
- Mistral-Nemo therapist with the existing CBT prior, and MAGneT therapist with its
  documented counselor instruction adapted to public dialogue only.
- Mistral-Nemo patient in both arms; ten patient–therapist exchanges per session;
  at most 300 output tokens per response, temperature 0.7, top-p 0.9.
- Recorded, matched per-profile/per-turn seeds, with alternating arm order.

The local Qwen models construct source graphs and validate generated profiles;
they do **not** judge counseling quality. The therapist never receives the source
graph, patient profile, or injected symptom label. MAGneT's client-information and
reason-for-counseling fields say “Not provided”; its labeled dialogue contains only
what the participants have said. The complete formatted MAGneT input is counted
using the pinned tokenizer, with output space reserved within 8,192 tokens.
Overflow fails rather than silently removing earlier conversation.

This compares **model-plus-prompt setups**, not an isolated model effect. There
are only two source profiles per condition, so results are exploratory. GPU seeds
do not guarantee identical results across machines. Speed includes request overhead
after readiness checks and can be influenced by caching and model switching.

## Results and resuming

Generator version 6 uses a new directory so older runs in `magnet_vs_nemo_v1`
remain intact. To summarize ratings from an older run, pass its directory
with `--output-dir` alongside `--summarize-ratings`.

Results are written to `data/therapist_comparisons/magnet_vs_nemo_v2/`:

| File/directory | Purpose |
|---|---|
| `report.md` | Readable setup and metric summary |
| `session_metrics.csv`, `session_metrics.json` | Per-session measurements, with evidence in JSON |
| `manifest.json` | Frozen design, checkpoint, model digests, prompts, runtime information |
| `inputs/` | Shared source graphs, profiles, hashes, and generation traces |
| `sessions/` | Complete and pending turns, exact requests, seeds, response timings, metadata, transcripts |
| `human_review/` | Twenty blinded A/B pairs, rubric, and editable ratings CSV |
| `unblinded/identity_key.json` | Identity mapping; keep away from reviewers |
| `failure.json` | Most recent run failure, removed after a successful rerun |

Rerun the same command after an interruption. Completed exchanges and pending patient
responses are reused, and completed sessions are not regenerated. A per-output lock
prevents concurrent runs. Changed inputs, design, model digests, or runtime versions
require a new `--output-dir`; existing results are not overwritten.

```bash
uv run python compare_therapists.py --check
uv run python compare_therapists.py --output-dir data/therapist_comparisons/another_run
```

`--check` does not download artifacts or generate conversations. It does load installed
models to verify GPU use, and it checks that the pinned import and tokenizer are present.

PHQ-9 lexicon measurements distinguish direct patient evidence, affirmative
confirmations of the **preceding** counselor question, and counselor vocabulary.
They are heuristic detections, not diagnoses or validated severity scores. The
report also includes repetition, response lengths, request latency, role-confusion,
and annotation-only flags, without silently filtering sessions. Other-symptom
detections need human inspection before being called invented symptoms.

## Human review

Give reviewers only the `human_review/` directory. Each packet contains the source
profile and both full conversations with opaque A/B labels. Randomization is stable
across resumes; identifying model references in generated speech are redacted.
Stylistic clues may still reveal identities.

Follow its README and fill `ratings.csv`: reviewer ID, six scores per side (1–5,
higher is better), preference (`A`, `B`, or `tie`), and supporting turn references.
Additional reviewers may append rows with distinct reviewer IDs. The rubric is
exploratory and is not the validated CTRS. Existing ratings are preserved on reruns.

```bash
uv run python compare_therapists.py --summarize-ratings
```

This uses no inference and does not require a GPU. It creates
`human_ratings_summary.json` and updates the report. Preference counts include only
rows with all scores, a preference, and evidence; partial scores have explicit
sample counts. Use `--ratings-file path/to/ratings.csv` for a separate ratings file.
No automated counseling-quality judge or automatic winner is used.

## Use MAGneT outside the comparison

After the setup command has prepared it:

```bash
uv run python run.py --therapist llama3-magnet:q4_k_m --patient mistral-nemo --orientation cbt
uv run python run_graph_experiment.py --model-mode local --therapist llama3-magnet:q4_k_m --patient mistral-nemo --output-dir data/graph_experiments/magnet_run
```

Both runners accept `--therapist-prompt auto|cbt|magnet`. `auto` selects MAGneT's
adapted counselor prompt for MAGneT and the existing CBT prior for other models.
The graph runner's two model flags are independent; its legacy default remains
Mistral-Nemo in both roles. GPU enforcement belongs to the comparison command;
ordinary standalone sessions retain their existing execution policy.
