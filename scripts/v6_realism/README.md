# V6 replication scripts

These are the scripts for the 18 December 2026 study. Each of three patient and
therapist pairings covers nine PHQ-9 targets at frequencies 0 and 3, with ten
replications per condition. Files are relative to the run directory. Copy the
scripts into the ignored data tree before running them. Run the commands
below from the repository root with the [realism dependencies](../../REALISM.md)
installed. Use a fresh directory for each run.

## Generation

The following setup recreates the generator version used for this study.
It needs Git history including `c247ba3`, Linux, a systemd user session,
and local Ollama with `mistral-nemo` and `llama3.1` on port 11434.

```bash
umask 077
study=data/v6_replications
mkdir -p data
mkdir "$study" && mkdir "$study/snapshot"
git archive c247ba3 dyadic_sim config | tar -xf - -C "$study/snapshot"
cp scripts/v6_realism/generation/{*.py,resume.sh} "$study/"
.venv/bin/python "$study/batch.py" prepare
.venv/bin/python "$study/verify.py" --once
```

To start or resume generation, run `bash data/v6_replications/resume.sh`.
This launches local generation and verification services and **sends simulated
patient prompts and conversation history to GWDG SAIA** for Qwen. It uses
a hidden prompt and a temporary key file outside the repository. The Qwen
worker checks model demand, respects quota headers, and removes its temporary
key after completing the queue. Monitor `progress.md` and `index.csv` in the
study directory. A new generation can produce different conversations.

## Analysis and figures

For existing runs, skip generation. The analysis uses the verified
`data/v6_replications/index.csv`, native session directories, and the
four converted external datasets. First prepare the reference results as in
[REALISM.md](../../REALISM.md) with 10 turns, 20 judged sessions per dataset,
seed 42 and local Ollama. The scripts use only the external reference rows
from `data/results/realism`. They check the model digest and reuse cached
predictions. No SAIA key is needed to score sessions.

```bash
out=data/results/realism-replications-20261218
mkdir "$out"
cp -r scripts/v6_realism/report/. "$out/"
cp -p data/v6_replications/index.csv "$out/"
.venv/bin/python "$out/score.py"
.venv/bin/python "$out/summarize.py"
.venv/bin/python "$out/repeats.py"
.venv/bin/python "$out/plot.py"
.venv/bin/python "$out/figures/draw.py"
.venv/bin/python "$out/write_report.py"
.venv/bin/python "$out/make_pdf.py"
```

The figures, Markdown and PDF scripts are specific to the completed study.
They contain study-specific captions, counts and interpretation. Review these
before applying them to new data. The PDF uses Lato and Charis SIL under
`/usr/share/fonts/truetype` and writes `output/pdf/v6-realism-report.pdf`.
For other cohorts, use the general `dyadic-sim compare-realism` command.
