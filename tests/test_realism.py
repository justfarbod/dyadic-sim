"""Small, offline checks for the automatic comparison."""

import json
import re

import pytest

from dyadic_sim.analysis import realism, realism_judge, realism_sources
from dyadic_sim.cli import compare_realism


def make_session(base, name, external=False, n=2):
    session = base / name
    session.mkdir(parents=True)
    metadata = {"session_id": name}
    if external:
        metadata.update(source_kind="external", source_dataset=base.name)
        rows = [
            {"speaker": speaker, speaker + "_text": text}
            for speaker, text in [
                ("therapist", "hello"),
                ("patient", "one"),
                ("patient", "two"),
                ("therapist", "three"),
                ("patient", "four"),
                ("therapist", "five"),
            ]
        ]
    else:
        metadata["initial_patient_prompt"] = "hello"
        rows = [
            {"patient_text": "one two", "therapist_text": "three"},
            {"patient_text": "four", "therapist_text": "five"},
        ][:n]
    metadata["turn_count"] = len(rows)
    (session / "metadata.json").write_text(json.dumps(metadata))
    (session / "transcript.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    return session


def test_window_merges_consecutive_speech_and_keeps_reply(tmp_path):
    native = make_session(tmp_path, "native")
    external = make_session(tmp_path / "annomi", "sample", True)
    expected = [("therapist", "hello"), ("patient", "one two"), ("therapist", "three")]
    assert realism.window(native, realism.LOCAL, 1) == expected
    assert realism.window(external, "annomi", 1) == expected
    assert realism.window(native, realism.LOCAL, 2) == realism.window(
        external, "annomi", 2
    )
    assert not realism.window(native, realism.LOCAL, 3)
    with pytest.raises(ValueError, match="Wrong source"):
        realism.window(external, "magnet", 1)


def test_sampling_and_incomplete_import(tmp_path):
    for i in range(10):
        make_session(tmp_path, str(i))

    def order(seed):
        return [sid for sid, _ in realism.corpus(tmp_path, realism.LOCAL, 2, seed)]

    assert order(42) == order(42) != order(43)
    (tmp_path / "import_summary.json").write_text(
        '{"source_dataset":"cactus","sessions_imported":11}'
    )
    with pytest.raises(ValueError, match="Incomplete"):
        list(realism.corpus(tmp_path, "cactus", 2, 42))


def test_measure(monkeypatch):
    nltk = pytest.importorskip("nltk")
    pytest.importorskip("lexicalrichness")
    monkeypatch.setattr(nltk, "sent_tokenize", lambda t: t.split(". "))
    patterns = {"first": [re.compile(r"\bI\b")]}
    rows = [
        realism.measure(
            [("patient", "I go. I walk"), ("therapist", "Do you?"), ("patient", "Yes")],
            patterns,
        )
    ]
    result, scores = realism.summarize("sample", rows, patterns, 2)
    assert result["words_per_message"] == 2.5
    assert result["words_per_sentence"] == 1.5
    assert result["first_pct_messages"] == 50
    assert rows[0]["first_count"] == 2
    assert result["patient_word_share_pct"] == pytest.approx(500 / 7)
    assert result["median_mtld"] is None and not scores
    assert realism.mtld("word " * 99) is None
    assert realism.mtld("word " * 100) == 2
    assert realism.compare(result, result, [], [])["mtld_wasserstein"] is None
    assert realism.compare(result, result, [3, 5], [2, 4])["mtld_wasserstein"] == 1
    assert realism.length_similarity(result, result) == 100
    assert realism.length_similarity(result, dict(result, words_per_message=5)) == 75


@pytest.mark.parametrize(
    "key,content",
    [
        ("flow", '{"score":true,"justification":"unexpected"}'),
        ("authenticity", '{"score":5,"justification":"unexpected"}'),
        ("flow", '{"score":2}'),
        ("ptc", "Unclear"),
        ("valence", "P"),
    ],
)
def test_bad_ratings(key, content):
    with pytest.raises(ValueError):
        realism_judge.parse(key, content)


def test_bad_resource(tmp_path):
    (tmp_path / realism_sources.SOURCES["flow"][1]).write_text("corrupt")
    with pytest.raises(ValueError, match="checksum"):
        realism_sources.resource(tmp_path, "flow")


def test_local_cache_and_turn_distributions(tmp_path, monkeypatch):
    templates = {k: [("user", k + " {conversation}")] for k in ("flow", "authenticity")}
    templates.update(
        {k: [("user", k + " {history} {current_message}")] for k in ("ptc", "valence")}
    )
    calls = []

    def fake(route, body):
        calls.append(body)
        key = body["messages"][0]["content"].split()[0]
        msg = {"ptc": "P", "valence": "negative"}.get(
            key, '{"score":2,"justification":"ok"}'
        )
        return {"message": {"content": msg}, "prompt_eval_count": 30}

    monkeypatch.setattr(realism_judge, "api", fake)
    args = ([("patient", "private line")], templates, "judge", "digest", tmp_path)
    rating = realism_judge.rate(*args)
    assert realism_judge.rate(*args) == rating
    assert len(calls) == 4
    assert all("private" not in p.read_text() for p in tmp_path.iterdir())
    stats, progression = realism_judge.summarize_ratings("A", [rating], 1)
    assert stats["flow"] == 2 and progression[0]["negative"] == 1
    assert (
        realism_judge.progression_distance(progression, progression)[
            "ptc_mean_js_distance"
        ]
        == 0
    )


def test_cli(tmp_path, monkeypatch):
    nltk = pytest.importorskip("nltk")
    pytest.importorskip("lexicalrichness")
    monkeypatch.setattr(nltk, "sent_tokenize", lambda t: [t])
    monkeypatch.setattr(compare_realism, "markers", lambda _: {})
    make_session(tmp_path / "local", "a")
    make_session(tmp_path / "local", "b", n=1)
    for dataset in realism.DATASETS:
        root = tmp_path / dataset
        make_session(root, "x", True)
        (root / "import_summary.json").write_text(
            json.dumps({"source_dataset": dataset, "sessions_imported": 1})
        )
    out = tmp_path / "results"
    compare_realism.main(
        [
            "--turns",
            "2",
            "--sessions-dir",
            str(tmp_path / "local"),
            "--external-dir",
            str(tmp_path),
            "--output-dir",
            str(out),
        ]
    )
    report = json.loads((out / "report.json").read_text())
    assert len(report["comparison"]) == 4 and len(report["exclusions"]) == 1
    assert all(c["length_similarity"] == 100 for c in report["comparison"])
    assert not (out / "ratings.jsonl").exists()


def test_unlisted_label_retries_with_closed_vocabulary(tmp_path, monkeypatch):
    def fake(route, body):
        response = '"positive"' if "format" in body else "mixed"
        return {"message": {"content": response}, "prompt_eval_count": 8}

    monkeypatch.setattr(realism_judge, "api", fake)
    monkeypatch.setattr(realism_judge, "requests_for", lambda *_: [("valence", [])])
    result = realism_judge.rate([], {}, "model", "digest", tmp_path)
    assert result["valence"] == ["positive"]
