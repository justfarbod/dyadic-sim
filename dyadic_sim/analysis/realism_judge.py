"""Local Ollama execution of the published Therapy-Eval and PSI-Bench prompts."""

import hashlib
import json
from urllib.request import ProxyHandler, Request, build_opener

LABELS = {"ptc": ("P", "T", "C", "F"), "valence": ("negative", "neutral", "positive")}
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192}
_LOCAL = build_opener(ProxyHandler({}))


def api(route, payload=None):
    req = Request(
        "http://127.0.0.1:11434/api/" + route,
        data=json.dumps(payload).encode() if payload else None,
        headers={"Content-Type": "application/json"},
    )
    with _LOCAL.open(req, timeout=180) as response:
        return json.load(response)


def resolve(model):
    for entry in api("tags")["models"]:
        if entry["name"] == model:
            return entry["digest"]
    raise ValueError(f"Local model unavailable: {model}")


def requests_for(messages, templates):
    names = {"patient": "Client", "therapist": "Counselor"}
    text = "\n".join(f"{names[role]}: {line}" for role, line in messages)
    for key in ("flow", "authenticity"):
        yield (
            key,
            [
                {
                    "role": "user",
                    "content": templates[key][0][1].format(conversation=text),
                }
            ],
        )
    for key in LABELS:
        history = []
        for role, line in messages:
            if role == "patient":
                # Follow the public CLI defaults. Valence stops at the first four
                # history messages; single-turn PTC uses the last four.
                context = (
                    history[:4]
                    if key == "valence"
                    else history[-4:] or ["(No previous history)"]
                )
                yield (
                    key,
                    [
                        {
                            "role": r,
                            "content": t.format(
                                history="\n".join(context), current_message=line
                            ),
                        }
                        for r, t in templates[key]
                    ],
                )
            history.append(f"{role.upper()}: {line}")


def parse(key, content):
    if key in LABELS:
        value = content.strip()
        if value in LABELS[key]:
            return value
    else:
        obj = json.loads(content)
        if (
            isinstance(obj, dict)
            and type(obj.get("score")) is int
            and 0 <= obj["score"] <= 4
            and isinstance(obj.get("justification"), str)
            and obj["justification"].strip()
        ):
            return obj["score"]
    raise ValueError(f"Invalid model output for {key}")


def rate(messages, templates, model, digest, cache):
    result = {key: [] for key in LABELS}
    cache.mkdir(parents=True, exist_ok=True)
    for key, chat in requests_for(messages, templates):
        body = {
            "model": model,
            "messages": chat,
            "stream": False,
            "options": {**OPTIONS, "num_predict": 8 if key in LABELS else 256},
        }
        if key not in LABELS:
            body["format"] = "json"
        uid = hashlib.sha256(
            json.dumps([digest, body], sort_keys=True).encode()
        ).hexdigest()
        dest = cache / uid
        if dest.exists():
            value = json.loads(dest.read_bytes())
        else:
            reply = api("chat", body)
            if (
                reply.get("done_reason") == "length"
                or reply["prompt_eval_count"] >= OPTIONS["num_ctx"] - 256
            ):
                raise ValueError(f"Context or generation limit for {key}")
            try:
                value = parse(key, reply["message"]["content"])
            except ValueError:
                if key not in LABELS:
                    raise
                # Retry an out-of-vocabulary label with constrained decoding.
                # Do not silently map an invalid response to neutral or filler.
                schema = {"type": "string", "enum": list(LABELS[key])}
                retry = api("chat", {**body, "format": schema})
                value = parse(key, json.loads(retry["message"]["content"]))
            dest.write_text(json.dumps(value))
        if key in LABELS:
            result[key].append(value)
        else:
            result[key] = value
    return result


def summarize_ratings(dataset, ratings, turns):
    from statistics import mean

    summary = {"rated": len(ratings)}
    if not ratings:
        return summary, []
    for key in ("flow", "authenticity"):
        summary[key] = mean(row[key] for row in ratings)
        for score in range(5):
            summary[f"{key}_{score}_n"] = sum(row[key] == score for row in ratings)
    progression = []
    for i in range(turns):
        record = {"dataset": dataset, "turn": i + 1}
        for key, labels in LABELS.items():
            for label in labels:
                record[label] = mean(row[key][i] == label for row in ratings)
        progression.append(record)
    return summary, progression


def progression_distance(left, right):
    from statistics import mean

    from scipy.spatial.distance import jensenshannon

    # As in PSI-Bench js_divergence.py, SciPy returns distance (sqrt JSD).
    return {
        f"{key}_mean_js_distance": float(
            mean(
                jensenshannon(
                    [a[label] for label in labels], [b[label] for label in labels]
                )
                for a, b in zip(left, right, strict=True)
            )
        )
        for key, labels in LABELS.items()
    }
