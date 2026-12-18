"""One SAIA call at a time, using the pilot Qwen settings and server quotas."""

import json
import os
import random
import time
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx

from dyadic_sim.generation.agents.base_agent import AgentResponse
from dyadic_sim.generation.utterance import clean_utterance

MODEL = "qwen3.5-397b-a17b"
STATE = Path("quota.json")


def when(t):
    return datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds")


def log(*msg):
    print(when(time.time()), *msg, flush=True)


def retry_after(h):
    value = h.get("retry-after", "0")
    try:
        return max(0, float(value))
    except ValueError:
        try:
            return max(0, parsedate_to_datetime(value).timestamp() - time.time())
        except (ValueError, TypeError, OverflowError, OSError):
            return 60


def limits(h):
    return {
        period: {
            k: int(h[f"x-ratelimit-{k}-requests-{period}"])
            for k in ("limit", "remaining", "reset")
            if h.get(f"x-ratelimit-{k}-requests-{period}", "").isdigit()
        }
        for period in ("10s", "hour", "day")
    }


def wait_seconds(h, code, failures, demand):
    quotas = limits(h)
    gap = [10, 16, 35, 90][min(3, max(0, demand))]
    for period, default in [("10s", 10), ("hour", 3600), ("day", 86400)]:
        q = quotas[period]
        if q.get("limit", 0) > 0:
            gap = max(gap, default / q["limit"] * 1.03 if period != "day" else 0)
        if q.get("remaining", 999) <= 0:
            gap = max(gap, q.get("reset", default) + 10)
    if code == 429:
        gap = max(gap, 60 * 2 ** min(5, failures))
    elif code != 200:
        gap = max(gap, min(900, 15 * 2 ** min(6, failures)))
    return max(gap, retry_after(h)) + random.uniform(1, 3)


class Saia:
    def __init__(self):
        self.path = Path(os.environ["SAIA_KEY_PATH"])
        key = self.path.read_text().strip()
        assert key and self.path.stat().st_mode & 0o077 == 0
        self.client = httpx.Client(
            base_url="https://chat-ai.academiccloud.de/v1/",
            headers={"Authorization": "Bearer " + key},
            timeout=180,
            trust_env=False,
        )
        self.next = json.loads(STATE.read_text())["resume_at"] if STATE.exists() else 0
        self.last_check = 0
        self.demand = 0

    def pause(self, response, reason, code, failures):
        h = response.headers if response is not None else {}
        seconds = wait_seconds(h, code, failures, self.demand)
        self.next = time.time() + seconds
        obj = {
            "checked": when(time.time()),
            "status": code,
            "demand": self.demand,
            "reason": reason,
            "limits": limits(h),
            "resume_at": self.next,
            "resume_local": when(self.next),
        }
        tmp = STATE.with_suffix(".partial")
        tmp.write_text(json.dumps(obj, indent=2) + "\n")
        tmp.replace(STATE)
        log(
            reason,
            "http",
            code,
            "demand",
            self.demand,
            "remaining",
            [(p, q["remaining"]) for p, q in obj["limits"].items() if "remaining" in q],
            "next",
            when(self.next),
        )

    def complete(self, system_prompt, messages, max_tokens=300, temperature=0.7):
        payload = {
            "model": MODEL,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "system", "content": system_prompt}]
            + [{"role": m.role, "content": m.content} for m in messages],
            "chat_template_kwargs": {"enable_thinking": False},
        }
        failures = 0
        while True:
            while self.next > time.time():
                time.sleep(
                    min(60, self.next - time.time())
                    if self.next - time.time() > 0.01
                    else 0.02
                )
            try:
                if time.time() - self.last_check > 120:
                    r = self.client.get("models")
                    r.raise_for_status()
                    m = next((x for x in r.json()["data"] if x["id"] == MODEL), {})
                    self.demand = int(m.get("demand") or 0)
                    if m.get("status") != "ready" or self.demand >= 3:
                        self.pause(r, "capacity wait", 503, failures)
                        failures += 1
                        continue
                    self.last_check = time.time()
                r = self.client.post("chat/completions", json=payload)
                r.raise_for_status()
                data = r.json()
                if data["model"] != MODEL:
                    raise RuntimeError("Unexpected SAIA model identity")
                choice = data["choices"][0]
                text = choice["message"].get("content") or ""
                usage = data["usage"]
                spoken = usage["completion_tokens"] - (
                    (usage.get("completion_tokens_details") or {}).get(
                        "reasoning_tokens"
                    )
                    or 0
                )
                if (
                    choice["finish_reason"] == "stop"
                    and clean_utterance(text.strip()).strip()
                    and spoken <= max_tokens
                ):
                    self.pause(r, "accepted", 200, 0)
                    return AgentResponse(
                        text, MODEL, usage["prompt_tokens"], spoken, "openai"
                    )
                self.pause(r, "incomplete output", 200, failures)
                if failures >= 6:
                    raise RuntimeError("Repeatedly incomplete SAIA output")
            except httpx.HTTPStatusError as err:
                code = err.response.status_code
                if code not in (408, 409, 425, 429) and code < 500:
                    log("Stopped: SAIA status", code)
                    raise SystemExit(78) from None
                self.pause(err.response, "backoff", code, failures)
                self.last_check = 0
            except (httpx.RequestError, ValueError, KeyError, IndexError) as err:
                self.pause(None, type(err).__name__, 503, failures)
                self.last_check = 0
            failures += 1

    def finish(self):
        self.client.close()
        if os.environ.get("SAIA_TEMPORARY_KEY") == "1":
            self.path.unlink(missing_ok=True)
