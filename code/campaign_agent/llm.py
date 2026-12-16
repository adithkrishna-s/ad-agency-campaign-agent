"""Thin Anthropic client wrapper: one place for model calls and token/cost accounting."""
from __future__ import annotations

import json
import os
import threading
from collections import defaultdict
from pathlib import Path

import anthropic

from .config import EFFORT, MAX_SPEND_USD, PRICES


class Usage:
    def __init__(self):
        self.lock = threading.Lock()
        self.by_model = defaultdict(lambda: defaultdict(int))
        self.by_task = defaultdict(lambda: defaultdict(int))

    def add(self, model: str, task: str, u) -> None:
        vals = {
            "calls": 1,
            "input_tokens": getattr(u, "input_tokens", 0) or 0,
            "output_tokens": getattr(u, "output_tokens", 0) or 0,
            "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
            "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
        }
        with self.lock:
            for k, v in vals.items():
                self.by_model[model][k] += v
                self.by_task[f"{task}:{model}"][k] += v

    @staticmethod
    def cost(model: str, c: dict) -> float:
        pi, po, pw, pr = PRICES.get(model, (0, 0, 0, 0))
        return (c["input_tokens"] * pi + c["output_tokens"] * po +
                c["cache_creation_input_tokens"] * pw + c["cache_read_input_tokens"] * pr) / 1e6

    def total_cost(self) -> float:
        with self.lock:
            return sum(self.cost(m, c) for m, c in self.by_model.items())

    def snapshot(self) -> dict:
        with self.lock:
            return {"by_model": {m: dict(c) for m, c in self.by_model.items()},
                    "by_task": {t: dict(c) for t, c in self.by_task.items()}}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.snapshot(), indent=2), encoding="utf-8")


class BudgetExceeded(RuntimeError):
    pass


USAGE = Usage()
_client = None


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(max_retries=4)
    return _client


def call(model: str, task: str, *, system, messages, tools=None, max_tokens=16000):
    if os.environ.get("OFFLINE") == "1":  # pipeline test only, no API calls
        from .offline import fake_call
        return fake_call(model, task, system=system, messages=messages, tools=tools, max_tokens=max_tokens)
    if MAX_SPEND_USD and USAGE.total_cost() >= MAX_SPEND_USD:
        raise BudgetExceeded(f"spend cap ${MAX_SPEND_USD} reached")
    kwargs = dict(model=model, max_tokens=max_tokens, system=system, messages=messages,
                  output_config={"effort": EFFORT.get(task, "medium")},
                  cache_control={"type": "ephemeral"})
    if tools:
        kwargs["tools"] = tools
    resp = client().messages.create(**kwargs)
    USAGE.add(model, task, resp.usage)
    return resp
