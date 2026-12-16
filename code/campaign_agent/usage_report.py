"""Token usage and cost report.

Agent tokens are summed from the per-case traces of the cases in the output, so a
resumed run still reports the full set of calls that produced output.csv. Media
description calls (shared across cases, cached once per file) come from the
media cache's own usage log.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .config import PRICES
from .llm import Usage


def _fmt(n: float) -> str:
    return f"{n:,.0f}"


def write_usage_report(path: Path, snapshot: dict, n_requests: int, traces: dict, run: str,
                       seconds: float, resumed: int = 0, media_usage: dict | None = None) -> None:
    agent = defaultdict(lambda: defaultdict(int))
    for t in traces.values():
        for s in t.get("steps", []):
            u = s.get("usage")
            if not u:
                continue
            a = agent[s["model"]]
            a["calls"] += 1
            a["input_tokens"] += u.get("in", 0)
            a["output_tokens"] += u.get("out", 0)
            a["cache_read_input_tokens"] += u.get("cache_read", 0)
            a["cache_creation_input_tokens"] += u.get("cache_write", 0)
    rows = [("agent", m, dict(c)) for m, c in agent.items()]
    for task_model, c in snapshot.get("by_task", {}).items():
        task, model = task_model.split(":", 1)
        if task not in ("agent", "media"):
            rows.append((task, model, c))
    for model, c in (media_usage or {}).items():
        rows.append(("media (one call per creative, cached)", model, c))

    n_cases = len(traces)
    tot = defaultdict(float)
    lines = [f"# Token usage and cost — run `{run}`", "",
             f"- Requests in output: **{n_cases}** (run fresh this time: {n_requests}, reused from traces: {resumed})",
             f"- Wall time this run: {seconds/60:.1f} min",
             "- Providers: Anthropic (Claude API). Prices: USD per 1M tokens — "
             + "; ".join(f"`{m}` in ${p[0]} / out ${p[1]} / cache write ${p[2]} / cache read ${p[3]}" for m, p in PRICES.items()),
             "- Routing: each task starts on the cheapest capable model and escalates only on validator failure.", "",
             "| Task | Model | Calls | Input | Cache write | Cache read | Output | Total tokens | Est. cost (USD) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    by_model = defaultdict(lambda: defaultdict(float))
    for task, model, c in sorted(rows):
        c = defaultdict(int, c)
        total = c["input_tokens"] + c["output_tokens"] + c["cache_read_input_tokens"] + c["cache_creation_input_tokens"]
        cost = Usage.cost(model, c)
        lines.append(f"| {task} | `{model}` | {c['calls']} | {_fmt(c['input_tokens'])} | {_fmt(c['cache_creation_input_tokens'])} | "
                     f"{_fmt(c['cache_read_input_tokens'])} | {_fmt(c['output_tokens'])} | {_fmt(total)} | {cost:.4f} |")
        for k in ("calls", "input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            tot[k] += c[k]
            by_model[model][k] += c[k]
        tot["total"] += total
        tot["cost"] += cost
        by_model[model]["total"] += total
        by_model[model]["cost"] += cost
    lines += ["", "## Per model", "", "| Model | Calls | Total tokens | Est. cost (USD) |", "|---|---:|---:|---:|"]
    for m, c in sorted(by_model.items()):
        lines.append(f"| `{m}` | {int(c['calls'])} | {_fmt(c['total'])} | {c['cost']:.4f} |")
    used = defaultdict(int)
    for t in traces.values():
        used[t.get("model_used", "?")] += 1
    per = max(n_cases, 1)
    lines += ["", "## Totals", "",
              f"- Model calls: **{int(tot['calls'])}**",
              f"- Input tokens (uncached): {_fmt(tot['input_tokens'])}; cache write: {_fmt(tot['cache_creation_input_tokens'])}; "
              f"cache read: {_fmt(tot['cache_read_input_tokens'])}; output: {_fmt(tot['output_tokens'])}",
              f"- Total tokens: **{_fmt(tot['total'])}**; average per request: **{_fmt(tot['total']/per)}**",
              f"- Estimated total cost: **${tot['cost']:.4f}**; estimated cost per request: **${tot['cost']/per:.5f}**",
              "", "## Final model per case (escalation ladder outcome)", ""]
    lines += [f"- `{m}`: {n}" for m, n in sorted(used.items())]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (path.with_suffix(".json")).write_text(json.dumps({"totals": tot, "by_model": by_model}, default=float, indent=1),
                                           encoding="utf-8")
