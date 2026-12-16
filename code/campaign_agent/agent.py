"""Tool-using planning agent with a cost-aware model ladder.

Each case starts on the cheapest model in ROUTES["agent"]. If the model cannot
produce a plan that passes the deterministic validator within the repair
budget, the case restarts on the next model up. Every turn is traced.
"""
from __future__ import annotations

import ast
import json
import operator
import os
import time
from pathlib import Path

import anthropic

from . import llm
from .config import ESCALATE_BELOW_SHARE, MAX_AGENT_TURNS, MAX_REPAIR_ROUNDS, MAX_SPEND_USD, ROUTES
from .data import Dataset
from .media import MediaInspector
from .metrics import build_dossier, pooled_metrics
from .prompts import system_prompt
from .validator import validate_plan

ARR = {"type": "array", "items": {"type": "object"}}
TOOLS = [
    {"name": "inspect_creative",
     "description": "Look at an ad's creative as viewers saw it. Returns the copy, CTA and a vision-model description "
                    "of the image, or a time-stamped timeline of the video (mm:ss from the start of the original video).",
     "input_schema": {"type": "object", "properties": {"ad_id": {"type": "string"}}, "required": ["ad_id"]}},
    {"name": "get_video_segments",
     "description": "Segment engagement for one video delivery, visible at the cutoff: start/end timestamps, playbacks "
                    "at start/end, retention and CTA clicks per 100 playbacks at segment start.",
     "input_schema": {"type": "object", "properties": {"delivery_id": {"type": "string"}}, "required": ["delivery_id"]}},
    {"name": "compute_metrics",
     "description": "Exact primary and secondary metrics for any set of delivery IDs pooled together "
                    "(spend / outcomes, numerator / denominator), using only reports visible at the cutoff.",
     "input_schema": {"type": "object", "properties": {"delivery_ids": {"type": "array", "items": {"type": "string"}}},
                      "required": ["delivery_ids"]}},
    {"name": "calculate",
     "description": "Evaluate an arithmetic expression exactly, e.g. '(22*14 - 130) / 130'. Supports + - * / ( ) and round().",
     "input_schema": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}},
    {"name": "submit_plan",
     "description": "Submit the final plan. It is validated; fix any errors and resubmit.",
     "input_schema": {"type": "object", "properties": {
         "allocations_json": ARR, "decision_metrics_json": ARR, "creative_recommendations_json": ARR,
         "comparisons_json": ARR, "evidence_refs_json": ARR, "rationale": {"type": "string"}},
         "required": ["allocations_json", "decision_metrics_json", "creative_recommendations_json",
                      "comparisons_json", "evidence_refs_json", "rationale"]}},
]

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Pow: operator.pow}


def safe_eval(expr: str) -> float:
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") in ("round", "min", "max", "abs"):
            return {"round": round, "min": min, "max": max, "abs": abs}[n.func.id](*[ev(a) for a in n.args])
        raise ValueError("unsupported expression")
    return ev(ast.parse(expr, mode="eval"))


class CampaignAgent:
    def __init__(self, ds: Dataset, media: MediaInspector, trace_dir: Path):
        self.ds = ds
        self.media = media
        self.trace_dir = Path(trace_dir)
        self.system = [{"type": "text", "text": system_prompt(ds.root)}]

    # ------------------------------------------------------------------ tools
    def _tool(self, name: str, args: dict, req: dict) -> str:
        ds, as_of = self.ds, req["as_of"]
        if name == "inspect_creative":
            ad = ds.ads.get(args.get("ad_id"))
            if not ad:
                return json.dumps({"error": "unknown ad_id"})
            out = {"ad_id": ad["ad_id"], "brand": ad["brand"], "source": ad["ad_source"], "copy": ad["ad_copy"],
                   "cta": ad["cta"], "media": ad["media_path"] or None}
            if ad["media_path"]:
                out["creative"] = self.media.describe(ad["media_path"], ad["ad_copy"])
            return json.dumps(out, ensure_ascii=False)
        if name == "get_video_segments":
            did = args.get("delivery_id")
            segs = ds.visible_segments(did, as_of)
            rows = []
            for s in segs:
                st = s["playbacks_at_start"]
                rows.append({"segment_report_id": s["segment_report_id"],
                             "window": f'{s["segment_start_ms"]/1000:.3f}s-{s["segment_end_ms"]/1000:.3f}s',
                             "start_ms": s["segment_start_ms"], "end_ms": s["segment_end_ms"],
                             "playbacks_at_start": st, "playbacks_at_end": s["playbacks_at_end"],
                             "retention_pct": round(100 * s["playbacks_at_end"] / st, 2) if st else None,
                             "cta_clicks": s["cta_clicks"],
                             "cta_clicks_per_100_starts": round(100 * s["cta_clicks"] / st, 2)
                             if st and s["cta_clicks"] is not None else None,
                             "reported_on": s["reported_on"]})
            d = ds.deliveries.get(did)
            return json.dumps({"delivery_id": did, "ad_id": d and d["ad_id"],
                               "media": d and ds.ads[d["ad_id"]]["media_path"], "segments": rows})
        if name == "compute_metrics":
            dids = [d for d in args.get("delivery_ids", []) if d in ds.deliveries
                    and ds.deliveries[d]["delivery_date"] <= as_of]
            if not dids:
                return json.dumps({"error": "no visible deliveries"})
            return json.dumps({"delivery_ids": dids, **pooled_metrics(ds, dids, req)})
        if name == "calculate":
            try:
                return json.dumps({"result": round(safe_eval(str(args.get("expression", ""))), 6)})
            except Exception as e:  # noqa: BLE001
                return json.dumps({"error": str(e)})
        return json.dumps({"error": f"unknown tool {name}"})

    # ------------------------------------------------------------------- loop
    def _attempt(self, model: str, req: dict, dossier: dict, trace: dict, prior: list[str]) -> dict | None:
        intro = ("Plan this request. Case dossier (JSON, cut off at as_of):\n"
                 + json.dumps(dossier, ensure_ascii=False, separators=(",", ":")))
        if prior:
            intro += "\n\nA previous attempt failed validation with: " + "; ".join(prior[:8])
        messages = [{"role": "user", "content": intro}]
        repairs, last_warn = 0, None
        for turn in range(MAX_AGENT_TURNS):
            try:
                resp = llm.call(model, "agent", system=self.system, messages=messages, tools=TOOLS)
            except anthropic.BadRequestError as e:
                trace["steps"].append({"model": model, "error": f"bad request: {e.message}"[:500]})
                return None
            step = {"model": model, "turn": turn, "stop_reason": resp.stop_reason,
                    "usage": {"in": resp.usage.input_tokens, "out": resp.usage.output_tokens,
                              "cache_read": resp.usage.cache_read_input_tokens or 0,
                              "cache_write": resp.usage.cache_creation_input_tokens or 0}, "calls": []}
            trace["steps"].append(step)
            if resp.stop_reason in ("refusal", "max_tokens"):
                return None
            messages.append({"role": "assistant", "content": resp.content})
            uses = [b for b in resp.content if b.type == "tool_use"]
            if not uses:
                messages.append({"role": "user", "content": "Call submit_plan with the final plan."})
                continue
            results = []
            for b in uses:
                if b.name == "submit_plan":
                    plan = dict(b.input)
                    errs, warns = validate_plan(self.ds, req, plan)
                    step["calls"].append({"tool": "submit_plan", "errors": errs, "warnings": warns})
                    if not errs and (not warns or warns == last_warn):
                        trace["final_validation"] = {"errors": errs, "warnings": warns}
                        return plan
                    if errs:
                        repairs += 1
                        if repairs > MAX_REPAIR_ROUNDS:
                            prior[:] = errs
                            return None
                    last_warn = warns
                    results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": bool(errs),
                                    "content": json.dumps({"errors": errs, "warnings": warns,
                                                           "instruction": "Fix errors and resubmit. For warnings, fix "
                                                           "them or resubmit the same plan if they do not apply."})})
                else:
                    out = self._tool(b.name, dict(b.input), req)
                    step["calls"].append({"tool": b.name, "input": dict(b.input), "result": out[:1500]})
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": out})
            messages.append({"role": "user", "content": results})
        return None

    def run(self, req: dict) -> tuple[dict, dict]:
        t0 = time.time()
        dossier = build_dossier(self.ds, req)
        trace = {"case_id": req["case_id"], "request": req, "steps": [], "models_tried": []}
        prior: list[str] = []
        plan = None
        for i, model in enumerate(ROUTES["agent"]):
            if i > 0 and MAX_SPEND_USD and llm.USAGE.total_cost() >= ESCALATE_BELOW_SHARE * MAX_SPEND_USD:
                trace["steps"].append({"model": model, "error": "escalation skipped: near spend cap"})
                break
            trace["models_tried"].append(model)
            try:
                plan = self._attempt(model, req, dossier, trace, prior)
            except llm.BudgetExceeded as e:
                trace["steps"].append({"model": model, "error": str(e)})
                break
            if plan is not None:
                trace["model_used"] = "offline-stub" if os.environ.get("OFFLINE") == "1" else model
                break
        if plan is None:  # last resort so every case still gets a valid, conservative row
            sug = dossier["allocation_suggestion"]
            plan = {"allocations_json": sug["allocations"], "decision_metrics_json": [],
                    "creative_recommendations_json": [], "comparisons_json": [], "evidence_refs_json":
                    [{"source_id": req["case_id"], "detail": "request budget and secondary limit"}],
                    "rationale": "Fallback plan: funded only confirmed options within the secondary limit and caps."}
            trace["model_used"] = "fallback_baseline"
        trace["plan"] = plan
        trace["seconds"] = round(time.time() - t0, 1)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        (self.trace_dir / f"{req['case_id']}.json").write_text(
            json.dumps(trace, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        return plan, trace
