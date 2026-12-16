"""Offline stand-in model for pipeline tests (OFFLINE=1). Makes no API calls.

It plays the agent's side of the tool loop mechanically: one round of tool
calls, then submit_plan with the baseline allocation and the calculator's
metrics. It exercises the loop, validator, traces, CSV writer and evaluator.
It is NOT the solution: its answers are the deterministic baseline.
"""
from __future__ import annotations

import json
import types

ZERO = types.SimpleNamespace(input_tokens=0, output_tokens=0, cache_read_input_tokens=0,
                             cache_creation_input_tokens=0)


def _block(i, name, inp):
    return types.SimpleNamespace(type="tool_use", id=f"offline_{i}", name=name, input=inp)


def _dossier(messages) -> dict:
    text = messages[0]["content"]
    return json.loads(text[text.index("{"): text.rindex("}") + 1].split("\n\nA previous attempt")[0])


def _plan(d: dict) -> dict:
    req = d["request"]
    sug = d["allocation_suggestion"]
    metrics, refs = [], [{"source_id": req["case_id"], "detail": f"${req['budget_usd']} budget; "
                          f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%"}]
    for s in d["scopes"]:
        refs.append({"source_id": s["scope_id"], "detail": f"{s['region']} cap ${s['max_spend_usd']}, eligible={s['eligible']}"})
        for m in s["per_ad_metrics"]:
            metrics.append({"ad_variant_id": m["ad_id"], "scope": {"scope_id": s["scope_id"]},
                            "primary": {k: m["primary"][k] for k in ("name", "value", "unit", "status")},
                            "secondary": {k: m["secondary"][k] for k in
                                          ("name", "value", "unit", "status", "operator", "limit", "meets_limit")}})
            for rid in m["outcome_report_ids"] + m["secondary_report_ids"]:
                refs.append({"source_id": rid, "detail": f"{m['ad_id']} in {s['scope_id']}"})
            if m["ad_limit"]:
                refs.append({"source_id": m["ad_limit"]["limit_id"], "detail": f"{m['ad_id']} capped at ${m['ad_limit']['max_spend_usd']}"})
    comps = [{"status": "analyzed", "comparison_id": a["comparison_id"], "arms": [x["arm_id"] for x in a["arms"]],
              "varied": ["see changed_element"], "held_fixed": ["see held_fixed"],
              "finding": "Offline stub: comparison listed, not analysed."} for a in d["ab_tests"]]
    return {"allocations_json": sug["allocations"], "decision_metrics_json": metrics,
            "creative_recommendations_json": [], "comparisons_json": comps, "evidence_refs_json": refs,
            "rationale": "Offline stub plan (baseline allocation); not produced by an LLM."}


def fake_call(model, task, *, system, messages, tools=None, max_tokens=16000):
    if task == "media":
        return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text='{"offline": true}')],
                                     stop_reason="end_turn", usage=ZERO)
    d = _dossier(messages)
    n_assistant = sum(1 for m in messages if m["role"] == "assistant")
    if n_assistant == 0:
        calls = [_block(0, "calculate", {"expression": f"{d['request']['budget_usd'] or 0} * 1"})]
        if d["video_deliveries_with_segments"]:
            calls.append(_block(1, "get_video_segments", {"delivery_id": d["video_deliveries_with_segments"][0]}))
        for s in d["scopes"][:1]:
            for m in s["per_ad_metrics"][:1]:
                calls.append(_block(2, "compute_metrics", {"delivery_ids": m["delivery_ids"]}))
        content = calls
    else:
        content = [_block(10 + n_assistant, "submit_plan", _plan(d))]
    return types.SimpleNamespace(content=content, stop_reason="tool_use", usage=ZERO)
