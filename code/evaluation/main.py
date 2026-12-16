"""Evaluator for the campaign agent.

For every case in an output CSV it reviews the run from evidence retrieval to
the recommendation, in three layers:
  1. Deterministic checks: CSV contract, the plan validator (budget, caps,
     eligibility, secondary limit, cutoff, record IDs), metric consistency, and
     trace-based evidence checks (which tools the agent used, what it cited).
  2. LLM judge (cheapest tier, Batch API at 50% price): evidence / reasoning /
     decision rubric with a short reason.
  3. Gold comparison, only for requests that have a worked answer
     (sample_output.csv): allocation match and unallocated budget match.

Usage:
    python code/evaluation/main.py                                  # scored run, writes evaluation.md
    python code/evaluation/main.py --requests sample_marketing_requests.csv \
        --output code/runs/sample_output.csv --gold dataset/sample_output.csv --md code/evaluation/evaluation_sample.md
    add --no-judge to skip the LLM layer.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))

from campaign_agent import llm  # noqa: E402
from campaign_agent.config import PRICES, ROUTES  # noqa: E402
from campaign_agent.data import Dataset  # noqa: E402
from campaign_agent.metrics import build_dossier  # noqa: E402
from campaign_agent.validator import HEADER, JSON_COLS, validate_plan  # noqa: E402

JUDGE_SYSTEM = """You review a media-buying plan produced by an AI agent for one client request. You get the request, the facts visible at the cutoff (per ad and scope metrics, caps, completed comparisons) and the plan.
Judge three things:
- evidence: did it use the right scope records and only evidence available at the cutoff, citing them?
- reasoning: are metrics computed from the right records, do creative claims follow from the evidence, and does any proposed test answer the question (with cost/timing when the request gives them)?
Agency conventions (do not penalise these): a scope's max_spend_usd and ad limits are the room for this new booking (past delivered spend does not use them up); filling that room with a confirmed, limit-passing option is supported by its past results; what-if checks the question asks for are analysis, not booking gates, unless the question says so; descriptive words naming the booking ("the pickup ad") do not filter creatives by theme, so the best eligible option on the primary metric is the right pick unless an explicit rule excludes it; record IDs listed in visible_record_ids, the ads' copy, and video-segment / creative findings from the agent's tools are legitimate evidence.
- decision: does the plan follow the objective and respect eligibility, budget and the secondary limit, leaving unsupported spend unallocated, and does it answer what the question asked?
Return only JSON: {"evidence":"pass|fail","reasoning":"pass|fail","decision":"pass|fail","verdict":"PASS|WARN|FAIL","reason":"one or two sentences"}"""


def load_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def facts_for_judge(dossier: dict, ds: Dataset | None = None) -> dict:
    keep = []
    for s in dossier["scopes"]:
        keep.append({"scope_id": s["scope_id"], "region": s["region"], "eligible": s["eligible"],
                     "max_spend_usd": s["max_spend_usd"],
                     "per_ad": [{"ad_id": m["ad_id"], "spend": m["spend_usd"], "outcomes": m["outcomes"],
                                 "primary": m["primary"], "secondary": m["secondary"], "ad_limit": m["ad_limit"],
                                 "pending_until": m["pending_until"]} for m in s["per_ad_metrics"]]})
    ids = set()
    for s in dossier["scopes"]:
        ids.add(s["scope_id"])
        for d in s["deliveries"]:
            ids.add(d["delivery_id"])
            ids |= {o["report_id"] for o in d["outcome_reports"] if o.get("report_id")}
            if d["secondary"].get("report_id"):
                ids.add(d["secondary"]["report_id"])
        for m in s["per_ad_metrics"]:
            if m["ad_limit"]:
                ids.add(m["ad_limit"]["limit_id"])
        ids |= {l["limit_id"] for l in s["limits_for_undelivered_ads"]}
    ids |= {p["delivery_id"] for p in dossier["peer_deliveries"]}
    ids |= {a["comparison_id"] for a in dossier["ab_tests"]} | {x["arm_id"] for a in dossier["ab_tests"] for x in a["arms"]}
    ids |= {a["ad_id"] for a in dossier["campaign_ads"]}
    if ds is not None:
        for did in dossier["video_deliveries_with_segments"]:
            ids |= {g["segment_report_id"] for g in ds.visible_segments(did, dossier["request"]["as_of"])}
    return {"request": dossier["request"], "brief": dossier["brief"], "scopes": keep,
            "campaign_ads": [{"ad_id": a["ad_id"], "source": a["source"], "cta": a["cta"],
                              "copy": (a["copy"] or "")[:400], "media_type": a["media_type"]} for a in dossier["campaign_ads"]],
            "visible_record_ids": sorted(ids),
            "note": "Video segment and creative details come from tools the agent called; see the trace summary.",
            "ab_tests": [{"comparison_id": a["comparison_id"], "arms": [(x["arm_id"], x["delivery_id"], x["ad_id"])
                                                                         for x in a["arms"]]} for a in dossier["ab_tests"]],
            "baseline_allocation": dossier["allocation_suggestion"]}


def deterministic_review(ds: Dataset, req: dict, row: dict, trace: dict | None, dossier: dict) -> dict:
    issues, notes = [], []
    try:
        plan = {c: json.loads(row[c]) for c in JSON_COLS}
    except Exception as e:  # noqa: BLE001
        return {"errors": [f"JSON parse error: {e}"], "warnings": [], "notes": [], "plan": None}
    plan["rationale"] = row["rationale"]
    errs, warns = validate_plan(ds, req, plan)
    total = sum(float(a.get("allocation_usd") or 0) for a in plan["allocations_json"])
    if abs(float(req["budget_usd"] or 0) - total - float(row["unallocated_budget_usd"] or 0)) > 0.01:
        errs.append("unallocated_budget_usd != budget - allocations")
    q = req["question"].lower()
    tools = [c["tool"] for s in (trace or {}).get("steps", []) for c in s.get("calls", [])]
    if trace:
        notes.append(f"model={trace.get('model_used')}; tools={','.join(sorted(set(tools))) or 'none'}")
        if trace.get("model_used") == "fallback_baseline":
            errs.append("agent did not produce a validated plan; conservative fallback used")
    if dossier["ab_tests"] and any(w in q for w in ("comparison", "test", "a/b", "arm")) \
            and not any(c.get("status") == "analyzed" for c in plan["comparisons_json"]):
        warns.append("a completed comparison was visible and the question refers to it, but no analyzed comparison is reported")
    if re.search(r"timestamp|opening|scene|\bframe\b|\bshot\b|\bcut\b|creative edit|new creative|brief for", q) \
            and not plan["creative_recommendations_json"]:
        warns.append("question asks about the creative but there is no creative recommendation")
    if re.search(r"timestamp|opening shot|scene", q) and trace and not ({"inspect_creative", "get_video_segments"} & set(tools)):
        warns.append("question depends on the creative but the agent never inspected it")
    if re.search(r"\$\d+(\.\d+)? (per|a|each) (arm|day|cell)|fee|test price|costs? \$", q):
        props = [c for c in plan["comparisons_json"] if c.get("status") == "proposed"]
        if props and not any("estimated_cost_usd" in c for c in props):
            warns.append("request gives test prices but the proposed test has no estimated_cost_usd")
    if not plan["evidence_refs_json"]:
        errs.append("no evidence references")
    return {"errors": errs, "warnings": warns, "notes": notes, "plan": plan}


def gold_review(row: dict, gold: dict) -> dict:
    a = {(x["ad_variant_id"], x["scope"]["scope_id"], float(x["allocation_usd"])) for x in json.loads(row["allocations_json"])}
    g = {(x["ad_variant_id"], x["scope"]["scope_id"], float(x["allocation_usd"])) for x in json.loads(gold["allocations_json"])}
    pa = {k[:2] for k in a}
    pg = {k[:2] for k in g}
    f1 = 1.0 if not pa and not pg else (2 * len(pa & pg) / (len(pa) + len(pg)) if pa or pg else 0)
    return {"exact_allocation": a == g, "placement_f1": round(f1, 3),
            "unallocated_match": abs(float(row["unallocated_budget_usd"] or 0) - float(gold["unallocated_budget_usd"] or 0)) < 0.01}


def run_judge(items: list[tuple[str, str]]) -> dict[str, dict]:
    """items: (case_id, prompt). Uses the Message Batches API (50% price)."""
    model = ROUTES["judge"][0]
    batch_model = f"{model} (batch)"
    p = PRICES[model]
    PRICES[batch_model] = tuple(x / 2 for x in p)
    c = llm.client()
    reqs = [{"custom_id": cid, "params": {"model": model, "max_tokens": 2000,
                                          "output_config": {"effort": "low"},
                                          "system": JUDGE_SYSTEM,
                                          "messages": [{"role": "user", "content": prompt}]}}
            for cid, prompt in items]
    out = {}
    for i in range(0, len(reqs), 1000):
        batch = c.messages.batches.create(requests=reqs[i:i + 1000])
        print(f"judge batch {batch.id} submitted ({len(reqs[i:i+1000])} requests)", flush=True)
        while c.messages.batches.retrieve(batch.id).processing_status != "ended":
            time.sleep(20)
        for res in c.messages.batches.results(batch.id):
            if res.result.type != "succeeded":
                out[res.custom_id] = {"verdict": "WARN", "reason": f"judge call {res.result.type}"}
                continue
            msg = res.result.message
            llm.USAGE.add(batch_model, "judge", msg.usage)
            text = "".join(b.text for b in msg.content if b.type == "text")
            try:
                out[res.custom_id] = json.loads(text[text.find("{"): text.rfind("}") + 1])
            except Exception:  # noqa: BLE001
                out[res.custom_id] = {"verdict": "WARN", "reason": "judge returned unparseable output"}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(CODE.parent / "dataset"))
    ap.add_argument("--requests", default="marketing_requests.csv")
    ap.add_argument("--output", default=str(CODE.parent / "output.csv"))
    ap.add_argument("--traces", default=None)
    ap.add_argument("--gold", default=None, help="worked answers CSV, if any")
    ap.add_argument("--md", default=str(HERE / "evaluation.md"))
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()

    ds = Dataset(args.data)
    reqs = {r["case_id"]: r for r in ds.requests(args.requests)}
    out_path = Path(args.output)
    with open(out_path, encoding="utf-8", newline="") as f:
        header = next(csv.reader(f))
    rows = {r["case_id"]: r for r in load_csv(out_path)}
    gold = {r["case_id"]: r for r in load_csv(Path(args.gold))} if args.gold else {}
    trace_dir = Path(args.traces) if args.traces else CODE / "traces" / Path(args.requests).stem

    contract = []
    if header != HEADER:
        contract.append(f"header mismatch: {header}")
    missing = sorted(set(reqs) - set(rows))
    extra = sorted(set(rows) - set(reqs))
    if missing:
        contract.append(f"{len(missing)} request(s) missing from output: {missing[:10]}")
    if extra:
        contract.append(f"{len(extra)} unknown case_id(s) in output")
    raw = out_path.read_bytes()
    if b"\r\n" in raw:
        contract.append("CRLF line endings found")

    results, judge_items = {}, []
    for cid, req in reqs.items():
        row = rows.get(cid)
        if not row:
            results[cid] = {"errors": ["missing from output"], "warnings": [], "notes": []}
            continue
        tp = trace_dir / f"{cid}.json"
        trace = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else None
        dossier = build_dossier(ds, req)
        r = deterministic_review(ds, req, row, trace, dossier)
        if cid in gold:
            r["gold"] = gold_review(row, gold[cid])
        results[cid] = r
        if not args.no_judge and r.get("plan") is not None:
            judge_items.append((cid, "FACTS:\n" + json.dumps(facts_for_judge(dossier, ds), separators=(",", ":"))
                                + "\n\nPLAN:\n" + json.dumps({k: row[k] for k in HEADER}, ensure_ascii=False)))
    judged = run_judge(judge_items) if judge_items else {}

    counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
    lines_cases = []
    for cid in reqs:
        r = results[cid]
        j = judged.get(cid)
        if r["errors"]:
            verdict = "FAIL"
        elif j and str(j.get("verdict", "")).upper() == "FAIL":
            verdict = "FAIL" if j.get("decision") == "fail" else "WARN"
        elif r["warnings"] or (j and str(j.get("verdict", "")).upper() == "WARN"):
            verdict = "WARN"
        else:
            verdict = "PASS"
        counts[verdict] += 1
        reason = "; ".join(r["errors"][:3] + r["warnings"][:3]) or "validator clean"
        if j:
            reason += f" | judge: {j.get('verdict')} — {j.get('reason', '')}"
        if "gold" in r:
            g = r["gold"]
            reason += f" | gold: exact={g['exact_allocation']}, placement_f1={g['placement_f1']}, unallocated_match={g['unallocated_match']}"
        steps = "; ".join(r.get("notes", []))
        lines_cases.append(f"| {cid} | **{verdict}** | {reason.replace('|', '/')} | {steps.replace('|', '/')} |")

    gold_stats = ""
    if gold:
        gs = [r["gold"] for r in results.values() if "gold" in r]
        gold_stats = (f"\n- Gold comparison on {len(gs)} worked cases: exact allocation {sum(g['exact_allocation'] for g in gs)}/{len(gs)}, "
                      f"unallocated match {sum(g['unallocated_match'] for g in gs)}/{len(gs)}, "
                      f"mean placement F1 {sum(g['placement_f1'] for g in gs)/max(len(gs),1):.3f}")
    md = [f"# Evaluation — `{args.requests}` → `{out_path.name}`", "",
          "Each case is reviewed from evidence retrieval to recommendation: deterministic contract and plan checks "
          "(budget, scope caps, ad limits, eligibility, secondary limit, cutoff, cited record IDs, metric consistency), "
          "trace checks (tools used, creatives inspected when the question depends on them, comparisons reported), "
          f"and {'an LLM judge (`' + ROUTES['judge'][0] + '`, Batch API) on evidence / reasoning / decision' if judged else 'no LLM judge in this run'}.",
          "", "## Summary", "",
          f"- Cases: {len(reqs)}; PASS {counts['PASS']}, WARN {counts['WARN']}, FAIL {counts['FAIL']}",
          f"- Output contract: {'OK' if not contract else '; '.join(contract)}" + gold_stats, "",
          "Verdicts: FAIL = a hard rule is broken (or the judge finds the decision wrong); WARN = the plan is valid but "
          "something needs a look; PASS = all checks clean.", "",
          "## Verdict per case", "", "| case_id | Verdict | Reason | Relevant steps |", "|---|---|---|---|"] + lines_cases
    Path(args.md).write_text("\n".join(md) + "\n", encoding="utf-8")
    if judged:
        llm.USAGE.save(CODE / "runs" / f"usage_judge_{Path(args.requests).stem}.json")
    print(f"wrote {args.md}: {counts}; contract: {contract or 'OK'}")


if __name__ == "__main__":
    main()
