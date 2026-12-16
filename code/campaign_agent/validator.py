"""Deterministic plan checks. Used by the agent (repair loop) and the evaluator.

Errors block a plan; warnings are returned to the agent to confirm or fix.
"""
from __future__ import annotations

import json

from .data import Dataset
from .metrics import latest_ad_limit, pooled_metrics

JSON_COLS = ["allocations_json", "decision_metrics_json", "creative_recommendations_json",
             "comparisons_json", "evidence_refs_json"]
HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]
STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}


def _close(a, b, tol=0.02):
    try:
        return abs(float(a) - float(b)) <= max(tol, 0.01 * abs(float(b)))
    except (TypeError, ValueError):
        return False


def validate_plan(ds: Dataset, req: dict, plan: dict) -> tuple[list[str], list[str]]:
    errs, warns = [], []
    for col in JSON_COLS:
        v = plan.get(col)
        if not isinstance(v, list) or not all(isinstance(x, dict) for x in v):
            errs.append(f"{col} must be an array of objects")
    if errs:
        return errs, warns
    if not str(plan.get("rationale", "")).strip():
        errs.append("rationale is empty")

    case_scopes = set(ds.scopes_by_case.get(req["case_id"], []))
    camp_ads = {a for a in ds.ads_by_campaign.get(req["campaign_id"], []) if ds.ads[a]["ad_source"] == "campaign"}
    budget = float(req["budget_usd"] or 0)
    total, per_scope = 0.0, {}
    for a in plan["allocations_json"]:
        ad, amt = a.get("ad_variant_id"), a.get("allocation_usd")
        sid = (a.get("scope") or {}).get("scope_id")
        if ad not in camp_ads:
            errs.append(f"allocation ad {ad} is not a campaign ad of {req['campaign_id']}")
        if sid not in case_scopes:
            errs.append(f"allocation scope {sid} is not a scope of {req['case_id']}")
            continue
        if not isinstance(amt, (int, float)) or amt <= 0:
            errs.append(f"allocation amount for {ad}/{sid} must be a positive number")
            continue
        s = ds.scopes[sid]
        if not s["eligible"]:
            errs.append(f"scope {sid} is not eligible")
        total += amt
        per_scope[sid] = per_scope.get(sid, 0) + amt
        lim = latest_ad_limit(ds, sid, ad, req["as_of"])
        if lim and lim["max_spend_usd"] is not None and amt > lim["max_spend_usd"] + 1e-6:
            warns.append(f"{ad}/{sid} gets ${amt} but ad limit {lim['limit_id']} caps it at ${lim['max_spend_usd']} "
                         f"(effective {lim['effective_on']}); fix unless that limit does not apply")
        dids = [d["delivery_id"] for d in ds.visible_deliveries(sid, req["as_of"]) if d["ad_id"] == ad]
        if dids:
            m = pooled_metrics(ds, dids, req)
            if m["secondary"]["meets_limit"] is False:
                errs.append(f"{ad}/{sid} fails the secondary limit ({m['secondary']['value']}% vs "
                            f"{req['secondary_operator']} {req['secondary_limit_pct']}%) but is funded")
            elif m["secondary"]["meets_limit"] is None or m["primary"]["status"] != "confirmed":
                warns.append(f"{ad}/{sid} is funded without a confirmed primary and passing secondary at the cutoff "
                             f"(primary {m['primary']['status']}, secondary {m['secondary']['status']}); justify or remove")
        else:
            warns.append(f"{ad}/{sid} is funded with no delivery evidence in that scope at the cutoff; justify or remove")
    for sid, amt in per_scope.items():
        cap = ds.scopes[sid]["max_spend_usd"]
        if cap is not None and amt > cap + 1e-6:
            errs.append(f"scope {sid} receives ${amt}, above its max_spend_usd ${cap}")
    if total > budget + 1e-6:
        errs.append(f"allocations total ${total} exceed the ${budget} budget")

    for m in plan["decision_metrics_json"]:
        for k in ("primary", "secondary"):
            st = (m.get(k) or {}).get("status")
            if st not in STATUSES:
                errs.append(f"decision metric {m.get('ad_variant_id')}/{(m.get('scope') or {}).get('scope_id')} "
                            f"{k}.status must be one of {sorted(STATUSES)}")
        sec = m.get("secondary") or {}
        sid = (m.get("scope") or {}).get("scope_id")
        ad = m.get("ad_variant_id")
        if sid in case_scopes and ad:
            dids = [d["delivery_id"] for d in ds.visible_deliveries(sid, req["as_of"]) if d["ad_id"] == ad]
            if dids:
                ref = pooled_metrics(ds, dids, req)
                if sec.get("status") == "confirmed" and ref["secondary"]["status"] == "confirmed" \
                        and not _close(sec.get("value"), ref["secondary"]["value"]):
                    warns.append(f"{ad}/{sid} secondary value {sec.get('value')} differs from the calculator "
                                 f"({ref['secondary']['value']})")
                if sec.get("status") == "confirmed" and ref["secondary"]["status"] != "confirmed":
                    errs.append(f"{ad}/{sid} secondary marked confirmed but it is {ref['secondary']['status']} at the cutoff")
                if sec.get("meets_limit") is not None and ref["secondary"]["meets_limit"] is not None \
                        and sec.get("meets_limit") != ref["secondary"]["meets_limit"]:
                    errs.append(f"{ad}/{sid} meets_limit={sec.get('meets_limit')} contradicts the calculator")

    for c in plan["comparisons_json"]:
        if c.get("status") not in ("analyzed", "proposed"):
            errs.append("each comparison needs status 'analyzed' or 'proposed'")
        for k in ("arms", "varied", "held_fixed"):
            if not isinstance(c.get(k), list):
                errs.append(f"comparison {c.get('comparison_id')} field {k} must be a list of strings")
        if c.get("status") == "analyzed" and c.get("comparison_id") not in ds.ab_tests:
            errs.append(f"analyzed comparison_id {c.get('comparison_id')} does not exist")
        if c.get("status") == "analyzed":
            arms = [r for r in ds.ab_tests.get(c.get("comparison_id"), [])]
            if arms and max(r["reported_on"] for r in arms) > req["as_of"]:
                errs.append(f"comparison {c.get('comparison_id')} was reported after the cutoff")

    for e in plan["evidence_refs_json"]:
        sid = e.get("source_id")
        if sid not in ds.known_ids and sid not in (req["case_id"], req["campaign_id"]):
            warns.append(f"evidence source_id {sid} is not a known record id")
    return errs, warns


def to_row(case_id: str, plan: dict, budget: float) -> dict:
    total = sum(float(a.get("allocation_usd") or 0) for a in plan.get("allocations_json", []))
    un = round(budget - total, 2)
    row = {"case_id": case_id, "unallocated_budget_usd": int(un) if float(un).is_integer() else un,
           "rationale": str(plan.get("rationale", "")).replace("\r", " ").replace("\n", " ").strip()}
    for col in JSON_COLS:
        row[col] = json.dumps(plan.get(col, []), ensure_ascii=False, separators=(",", ":"))
    return row
