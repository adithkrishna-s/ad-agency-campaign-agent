"""Deterministic metric calculator and case dossier builder (agent tools).

These functions compute numbers exactly; the LLM decides what they mean for
the request (which ads qualify, how text in the question changes the rules).
"""
from __future__ import annotations

from collections import defaultdict

from .data import Dataset


def _num(x):
    return None if x is None else (int(x) if float(x).is_integer() else round(float(x), 4))


def meets(value, op: str, limit: float):
    if value is None:
        return None
    return value <= limit if op.strip() in ("<=", "<") else value >= limit


def outcome_view(ds: Dataset, delivery_id: str, event: str, as_of: str) -> dict:
    snap = ds.latest_visible([r for r in ds.outcomes.get(delivery_id, []) if r["event"] == event], as_of)
    if snap is None:
        return {"event": event, "count": None, "status": "unavailable", "report_id": None}
    status = "confirmed" if snap["count"] is not None else "pending"
    return {"event": event, "count": snap["count"], "status": status, "report_id": snap["report_id"],
            "reported_on": snap["reported_on"], "settles_on": snap["settles_on"],
            "stage": snap["stage"], "definition": snap["measurement_definition"]}


def secondary_view(ds: Dataset, delivery_id: str, metric: str, as_of: str, op: str, limit: float) -> dict:
    snap = ds.latest_visible([r for r in ds.secondary.get(delivery_id, []) if r["metric"] == metric], as_of)
    if snap is None:
        return {"name": metric, "value": None, "status": "unavailable", "meets_limit": None, "report_id": None}
    num, den = snap["numerator"], snap["denominator"]
    if num is None:
        status, value = "pending", None
    elif not den:
        status, value = "unavailable", None
    else:
        status, value = "confirmed", round(100.0 * num / den, 2)
    return {"name": metric, "value": value, "numerator": num, "denominator": den, "status": status,
            "window_days": snap["window_days"], "report_id": snap["report_id"],
            "reported_on": snap["reported_on"], "settles_on": snap["settles_on"],
            "operator": op, "limit": limit, "meets_limit": meets(value, op, limit)}


def pooled_metrics(ds: Dataset, delivery_ids: list[str], req: dict) -> dict:
    """Primary + secondary for one ad in one scope, pooling its visible deliveries."""
    as_of, op, lim = req["as_of"], req["secondary_operator"], float(req["secondary_limit_pct"])
    spend = sum(ds.deliveries[d]["spend_usd"] for d in delivery_ids)
    outs = [outcome_view(ds, d, req["success_event"], as_of) for d in delivery_ids]
    secs = [secondary_view(ds, d, req["secondary_metric"], as_of, op, lim) for d in delivery_ids]
    if all(o["status"] == "confirmed" for o in outs):
        count = sum(o["count"] for o in outs)
        p_status = "confirmed"
    else:
        count = None
        p_status = "pending" if any(o["status"] == "pending" for o in outs) else "unavailable"
    cpo = round(spend / count, 2) if count else None
    if count == 0:
        p_status = "unavailable"
    if all(s["status"] == "confirmed" for s in secs):
        n = sum(s["numerator"] for s in secs)
        dn = sum(s["denominator"] for s in secs)
        s_val, s_status = round(100.0 * n / dn, 2), "confirmed"
    else:
        n = dn = s_val = None
        s_status = "pending" if any(s["status"] == "pending" for s in secs) else "unavailable"
    return {
        "spend_usd": _num(spend), "outcomes": count,
        "primary": {"name": "cost_per_outcome", "value": cpo, "unit": "USD", "status": p_status,
                    "outcomes_per_100_usd": round(100.0 * count / spend, 3) if count and spend else None},
        "secondary": {"name": req["secondary_metric"], "value": s_val, "unit": "percent", "status": s_status,
                      "numerator": n, "denominator": dn, "operator": op, "limit": lim,
                      "meets_limit": meets(s_val, op, lim)},
        "outcome_report_ids": [o["report_id"] for o in outs if o["report_id"]],
        "secondary_report_ids": [s["report_id"] for s in secs if s["report_id"]],
        "pending_until": sorted({x.get("settles_on") for x in outs + secs if x.get("settles_on")}) or None,
    }


def latest_ad_limit(ds: Dataset, scope_id: str, ad_id: str, as_of: str) -> dict | None:
    lims = [l for l in ds.visible_limits(scope_id, as_of) if l["ad_id"] == ad_id]
    return max(lims, key=lambda l: (l["reported_on"], l["effective_on"])) if lims else None


def build_dossier(ds: Dataset, req: dict) -> dict:
    """Everything visible at the cutoff for one request, as compact JSON."""
    as_of = req["as_of"]
    camp = req["campaign_id"]
    scopes, ab_ids, video_dels = [], set(), []
    for sid in sorted(ds.scopes_by_case.get(req["case_id"], [])):
        s = ds.scopes[sid]
        dels = ds.visible_deliveries(sid, as_of)
        by_ad = defaultdict(list)
        drows = []
        for d in dels:
            by_ad[d["ad_id"]].append(d["delivery_id"])
            events = sorted({r["event"] for r in ds.outcomes.get(d["delivery_id"], [])})
            funnel = {e: outcome_view(ds, d["delivery_id"], e, as_of) for e in events}
            arms = ds.visible_ab(d["delivery_id"], as_of)
            ab_ids |= {a["comparison_id"] for a in arms}
            segs = ds.visible_segments(d["delivery_id"], as_of)
            if segs:
                video_dels.append(d["delivery_id"])
            drows.append({
                "delivery_id": d["delivery_id"], "ad_id": d["ad_id"], "date": d["delivery_date"],
                "impressions": d["impressions"], "clicks": d["clicks"], "interactions": d["interactions"],
                "video_starts": d["video_starts"], "spend_usd": d["spend_usd"],
                "outcome_reports": list(funnel.values()),
                "secondary": secondary_view(ds, d["delivery_id"], req["secondary_metric"], as_of,
                                            req["secondary_operator"], float(req["secondary_limit_pct"])),
                "ab_arms": [f'{a["comparison_id"]}/{a["arm_id"]}' for a in arms],
                "video_segment_reports": len(segs),
            })
        per_ad = []
        for ad_id, dids in sorted(by_ad.items()):
            m = pooled_metrics(ds, dids, req)
            lim = latest_ad_limit(ds, sid, ad_id, as_of)
            per_ad.append({"ad_id": ad_id, "delivery_ids": dids, **m,
                           "ad_limit": None if not lim else {k: lim[k] for k in (
                               "limit_id", "max_spend_usd", "remaining_capacity", "effective_on", "reported_on", "reason")}})
        other_limits = [{k: l[k] for k in ("limit_id", "ad_id", "max_spend_usd", "remaining_capacity",
                                           "effective_on", "reported_on", "reason")}
                        for l in ds.visible_limits(sid, as_of) if l["ad_id"] not in by_ad]
        scopes.append({
            "scope_id": sid, **{k: s[k] for k in ("country", "region", "audience", "platform", "channel",
                                                   "device", "os", "language", "age_band")},
            "eligible": bool(s["eligible"]), "max_spend_usd": s["max_spend_usd"],
            "per_ad_metrics": per_ad, "limits_for_undelivered_ads": other_limits, "deliveries": drows,
        })
    ab = []
    for cid in sorted(ab_ids):
        arms = [r for r in ds.ab_tests[cid] if r["reported_on"] <= as_of]
        ab.append({"comparison_id": cid, "reported_on": max(r["reported_on"] for r in arms),
                   "arms": [{"arm_id": r["arm_id"], "delivery_id": r["delivery_id"],
                             "ad_id": ds.deliveries[r["delivery_id"]]["ad_id"],
                             "assignment_method": r["assignment_method"], "changed_element": r["changed_element"],
                             "held_fixed": r["held_fixed"]} for r in sorted(arms, key=lambda r: r["arm_id"])]})
    ads = []
    for ad_id in sorted(ds.ads_by_campaign.get(camp, [])):
        a = ds.ads[ad_id]
        mp = a["media_path"] or ""
        ads.append({"ad_id": ad_id, "source": a["ad_source"], "brand": a["brand"], "cta": a["cta"],
                    "copy": a["ad_copy"], "media": mp or None,
                    "media_type": "video" if mp.endswith(".mp4") else ("image" if mp else "text_only")})
    peers = []
    for sid in ds.peer_scopes_for_campaign(camp):
        s = ds.scopes[sid]
        for d in ds.visible_deliveries(sid, as_of):
            if ds.ads[d["ad_id"]]["ad_source"] != "peer":
                continue
            peers.append({"delivery_id": d["delivery_id"], "ad_id": d["ad_id"], "scope_id": sid,
                          "region": s["region"], "audience": s["audience"], "channel": s["channel"],
                          "spend_usd": d["spend_usd"], "impressions": d["impressions"], "clicks": d["clicks"],
                          "outcome_reports": [outcome_view(ds, d["delivery_id"], e, as_of) for e in
                                              sorted({r["event"] for r in ds.outcomes.get(d["delivery_id"], [])})]})
    return {
        "request": {k: req[k] for k in req},
        "brief": ds.briefs.get(camp, {}).get("text"),
        "scopes": scopes, "ab_tests": ab, "campaign_ads": ads, "peer_deliveries": peers,
        "video_deliveries_with_segments": video_dels,
        "allocation_suggestion": suggest_allocation(scopes, req),
    }


def suggest_allocation(scopes: list[dict], req: dict) -> dict:
    """Greedy baseline: fund confirmed, limit-passing (ad, scope) pairs, best primary first.

    Only a suggestion. The agent must check the question text (booking rules,
    signed terms, holds, effective dates) and may override it with a reason.
    """
    budget = float(req["budget_usd"] or 0)
    cands = []
    for s in scopes:
        if not s["eligible"] or not s["max_spend_usd"]:
            continue
        for m in s["per_ad_metrics"]:
            if m["primary"]["status"] != "confirmed" or m["secondary"]["meets_limit"] is not True:
                continue
            if req["objective"] == "cost_per_outcome":
                key = m["primary"]["value"]
            else:  # more outcomes per dollar first
                key = -(m["primary"]["outcomes_per_100_usd"] or 0)
            cap = m["ad_limit"]["max_spend_usd"] if m["ad_limit"] and m["ad_limit"]["max_spend_usd"] is not None else None
            cands.append((key, s["scope_id"], m["ad_id"], cap, s["max_spend_usd"]))
    cands.sort()
    left, room, plan = budget, {s["scope_id"]: s["max_spend_usd"] or 0 for s in scopes}, []
    for key, sid, ad, cap, _ in cands:
        amt = min(left, room[sid], cap if cap is not None else 1e18)
        amt = float(int(amt)) if amt == int(amt) else round(amt, 2)
        if amt <= 0:
            continue
        plan.append({"ad_variant_id": ad, "scope": {"scope_id": sid}, "allocation_usd": amt})
        left -= amt
        room[sid] -= amt
    return {"allocations": plan, "unallocated_budget_usd": round(left, 2),
            "note": "Baseline only: confirmed primary + secondary within limit, best primary first, filled to "
                    "min(scope cap, latest visible ad limit, remaining budget). Check the question's own rules."}
