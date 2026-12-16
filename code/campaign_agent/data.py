"""Dataset access layer. Every query is cut off at the request's `as_of` date.

Nothing here knows any answer: it only loads the supplied CSV/SQLite/markdown
files and returns the records that were visible at the cutoff.
"""
from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

TABLES = [
    "ab_tests", "ad_limits", "ads", "case_scopes", "delivery_report",
    "outcome_reports", "secondary_reports", "video_segment_metrics",
]


def _rows(db: Path, table: str) -> list[dict]:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(f'SELECT * FROM "{table}"')]
    finally:
        con.close()


class Dataset:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        t = {name: _rows(self.root / f"{name}.sqlite", name) for name in TABLES}
        self.ads = {r["ad_id"]: r for r in t["ads"]}
        self.scopes = {r["scope_id"]: r for r in t["case_scopes"]}
        self.deliveries = {r["delivery_id"]: r for r in t["delivery_report"]}
        self.scopes_by_case = defaultdict(list)
        for s in t["case_scopes"]:
            if s["case_id"]:
                self.scopes_by_case[s["case_id"]].append(s["scope_id"])
        self.del_by_scope = defaultdict(list)
        for d in t["delivery_report"]:
            self.del_by_scope[d["scope_id"]].append(d["delivery_id"])
        self.outcomes = defaultdict(list)      # delivery_id -> reports
        for r in t["outcome_reports"]:
            self.outcomes[r["delivery_id"]].append(r)
        self.secondary = defaultdict(list)
        for r in t["secondary_reports"]:
            self.secondary[r["delivery_id"]].append(r)
        self.segments = defaultdict(list)
        for r in t["video_segment_metrics"]:
            self.segments[r["delivery_id"]].append(r)
        self.ab_by_delivery = defaultdict(list)
        self.ab_tests = defaultdict(list)
        for r in t["ab_tests"]:
            self.ab_tests[r["comparison_id"]].append(r)
            self.ab_by_delivery[r["delivery_id"]].append(r)
        self.limits_by_scope = defaultdict(list)
        for r in t["ad_limits"]:
            self.limits_by_scope[r["scope_id"]].append(r)
        self.ads_by_campaign = defaultdict(list)
        for a in t["ads"]:
            self.ads_by_campaign[a["campaign_id"]].append(a["ad_id"])
        # every record ID that can be cited as evidence
        self.known_ids = set(self.ads) | set(self.scopes) | set(self.deliveries)
        for name, key in [("outcome_reports", "report_id"), ("secondary_reports", "report_id"),
                          ("video_segment_metrics", "segment_report_id"), ("ad_limits", "limit_id")]:
            self.known_ids |= {r[key] for r in t[name]}
        for r in t["ab_tests"]:
            self.known_ids |= {r["comparison_id"], r["arm_id"]}
        self.briefs = self._load_briefs()

    # ------------------------------------------------------------------ inputs
    def _load_briefs(self) -> dict[str, dict]:
        briefs = {}
        for p in sorted((self.root / "campaign_briefs").glob("*.md")):
            text = p.read_text(encoding="utf-8")
            m = re.search(r"campaign_\d+", text)
            if m:
                briefs[m.group(0)] = {"file": p.name, "text": text}
        return briefs

    def requests(self, name: str = "marketing_requests.csv") -> list[dict]:
        with open(self.root / name, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def media_path(self, ad_id: str) -> Path | None:
        ad = self.ads.get(ad_id)
        if not ad or not ad["media_path"]:
            return None
        p = self.root / ad["media_path"]
        return p if p.exists() else None

    # ------------------------------------------------------- cutoff-aware views
    @staticmethod
    def latest_visible(reports: list[dict], as_of: str) -> dict | None:
        """Latest snapshot published on or before the cutoff."""
        vis = [r for r in reports if r["reported_on"] <= as_of]
        return max(vis, key=lambda r: r["reported_on"]) if vis else None

    def visible_deliveries(self, scope_id: str, as_of: str) -> list[dict]:
        return [self.deliveries[d] for d in sorted(self.del_by_scope.get(scope_id, []))
                if self.deliveries[d]["delivery_date"] <= as_of]

    def visible_limits(self, scope_id: str, as_of: str) -> list[dict]:
        return [r for r in self.limits_by_scope.get(scope_id, []) if r["reported_on"] <= as_of]

    def visible_segments(self, delivery_id: str, as_of: str) -> list[dict]:
        return sorted((r for r in self.segments.get(delivery_id, []) if r["reported_on"] <= as_of),
                      key=lambda r: r["segment_start_ms"])

    def visible_ab(self, delivery_id: str, as_of: str) -> list[dict]:
        return [r for r in self.ab_by_delivery.get(delivery_id, []) if r["reported_on"] <= as_of]

    def peer_scopes_for_campaign(self, campaign_id: str) -> list[str]:
        """Scopes (no case) where this campaign's peer ads were delivered."""
        peer_ads = {a for a in self.ads_by_campaign.get(campaign_id, []) if self.ads[a]["ad_source"] == "peer"}
        out = set()
        for d in self.deliveries.values():
            if d["ad_id"] in peer_ads:
                out.add(d["scope_id"])
        return sorted(out)
