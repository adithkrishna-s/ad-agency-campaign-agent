"""Run the campaign agent over the marketing requests and write output.csv.

Usage (from the repository root):
    python code/main.py                              # all scored requests -> ./output.csv
    python code/main.py --requests sample_marketing_requests.csv --out code/runs/sample_output.csv
    python code/main.py --cases case_36,case_37      # a subset
    python code/main.py --resume                     # reuse finished traces, run only missing cases
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from campaign_agent import llm  # noqa: E402
from campaign_agent.agent import CampaignAgent  # noqa: E402
from campaign_agent.config import CONCURRENCY, ROUTES  # noqa: E402
from campaign_agent.data import Dataset  # noqa: E402
from campaign_agent.media import MediaInspector  # noqa: E402
from campaign_agent.usage_report import write_usage_report  # noqa: E402
from campaign_agent.validator import HEADER, to_row  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE.parent / "dataset"))
    ap.add_argument("--requests", default="marketing_requests.csv")
    ap.add_argument("--out", default=None,
                    help="output CSV (default ./output.csv for a full run, code/runs/partial_output.csv for a partial or offline run)")
    ap.add_argument("--traces", default=None,
                    help="trace directory (default code/traces/<requests stem>; code/runs/partial_traces/<stem> for partial or offline runs)")
    ap.add_argument("--force", action="store_true",
                    help="allow a partial or offline run to write to the submission output.csv or submitted traces")
    ap.add_argument("--cases", default="", help="comma-separated case_ids to run")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="reuse plans from existing traces")
    ap.add_argument("--workers", type=int, default=CONCURRENCY)
    args = ap.parse_args()

    ds = Dataset(args.data)
    reqs = ds.requests(args.requests)
    if args.cases:
        want = set(args.cases.split(","))
        reqs = [r for r in reqs if r["case_id"] in want]
    if args.limit:
        reqs = reqs[: args.limit]
    stem = Path(args.requests).stem
    # Safety guard: a partial (--cases/--limit) or offline run must not overwrite the
    # submission file or the submitted traces unless --force is given.
    partial = bool(args.cases or args.limit or os.environ.get("OFFLINE") == "1")
    protected_out = (HERE.parent / "output.csv").resolve()
    protected_traces = (HERE / "traces").resolve()
    if args.out is None:
        args.out = str(HERE / "runs" / "partial_output.csv") if partial else str(protected_out)
    if args.traces is None:
        args.traces = str(HERE / "runs" / "partial_traces" / stem) if partial else str(HERE / "traces" / stem)
    if partial and not args.force:
        bad = []
        if Path(args.out).resolve() == protected_out:
            bad.append(f"--out {args.out} (the submission output.csv)")
        t = Path(args.traces).resolve()
        if t == protected_traces or protected_traces in t.parents:
            bad.append(f"--traces {args.traces} (the submitted traces)")
        if bad:
            sys.exit("Refusing: a partial or offline run would overwrite " + " and ".join(bad)
                     + ". Choose another path or pass --force.")
    trace_dir = Path(args.traces)
    media = MediaInspector(ds.root, HERE / "cache" / "media_descriptions.json")
    agent = CampaignAgent(ds, media, trace_dir)
    print(f"{len(reqs)} requests | agent ladder {ROUTES['agent']} | workers {args.workers}", flush=True)

    plans, traces = {}, {}
    todo = []
    for r in reqs:
        tp = trace_dir / f"{r['case_id']}.json"
        if args.resume and tp.exists():
            t = json.loads(tp.read_text(encoding="utf-8"))
            if t.get("model_used") and t["model_used"] != "fallback_baseline":
                plans[r["case_id"]], traces[r["case_id"]] = t["plan"], t
                continue
        todo.append(r)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(agent.run, r): r for r in todo}
        for i, f in enumerate(as_completed(futs), 1):
            r = futs[f]
            try:
                plan, trace = f.result()
            except Exception as e:  # noqa: BLE001
                print(f"[{i}/{len(todo)}] {r['case_id']} FAILED: {e!r}", flush=True)
                continue
            plans[r["case_id"]], traces[r["case_id"]] = plan, trace
            print(f"[{i}/{len(todo)}] {r['case_id']} -> {trace.get('model_used')} ({trace.get('seconds')}s)", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER, lineterminator="\n")
        w.writeheader()
        for r in ds.requests(args.requests):
            if r["case_id"] in plans:
                w.writerow(to_row(r["case_id"], plans[r["case_id"]], float(r["budget_usd"] or 0)))
    missing = [r["case_id"] for r in reqs if r["case_id"] not in plans]
    offline = os.environ.get("OFFLINE") == "1"
    run_name = f"{'offline_' if offline else ''}{stem}{'_partial' if args.cases or args.limit else ''}"
    llm.USAGE.save(HERE / "runs" / f"usage_{run_name}.json")
    report = (HERE / "evaluation" / "usage_report.md" if run_name == "marketing_requests"
              else HERE / "runs" / f"usage_report_{run_name}.md")
    write_usage_report(report,
                       llm.USAGE.snapshot(), n_requests=len(todo), traces=traces, run=run_name,
                       seconds=time.time() - t0, resumed=len(reqs) - len(todo),
                       media_usage=media.usage_by_model())
    print(f"wrote {out} ({len(plans)} rows); missing: {missing or 'none'}")


if __name__ == "__main__":
    main()
