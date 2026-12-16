# Campaign budget agent — "Are the Campaigns Working?"

An LLM agent that, for each marketing request, decides which ads to fund, where, and how much, using only evidence visible at the request's `as_of` cutoff. It inspects creatives with a vision model, analyses completed A/B comparisons, proposes follow-up tests, and leaves unsupported spend unallocated. An evaluator reviews every case.

## Setup

```bash
python -m pip install -r code/requirements.txt
export ANTHROPIC_API_KEY=...        # PowerShell: $env:ANTHROPIC_API_KEY="..."  (or `ant auth login`)
```

Python 3.10+. Credentials are read from the environment only; nothing is stored in the code.

## Reproduce `output.csv`

From the repository root, with the kickoff files in `dataset/`:

```bash
python code/main.py                      # 500 scored requests -> ./output.csv, traces in code/traces/marketing_requests/
python code/evaluation/main.py           # -> code/evaluation/evaluation.md (one verdict per case)
```

Useful options: `MAX_SPEND_USD=1.5` (hard spend cap), `AGENT_EFFORT=low|medium`, `--resume` (reuse finished traces after an interruption, no repeated model calls), `--cases case_36,case_37`, `--workers 8`. Calibration run on the worked samples:

```bash
python code/main.py --requests sample_marketing_requests.csv --out code/runs/sample_output.csv
python code/evaluation/main.py --requests sample_marketing_requests.csv --output code/runs/sample_output.csv \
    --gold dataset/sample_output.csv --md code/evaluation/evaluation_sample.md
```

## Testing locally

Partial runs (`--cases`, `--limit`) and offline runs (`OFFLINE=1`) write to `code/runs/partial_output.csv` and `code/runs/partial_traces/` by default. They refuse to overwrite the submission `output.csv` or `code/traces/` unless `--force` is given.

```bash
OFFLINE=1 python code/main.py --cases case_36            # free: stand-in model, checks the pipeline
MAX_SPEND_USD=0.05 python code/main.py --cases case_36   # real agent on one case (about $0.003 on Haiku)
python code/evaluation/main.py --no-judge --md code/runs/my_eval.md   # re-check the submitted output.csv
```

## How it works

```
request ──► dossier (deterministic, cut off at as_of) ──► agent (LLM + tools) ──► validator ──► output row
                 │                                         │      ▲                  │ errors/warnings
                 │                                         │      └──────────────────┘ repair loop
                 └ brief, scopes, deliveries, outcome/secondary snapshots, ad limits,    escalate model if still failing
                   A/B arms, ads, peer deliveries, baseline allocation suggestion
```

- **Data layer** (`campaign_agent/data.py`, `metrics.py`): joins delivery → ad catalog → outcome / secondary reports by `delivery_id`. A snapshot counts only if `reported_on <= as_of`; a null count with a later `settles_on` is `pending`. Pools an ad's deliveries per scope; cost per outcome = spend / outcomes, secondary = numerator / denominator × 100.
- **Agent** (`agent.py`, `prompts.py`): a tool-use loop. The model receives the case dossier and decides. Tools:
  - `inspect_creative` — vision description of the image, or a time-stamped video timeline (OpenCV samples 1 frame/s; timestamps are from the start of the original video). Described once per file and cached (`code/cache/media_descriptions.json`).
  - `get_video_segments` — segment windows, retention and CTA clicks per 100 starts.
  - `compute_metrics` — exact pooled metrics for any delivery set (e.g. an A/B arm).
  - `calculate` — exact arithmetic (net value, test cost, budget left).
  - `submit_plan` — runs the validator; errors go back to the model to fix.
- **Comparisons**: completed A/B tests visible at the cutoff are given with their arms, assignment method, changed element and held-fixed factors. The agent credits a creative element only when the comparison isolates it, reports both arms on both metrics, and states whether the result changes funding. Proposed tests carry arms, varied / held-fixed factors, a decision rule, and cost / budget / deadline feasibility when the request gives prices or dates. Test costs never enter `unallocated_budget_usd`, which is computed in code from the rollout allocations.
- **Validator** (`validator.py`): budget, scope caps, ad limits, eligibility, the secondary limit, statuses, cutoff dates of cited comparisons, known record IDs, and agreement of reported metrics with the calculator.
- **Baseline suggestion**: a greedy fill of confirmed, limit-passing options is shown to the agent as a starting point; the agent applies the question's own rules (signed values, booking limits, holds, effective dates) and may override it.

## Cost-aware model routing

Every task starts on the cheapest model that can do it and escalates only when a deterministic check fails (`campaign_agent/config.py`):

| Task | Ladder | Notes |
|---|---|---|
| Creative description (vision) | `claude-haiku-5-5` | once per media file, cached |
| Planning agent | `claude-haiku-5-5` → `claude-sonnet-5-5` → `claude-opus-5-5` | escalate after the repair budget is spent |
| Evaluator judge | `claude-haiku-5-5` via Message Batches (50% price) | |

Prompt caching is on for the stable system prompt and tool list. Override the agent ladder with `AGENT_MODELS=claude-sonnet-5-5,claude-opus-5-5`. `evaluation/usage_report.md` lists calls, tokens and estimated cost per model for the run that produced `output.csv`.

## Evaluation

`code/evaluation/main.py` reviews each case:
1. **Evidence** — right scopes, nothing after the cutoff, cited record IDs exist; trace shows the creative was inspected when the question depends on it.
2. **Reasoning** — reported metrics match the calculator; completed comparisons are reported when visible and referenced; proposed tests include cost when prices are given.
3. **Decision** — budget, caps, eligibility and the secondary limit hold; `unallocated = budget − allocations`.
4. An LLM judge scores evidence / reasoning / decision with a short reason; on the worked samples the output is also compared with `sample_output.csv`.

The deterministic checks were calibrated on the published worked answers: they report 37/37 PASS on `sample_output.csv` (no false alarms).

## Submitted run

- `output.csv`: 500 rows, all produced by `claude-haiku-5-5` plans that passed the validator. 60 cases ran at agent effort `medium` and 440 at `low` (`AGENT_EFFORT=low`), to stay within a $2.50 total API budget. A spend cap (`MAX_SPEND_USD`) stops new calls when the estimated spend reaches it.
- Calibration on the 37 worked samples (effort `medium`): 37/37 exact allocations and unallocated amounts.
- Evaluator on the scored run: PASS 493, WARN 7, FAIL 0 (deterministic checks; see `evaluation/evaluation.md`).
- Estimated cost of the scored run: about $1.59 (see `evaluation/usage_report.md`).

## Reproducibility

LLM outputs can vary between runs. The data layer, metrics, validator, baseline and CSV writer are deterministic (stable ordering, compact JSON, LF endings). Traces of every scored case (model, tool calls, validator results, final plan) are saved under `code/traces/`.
