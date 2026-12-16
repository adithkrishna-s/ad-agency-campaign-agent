# Ad Agency Campaign Agent

An AI agent for ad agencies that decides which ads to fund, where, and how much — using only the evidence available at a request's cutoff date.

For each client request it:

- reads past delivery, outcome and secondary-metric reports up to the `as_of` cutoff,
- inspects image and video creatives with a vision model,
- analyses completed A/B comparisons and credits a creative element only when the test isolates it,
- allocates budget within scope caps, ad limits, eligibility rules and the client's secondary limit,
- proposes follow-up tests with cost, budget and deadline checks,
- leaves unsupported spend unallocated, and
- runs an evaluator that gives a verdict on every case.

Built with Claude (`claude-haiku-5-5` first, escalating to Sonnet / Opus only when a deterministic validator check fails) for the HackerRank Orchestrate December 2026 challenge.

## Layout

```
code/
  main.py               run the agent over a requests CSV -> output.csv
  campaign_agent/       data layer, metrics, agent loop, prompts, validator, media inspection
  evaluation/main.py    per-case evaluator (deterministic checks + LLM judge)
  requirements.txt
  README.md             full design notes, options and model routing
```

## Quick start

```bash
python -m pip install -r code/requirements.txt
export ANTHROPIC_API_KEY=...
# put the input files in ./dataset/ (not included in this repo)
python code/main.py
python code/evaluation/main.py
```

`OFFLINE=1 python code/main.py --cases case_36` checks the pipeline without any API calls.

The challenge dataset belongs to HackerRank and is not included. See [code/README.md](code/README.md) for the full design.

## License

MIT. See [LICENSE](LICENSE). The challenge dataset is not covered by this license.
