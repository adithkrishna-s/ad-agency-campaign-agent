"""Model routing and pricing configuration.

Routing rule: every LLM task starts on the cheapest model that can do it and
escalates only when a deterministic check fails. Opus is a last resort.
Prices are USD per 1M tokens (Anthropic first-party list prices).
"""
import os

HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"
OPUS = "claude-opus-5-5"

PRICES = {
    # model: (input, output, cache_write_5m, cache_read)
    HAIKU: (0.10, 0.50, 0.125, 0.01),
    SONNET: (2.00, 10.00, 2.50, 0.10),
    OPUS: (4.00, 20.00, 5.00, 0.20),
}

# Task -> ordered escalation ladder. Override the agent ladder with
# AGENT_MODELS="claude-haiku-5-5,claude-sonnet-5-5".
ROUTES = {
    "media": [HAIKU],                      # describe images / video frames (once per file, cached)
    "agent": [HAIKU, SONNET, OPUS],        # tool-using planner, escalate on validation failure
    "judge": [HAIKU],                      # evaluator LLM judge
}
if os.environ.get("AGENT_MODELS"):
    ROUTES["agent"] = [m.strip() for m in os.environ["AGENT_MODELS"].split(",") if m.strip()]

EFFORT = {"media": "low", "agent": os.environ.get("AGENT_EFFORT", "medium"), "judge": "low"}

MAX_AGENT_TURNS = 12          # tool-loop turns per model attempt
MAX_REPAIR_ROUNDS = 2         # validator feedback rounds before escalating
CONCURRENCY = int(os.environ.get("AGENT_CONCURRENCY", "8"))

# Hard spend cap for one process (USD, estimated from token usage at list prices).
# New model calls are refused once it is reached; cases then fall back safely.
MAX_SPEND_USD = float(os.environ.get("MAX_SPEND_USD", "0") or 0)   # 0 = no cap
# Escalate to a pricier model only while estimated spend is below this share of the cap.
ESCALATE_BELOW_SHARE = 0.6
