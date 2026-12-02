"""Phase 2 smoke test: tool-using Agent against a REAL provider (DeepSeek).

Same shape as smoke_test.py (phase 1, echo), plus a side-effect probe
inside fetch_issues so we can prove the tool body actually executed, and
per-run reporting of stats / token usage / wall-clock latency.

Prerequisites (run from the project root):

    # one-time: create the DeepSeek profile (needs the key in env)
    OPENMINION_HOME=$PWD/profiles/deepseek openminion setup \
        --provider deepseek --model deepseek-v4-flash --no-chat

    # run with the key injected by the connector launcher (never on disk)
    OPENMINION_HOME=$PWD/profiles/deepseek \
        python3 <launcher> -- .venv/bin/python smoke_test_real.py

The key is read from the DEEPSEEK_API_KEY env var by the provider config;
it is never printed or written anywhere by this script.
"""

from __future__ import annotations

import json
import time

from pydantic import BaseModel

from openminion import (
    Agent,
    AgentOutputValidationError,
    ProviderError,
    TurnTimeoutError,
    tool,
)

CANNED_ISSUES = [
    {"number": 12, "title": "Crash on startup with empty config", "labels": ["bug"]},
    {"number": 13, "title": "Add dark mode", "labels": ["enhancement"]},
    {"number": 14, "title": "Docs: install steps out of date", "labels": ["docs"]},
]

# Side-effect probe: fetch_issues appends here every time its body runs.
tool_invocations: list[dict] = []


@tool(min_scope="READ_ONLY", idempotent=True)
def fetch_issues(repo: str) -> str:
    """Return the open issues for a repository (canned data in the smoke test)."""

    tool_invocations.append({"tool": "fetch_issues", "repo": repo})
    return json.dumps({"repo": repo, "issues": CANNED_ISSUES})


class TriageSummary(BaseModel):
    total: int
    bugs: int


def report(tag: str, result, elapsed_s: float) -> None:
    stats = getattr(result, "stats", {}) or {}
    meta = getattr(result, "metadata", {}) or {}
    usage = meta.get("usage") or meta.get("token_usage") or {}
    print(f"[{tag}] wall_time_s: {elapsed_s:.2f}")
    print(f"[{tag}] stats: {json.dumps(stats, default=str)}")
    print(f"[{tag}] probe tool_invocations: {json.dumps(tool_invocations)}")
    print(f"[{tag}] metadata model: {meta.get('model')} provider: {meta.get('provider')}")
    print(f"[{tag}] metadata usage: {json.dumps(usage, default=str)}")
    print(
        f"[{tag}] tool_calls_count: {meta.get('tool_calls_count')} "
        f"termination: {meta.get('tool_loop_termination_reason')}"
    )
    usage_keys = [k for k in meta.keys() if "usage" in k or "token" in k]
    print(f"[{tag}] metadata usage-ish keys: {usage_keys}")


def run_tool_agent() -> int:
    tool_invocations.clear()
    start = time.monotonic()
    try:
        with Agent(
            instructions="Use fetch_issues and summarize the open issues in one sentence.",
            tools=[fetch_issues],
            forced_tools=["fetch_issues"],
            session_id="smoke-triage-real",
        ) as agent:
            result = agent.run(
                "List the open issues for octo/demo",
                timeout_seconds=120,
            )
    except ProviderError as exc:
        print(f"provider failed: {exc.code}: {exc.message}")
        return 1
    except TurnTimeoutError as exc:
        print(f"turn timed out: {exc}")
        return 1
    elapsed = time.monotonic() - start

    print("text:", result.text)
    print("session:", result.session_id)
    report("tool", result, elapsed)
    return 0


def run_structured_agent() -> int:
    tool_invocations.clear()
    start = time.monotonic()
    try:
        with Agent(
            instructions="Use fetch_issues and report how many issues there are and how many are bugs.",
            tools=[fetch_issues],
            forced_tools=["fetch_issues"],
            session_id="smoke-triage-structured-real",
            output_type=TriageSummary,
        ) as agent:
            result = agent.run(
                "Triage the open issues for octo/demo",
                timeout_seconds=120,
            )
    except AgentOutputValidationError as exc:
        print("structured output rejected; raw text was:")
        print(exc.raw_text)
        return 2
    except ProviderError as exc:
        print(f"provider failed: {exc.code}: {exc.message}")
        return 1
    except TurnTimeoutError as exc:
        print(f"turn timed out: {exc}")
        return 1
    elapsed = time.monotonic() - start

    print("typed output:", result.output)
    print("typed output type:", type(result.output).__name__)
    print("session:", result.session_id)
    report("structured", result, elapsed)
    return 0


def main() -> int:
    print("== tool agent (deepseek) ==")
    rc1 = run_tool_agent()
    print("== structured-output agent (deepseek) ==")
    rc2 = run_structured_agent()
    print(f"tool rc={rc1} structured rc={rc2}")
    return 0 if rc1 == 0 and rc2 == 0 else (rc1 or rc2)


if __name__ == "__main__":
    raise SystemExit(main())
