"""Phase 2 diagnostic: structured output retry with an explicit JSON-only
instruction, to distinguish "model answered in prose" from "the runtime's
output_type mechanism does not constrain this provider".

Run like smoke_test_real.py (DeepSeek profile + launcher-injected key).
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

tool_invocations: list[dict] = []


@tool(min_scope="READ_ONLY", idempotent=True)
def fetch_issues(repo: str) -> str:
    """Return the open issues for a repository (canned data in the smoke test)."""

    tool_invocations.append({"tool": "fetch_issues", "repo": repo})
    return json.dumps({"repo": repo, "issues": CANNED_ISSUES})


class TriageSummary(BaseModel):
    total: int
    bugs: int


def main() -> int:
    start = time.monotonic()
    try:
        with Agent(
            instructions=(
                "Use fetch_issues to get the open issues. Then reply with ONLY a "
                'JSON object of the form {"total": <int>, "bugs": <int>} — no '
                "markdown, no prose, no code fences."
            ),
            tools=[fetch_issues],
            forced_tools=["fetch_issues"],
            session_id="smoke-triage-structured-retry",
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
    print("probe tool_invocations:", json.dumps(tool_invocations))
    print(f"wall_time_s: {elapsed:.2f}")
    print("stats:", json.dumps(getattr(result, "stats", {}) or {}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
