"""Smoke test: tool-using Agent on the echo provider (no real model).

Follows examples/sdk/tool_agent.py's pattern: one decorated @tool, an
explicit session, forced_tools so the first run must call the tool, a
per-run timeout, and typed error handling (ProviderError /
TurnTimeoutError / AgentOutputValidationError).

Run from the project root with a project-local echo config:

    openminion config init --provider echo --force
    python smoke_test.py

Echo never calls a model, so this verifies harness plumbing only:
config discovery, session creation, tool registration/exposure, the
run/result objects, and the error-type surface. It cannot verify
model-selected tool use or structured-output decoding quality.
"""

from __future__ import annotations

import json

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


@tool(min_scope="READ_ONLY", idempotent=True)
def fetch_issues(repo: str) -> str:
    """Return the open issues for a repository (canned data in the smoke test)."""

    return json.dumps({"repo": repo, "issues": CANNED_ISSUES})


class TriageSummary(BaseModel):
    total: int
    bugs: int


def run_tool_agent() -> int:
    try:
        with Agent(
            instructions="Use fetch_issues and summarize the open issues in one sentence.",
            tools=[fetch_issues],
            forced_tools=["fetch_issues"],
            session_id="smoke-triage",
        ) as agent:
            result = agent.run(
                "List the open issues for octo/demo",
                timeout_seconds=60,
            )
    except ProviderError as exc:
        print(f"provider failed: {exc.code}: {exc.message}")
        return 1
    except TurnTimeoutError as exc:
        print(f"turn timed out: {exc}")
        return 1

    print("text:", result.text)
    print("session:", result.session_id)
    return 0


def run_structured_agent() -> int:
    try:
        with Agent(
            instructions="Use fetch_issues and report how many issues there are and how many are bugs.",
            tools=[fetch_issues],
            forced_tools=["fetch_issues"],
            session_id="smoke-triage-structured",
            output_type=TriageSummary,
        ) as agent:
            result = agent.run(
                "Triage the open issues for octo/demo",
                timeout_seconds=60,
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

    print("typed output:", result.output)
    print("session:", result.session_id)
    return 0


def main() -> int:
    print("== tool agent (echo) ==")
    rc1 = run_tool_agent()
    print("== structured-output agent (echo) ==")
    rc2 = run_structured_agent()
    print(f"tool rc={rc1} structured rc={rc2}")
    return 0 if rc1 == 0 else rc1


if __name__ == "__main__":
    raise SystemExit(main())
