"""Command line: agent-run FOLDER TASK."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anthropic

from .agent import PRICES, run_agent
from .tools import Workspace, make_tools


def _printable(text: str) -> str:
    """Drop control characters, so file content can't disguise what is being approved."""
    return "".join(char for char in text if char in "\n\t" or char.isprintable())


def ask_user(path: str, diff: str) -> bool:
    print(f"\n{_printable(diff)}\n")
    try:
        return input(f"Write {_printable(path)}? [y/N] ").strip().lower() in {"y", "yes"}
    except EOFError:
        return False


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-run", description="Run a file-editing agent.")
    parser.add_argument("folder", type=Path, help="the only folder the agent can use")
    parser.add_argument("task")
    parser.add_argument("--model", choices=PRICES, default="claude-opus-5-6")
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-cost", type=float, default=1.0, help="US dollars")
    parser.add_argument("--yes", action="store_true", help="write files without asking")
    parser.add_argument("--traces", type=Path, default=Path("traces"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if not args.folder.is_dir():
        parser.error(f"not a folder: {args.folder}")
    if args.max_steps < 1 or not args.max_cost > 0:
        parser.error("limits must be above 0")

    args.traces.mkdir(parents=True, exist_ok=True)
    trace_path = args.traces / f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}.jsonl"
    with trace_path.open("w", encoding="utf-8") as file:

        def trace(event: str, data: dict[str, Any]) -> None:
            row = {"time": datetime.now(UTC).isoformat(), "event": event, **data}
            file.write(json.dumps(row) + "\n")
            file.flush()
            if event == "tool":
                mark = "failed" if data["failed"] else "ok"
                print(f"  {data['name']}: {mark}", file=sys.stderr)

        approve = (lambda path, diff: True) if args.yes else ask_user
        try:
            result = run_agent(
                anthropic.Anthropic(),
                args.task,
                make_tools(Workspace(args.folder), approve),
                trace,
                model=args.model,
                max_steps=args.max_steps,
                max_cost_usd=args.max_cost,
            )
        except (anthropic.AnthropicError, TypeError) as exc:
            # The SDK raises a plain TypeError when it finds no credentials.
            if isinstance(exc, TypeError) and "authentication method" not in str(exc):
                raise
            trace("error", {"message": str(exc)})
            print(f"error: {exc}", file=sys.stderr)
            return 2

    print(result.text)
    print(
        f"\n{result.status}: {result.steps} steps, ${result.cost_usd:.4f}, trace: {trace_path}",
        file=sys.stderr,
    )
    return 0 if result.status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
