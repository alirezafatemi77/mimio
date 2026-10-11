"""The `bench` command line (bench spec §15)."""

import argparse
import sys
from pathlib import Path

from bench.errors import BenchError
from bench.llm import Provider
from bench.runner import run_bench


def main(argv: list[str] | None = None, provider: Provider | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench", description="Simulated-user test bench.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="play personas against agents and write a run folder")
    run.add_argument("--config", type=Path, default=Path("bench.yaml"))
    run.add_argument("--agents", default="baseline", help="comma-separated agent names")
    run.add_argument("--personas", help="comma-separated short or full IDs (default: all)")
    run.add_argument("--runs", type=int, help="runs per persona (default: from config)")
    run.add_argument("--label", default="dev")
    args = parser.parse_args(argv)

    if provider is None:
        print(
            "bench: no real LLM client yet. Real-provider calls arrive with T6, behind a spending cap.",
            file=sys.stderr,
        )
        return 2
    try:
        run_dir = run_bench(
            config_path=args.config,
            agent_names=_split_names(args.agents),
            persona_ids=_split_names(args.personas) if args.personas else None,
            runs=args.runs,
            label=args.label,
            provider=provider,
        )
    except BenchError as e:
        print(f"bench: {e}", file=sys.stderr)
        return 1
    print(f"Run written to {run_dir}")
    return 0


def _split_names(value: str) -> list[str]:
    return [name.strip() for name in value.split(",") if name.strip()]
