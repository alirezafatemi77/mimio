"""The `bench` command line (bench spec §15)."""

import argparse
import sys
from pathlib import Path

from bench.check_models import check_models
from bench.config import load_config
from bench.errors import BenchError
from bench.llm import Provider, real_provider
from bench.dry_run import report as dry_run_report
from bench.runner import prepare, run_bench


def main(argv: list[str] | None = None, provider: Provider | None = None) -> int:
    """Run a command. Tests pass a fake `provider`; otherwise the real one is used, behind the cap."""
    parser = argparse.ArgumentParser(prog="bench", description="Simulated-user test bench.")
    commands = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--config", type=Path, default=Path("bench.yaml"))
    run = commands.add_parser("run", parents=[shared], help="play personas against agents and write a run folder")
    run.add_argument("--agents", default="baseline", help="comma-separated agent names")
    run.add_argument("--personas", help="comma-separated short or full IDs (default: all)")
    run.add_argument("--runs", type=int, help="runs per persona (default: from config)")
    run.add_argument("--label", default="dev")
    run.add_argument("--dry-run", action="store_true", help="print call counts and an upper-bound cost; no API calls")
    commands.add_parser(
        "check-models", parents=[shared], help="confirm the configured models exist, have prices and answer"
    )
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        if args.command == "run" and args.dry_run:
            agents = _split_names(args.agents)
            personas_arg = _split_names(args.personas) if args.personas else None
            resolved, personas = prepare(config, args.config.parent, agents, personas_arg, args.runs)
            print(dry_run_report(resolved, args.config.parent, agents, personas))
            return 0
        provider = provider or real_provider(config)
        if args.command == "check-models":
            passed, report = check_models(config, provider)
            print("\n".join(report))
            return 0 if passed else 1
        run_dir = run_bench(
            config=config,
            root=args.config.parent,
            agent_names=_split_names(args.agents),
            persona_ids=_split_names(args.personas) if args.personas else None,
            runs=args.runs,
            label=args.label,
            provider=provider,
        )
    except BenchError as e:
        print(f"bench: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("bench: interrupted. Running conversations stopped at their next turn; the run folder keeps them.", file=sys.stderr)
        return 130
    print(f"Run written to {run_dir}")
    return 0


def _split_names(value: str) -> list[str]:
    return [name.strip() for name in value.split(",") if name.strip()]
