"""The `bench` command line (bench spec §15)."""

import argparse
import sys
from pathlib import Path

from bench.check_models import check_models
from bench.config import load_config
from bench.dry_run import dry_run_report
from bench.errors import BenchError
from bench.llm import Provider, real_provider
from bench.runner import judge_bench, load_run, resolve_selection, run_bench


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
    judge = commands.add_parser("judge", help="judge a run's finished, unjudged conversations")
    judge.add_argument("run_dir", type=Path)
    judge.add_argument("--all", action="store_true", dest="rejudge_all", help="re-judge every finished conversation")
    judge.add_argument("--max-cost-usd", type=float, help="raise the run's spending cap for this command")
    args = parser.parse_args(argv)

    try:
        if args.command == "judge":
            record = load_run(args.run_dir, args.max_cost_usd)
            summary = judge_bench(args.run_dir, record, provider or real_provider(record.config), args.rejudge_all)
            print(summary.describe())
            return 0
        config = load_config(args.config)
        root = args.config.parent
        if args.command == "run":
            agents = _split_names(args.agents)
            persona_ids = _split_names(args.personas) if args.personas else None
            if args.dry_run:
                resolved, personas = resolve_selection(config, root, agents, persona_ids, args.runs)
                print(dry_run_report(resolved, root, agents, personas))
                return 0
        provider = provider or real_provider(config)
        if args.command == "check-models":
            passed, report = check_models(config, provider)
            print("\n".join(report))
            return 0 if passed else 1
        run_dir = run_bench(
            config=config,
            root=root,
            agent_names=agents,
            persona_ids=persona_ids,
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
