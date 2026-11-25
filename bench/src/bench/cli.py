"""The `bench` command line (bench spec §15)."""

import argparse
import sys
from pathlib import Path

from bench.calibrate import build, calibration_report, client_config, compare_reviews, dry_run, roles_for, run_calibration, setup
from bench.check_models import check_models
from bench.compare import check_targets
from bench.config import Config, load_config
from bench.dry_run import dry_run_report
from bench.errors import BenchError
from bench.env import load_env
from bench.files import write_atomic
from bench.judge import load_judge_prompts
from bench.llm import Provider, real_provider
from bench.rejudge import judge_run
from bench.report import write_outputs
from bench.rubric import load_rubric, rubric_path
from bench.run_folder import RunFolder, RunRecord, RunSummary
from bench.runner import resolve_selection, run_bench
from bench.validate import human_agreement, validate_run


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
    run.add_argument("--targets", help="comma-separated criteria the candidate targets, e.g. C1,C3 (§11.3)")
    run.add_argument("--dry-run", action="store_true", help="print call counts and an upper-bound cost; no API calls")
    commands.add_parser(
        "check-models", parents=[shared], help="confirm the configured models exist, have prices and answer"
    )
    judge = commands.add_parser("judge", help="judge a run's finished, unjudged conversations")
    judge.add_argument("run_dir", type=Path)
    judge.add_argument("--all", action="store_true", dest="rejudge_all", help="re-judge every finished conversation")
    judge.add_argument("--rubric", help="judge under another rubric version (needs --all)")
    judge.add_argument("--judge-prompts", help="judge under another judge prompt version (needs --all)")
    judge.add_argument("--judge-model", help="judge with another judge model (needs --all)")
    judge.add_argument("--max-cost-usd", type=float, help="set the run's spending cap (e.g. raise it after a cap stop)")
    judge.add_argument("--force", action="store_true", help="judge even if cost.json says the run is still running")
    validate = commands.add_parser("validate", help="check the judge: re-judge and second-judge one baseline conversation per persona; write scoring sheets")
    validate.add_argument("run_dir", type=Path)
    validate.add_argument("--max-cost-usd", type=float, help="set the run's spending cap (e.g. raise it for validation)")
    validate.add_argument("--force", action="store_true", help="validate even if cost.json says the run is still running")
    validate.add_argument("--agreement", action="store_true", help="read the filled scoring CSVs and write agreement.md (no calls)")
    report_cmd = commands.add_parser("report", help="rebuild a run's metrics.csv and report.md from its files (no calls)")
    report_cmd.add_argument("run_dir", type=Path)
    report_cmd.add_argument("--targets", help="judge the verdict by these criteria instead of the run's own")
    report_cmd.add_argument("--drift", type=Path, help="check this run's baseline against a reference run (§11.4)")
    calibrate = commands.add_parser("calibrate", help="check judges against fixed, human-reviewed cases (calibration/)")
    steps = calibrate.add_subparsers(dest="step", required=True)
    cal_dir = argparse.ArgumentParser(add_help=False)
    cal_dir.add_argument("--dir", type=Path, default=Path("calibration"), help="the calibration folder (default: calibration)")
    build_cmd = steps.add_parser("build", parents=[cal_dir], help="write the case transcripts and blind review materials (no calls)")
    build_cmd.add_argument("--runs", type=Path, default=Path("runs"), help="where the base runs are (default: runs)")
    run_cal = steps.add_parser("run", parents=[cal_dir], help="judge every case with each config, under calibration.yaml's cap")
    run_cal.add_argument("--configs", help="comma-separated configs, e.g. A,B,Bp,C (default: those not marked optional)")
    run_cal.add_argument("--dry-run", action="store_true", help="print call counts and upper-bound costs; no API calls")
    report_cal = steps.add_parser("report", help="rebuild a results folder's report.md from its saved replies (no calls)")
    report_cal.add_argument("results_dir", type=Path)
    reviews = steps.add_parser("reviews", parents=[cal_dir], help="compare two scorers' filled score sheets (no calls)")
    reviews.add_argument("first", type=Path)
    reviews.add_argument("second", type=Path)
    args = parser.parse_args(argv)

    try:
        if args.command == "calibrate":
            return _calibrate(args, provider)
        if args.command == "judge":
            print(_judge(args, provider).describe())
            return 0
        if args.command == "validate" and args.agreement:
            if args.max_cost_usd is not None or args.force:
                raise BenchError("--agreement makes no calls, so it takes no --max-cost-usd or --force")
            folder = RunFolder(args.run_dir.resolve())
            print(human_agreement(folder, folder.load_record()))
            return 0
        if args.command == "validate":
            folder, record = _load_run_for_calls(args)
            print(validate_run(folder, record, provider or _real_provider(record.config)))
            return 0
        if args.command == "report":
            folder = RunFolder(args.run_dir.resolve())
            record = folder.load_record()
            if args.targets is not None:
                rubric = load_rubric(folder.rubric_file(record.config.rubric))
                record = record._replace(targets=check_targets(_split_names(args.targets), rubric))
            reference = RunFolder(args.drift.resolve()) if args.drift else None
            if reference is not None:
                reference.load_record()  # not a run folder: fail before writing anything
            write_outputs(folder, record, targets_from_report=args.targets is not None, reference=reference)
            print(f"{folder.status(record).describe()}\nWrote {folder.path / 'report.md'} and metrics.csv")
            return 0
        config = load_config(args.config)
        root = args.config.parent
        if args.command == "run":
            agents = _split_names(args.agents)
            persona_ids = _split_names(args.personas) if args.personas else None
            targets = check_targets(_split_names(args.targets or ""), load_rubric(rubric_path(root, config.rubric)))
            if args.dry_run:
                resolved, personas, _ = resolve_selection(config, root, agents, persona_ids, args.runs)
                print(dry_run_report(resolved, root, agents, personas))
                return 0
        provider = provider or _real_provider(config)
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
            targets=targets,
        )
    except BenchError as e:
        print(f"bench: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("bench: interrupted. Work in progress stopped at its next step; the run folder keeps what was done.", file=sys.stderr)
        return 130
    print(f"Run written to {run_dir}")
    return 0


def _load_run_for_calls(args: argparse.Namespace) -> tuple[RunFolder, RunRecord]:
    """The run folder and record for a later command that calls models (`judge`, `validate`): refused while
    another command may be writing the run, and with `--max-cost-usd` as the run's cap."""
    folder = RunFolder(args.run_dir.resolve())
    record = folder.load_record()
    if folder.cost_status() == "running" and not args.force:
        raise BenchError(
            f"{folder.path}: cost.json says the run is still running. If no other command is using this run "
            "(e.g. it crashed), add --force."
        )
    if args.max_cost_usd is not None:
        record = record._replace(config=record.config.with_cap(args.max_cost_usd))
    return folder, record


def _judge(args: argparse.Namespace, provider: Provider | None) -> RunSummary:
    folder, record = _load_run_for_calls(args)
    config = record.config
    if args.rubric and args.rubric != config.rubric:
        if not args.rejudge_all:
            raise BenchError(f"judging under rubric {args.rubric} needs --all, so every conversation is judged under it")
        config = config.model_copy(update={"rubric": args.rubric})
    if args.judge_prompts and args.judge_prompts != config.prompts.judge:
        if not args.rejudge_all:
            raise BenchError(
                f"judging under prompts {args.judge_prompts} needs --all, so every conversation is judged under them"
            )
        config = config.model_copy(update={"prompts": config.prompts.model_copy(update={"judge": args.judge_prompts})})
    if args.judge_model and args.judge_model != config.models.judge_model:
        if not args.rejudge_all:
            raise BenchError(
                f"judging with model {args.judge_model} needs --all, so every conversation is judged with it"
            )
        prices = dict(config.prices_usd_per_mtok)
        if args.judge_model not in prices:
            bench_yaml = folder.bench_root / "bench.yaml"
            if bench_yaml.is_file():
                bench_prices = load_config(bench_yaml).prices_usd_per_mtok
                if args.judge_model in bench_prices:
                    prices[args.judge_model] = bench_prices[args.judge_model]
        if args.judge_model not in prices:
            raise BenchError(f"no price for model {args.judge_model!r} in prices_usd_per_mtok")
        config = config.model_copy(
            update={
                "models": config.models.model_copy(update={"judge_model": args.judge_model}),
                "prices_usd_per_mtok": prices,
            }
        )
    load_judge_prompts(folder.bench_root, config.prompts.judge)
    if args.rejudge_all:
        load_rubric(rubric_path(folder.bench_root, config.rubric))
    # --all starts a new judging round: every earlier judgement is then stale until judged again
    record = record._replace(config=config, round=record.round + 1 if args.rejudge_all else record.round)
    provider = provider or _real_provider(config)
    if args.rejudge_all:  # the new round is judged under the rubric as it is now; a plain judge keeps its round's copy
        folder.snapshot_rubric(config.rubric)
    folder.log_judging(record, args.rejudge_all)
    return judge_run(folder, record, provider)


def _calibrate(args: argparse.Namespace, provider: Provider | None) -> int:
    if args.step == "report":
        out = args.results_dir.resolve()
        write_atomic(out / "report.md", calibration_report(out))
        print(f"Wrote {out / 'report.md'}")
        return 0
    folder = args.dir.resolve()
    if args.step == "build":
        print(build(folder, args.runs.resolve()))
        return 0
    if args.step == "reviews":
        print(compare_reviews(folder, args.first, args.second))
        return 0
    names = _split_names(args.configs) if args.configs else None
    if args.dry_run:
        print(dry_run(folder, names))
        return 0
    if provider is None:
        s = setup(folder, names)  # checks everything before the provider is made
        provider = _real_provider(client_config(s.calibration, roles_for(s.calibration, s.configs)))
    out, failures = run_calibration(folder, names, provider)
    print(f"Wrote {out / 'report.md'}")
    if failures:
        more = f" (and {len(failures) - 1} more)" if len(failures) > 1 else ""
        raise BenchError(f"calibration stopped: {failures[0]}{more}. What was judged is saved in {out}")
    return 0


def _split_names(value: str) -> list[str]:
    return [name.strip() for name in value.split(",") if name.strip()]


def _real_provider(config: Config) -> Provider:
    """The real provider, with settings such as the API key loaded from the nearest `.env` first."""
    load_env(Path.cwd())
    return real_provider(config)
