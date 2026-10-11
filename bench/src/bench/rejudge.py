"""`bench judge <run_dir>`: judge a run's finished conversations that have no current judgement (bench spec §13, §15).

Plays no new conversation. Uses the persona files the run saved, and the prompts and rubric at the run's
recorded versions. `--all` starts a new judging round first (see `RunRecord`), so every conversation is
judged again; if that is interrupted, a plain `bench judge` resumes it. Spend carries on from the run's
own record of it (`recover_spent`), under the run's cap. `bench validate` judges its picks the same way.
"""

import threading
from pathlib import Path
from typing import NamedTuple

from bench.config import Role
from bench.judge import judge_factory
from bench.llm import LLMClient, Provider, recover_spent
from bench.report import write_outputs_after
from bench.parallel import raise_if_failed, run_in_parallel
from bench.run_folder import RunFolder, RunRecord, RunSummary, Slot


class JudgeJob(NamedTuple):
    """One conversation to judge: by the model in `role`, with its calls tagged `tag` in calls.jsonl, and the
    judgement written to `out`."""

    slot: Slot
    role: Role
    tag: str
    out: Path


def judge_run(folder: RunFolder, record: RunRecord, provider: Provider) -> RunSummary:
    """Judge every finished conversation without a current judgement (this round, these versions)."""
    todo = [
        slot
        for slot in record.planned()
        if folder.conversation_status(slot) == "complete" and not folder.is_judged(slot, record)
    ]
    failures = judge_under_cap(folder, record, provider, [JudgeJob(slot, "judge", slot.id, folder.judgement(slot)) for slot in todo])
    summary = folder.status(record)
    raise_if_failed(failures, f"judging stopped. {summary.describe()} Run `bench judge` (without --all) to resume. First failure")
    return summary


def judge_under_cap(folder: RunFolder, record: RunRecord, provider: Provider, jobs: list[JudgeJob]) -> list[str]:
    """Judge `jobs` in parallel under the run's cap, carrying on from the run's spend (rebuilt from
    calls.jsonl; fails closed before any API call). Then records the run's status in cost.json and rewrites
    metrics.csv and report.md. Returns the failures."""
    config = record.config
    personas = folder.personas(record.personas)
    spent = recover_spent(folder.calls_log, folder.cost_file)  # fails closed before any API call
    client = LLMClient(config, provider, folder.calls_log, folder.cost_file, spent=spent)
    failures: list[str] = []
    finished = False
    try:
        stamp = record.judgement_stamp()
        judges = {
            role: judge_factory(folder.bench_root, config.rubric, config.prompts.judge, stamp, role)
            for role in {"judge", *(job.role for job in jobs)}
        }
        stop = threading.Event()

        def judge_one(job: JudgeJob) -> None:
            client.check_budget()
            judge = judges[job.role](client.for_conversation(job.tag))
            judge.judge(personas[job.slot.persona], folder.transcript(job.slot), job.out, stop)

        failures = run_in_parallel(jobs, judge_one, lambda job: job.tag, config.run.concurrency, stop)
        finished = not failures
    finally:
        client.finish(folder.status(record).status)
        write_outputs_after(folder, record, finished)
    return failures
