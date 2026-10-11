"""`bench judge <run_dir>`: judge a run's finished conversations that have no current judgement (bench spec §13, §15).

Plays no new conversation. Uses the persona files the run saved, and the prompts and rubric at the run's
recorded versions. `--all` starts a new judging round first (see `RunRecord`), so every conversation is
judged again; if that is interrupted, a plain `bench judge` resumes it. Spend carries on from the run's
own record of it (`recover_spent`), under the run's cap.
"""

import threading

from bench.judge import Judge, load_judge_prompts
from bench.llm import LLMClient, Provider, recover_spent
from bench.metrics import write_metrics_after
from bench.parallel import raise_if_failed, run_in_parallel
from bench.rubric import load_rubric, rubric_path
from bench.run_folder import RunFolder, RunRecord, RunSummary, Slot

def judge_run(folder: RunFolder, record: RunRecord, provider: Provider) -> RunSummary:
    """Judge every finished conversation without a current judgement (this round, these versions)."""
    root = folder.path.parent.parent  # the bench folder: runs/<run> sits inside it
    config = record.config
    personas = folder.personas(record.personas)
    spent = recover_spent(folder.calls_log, folder.cost_file)  # fails closed before any API call
    client = LLMClient(config, provider, folder.calls_log, folder.cost_file, spent=spent)
    failures: list[str] = []
    finished = False
    try:
        rubric = load_rubric(rubric_path(root, config.rubric))
        judge_prompts = load_judge_prompts(root, config.prompts.judge)
        todo = [
            slot
            for slot in record.planned()
            if folder.conversation_status(slot) == "complete" and not folder.is_judged(slot, record)
        ]
        stop = threading.Event()

        def judge_one(slot: Slot) -> None:
            client.check_budget()
            judge = Judge(client.for_conversation(slot.id), rubric, judge_prompts, record.judgement_stamp())
            judge.judge(personas[slot.persona], folder.transcript(slot), folder.judgement(slot), stop)

        failures = run_in_parallel(todo, judge_one, lambda slot: slot.id, config.run.concurrency, stop)
        finished = not failures
    finally:
        summary = folder.status(record)
        client.finish(summary.status)
        write_metrics_after(folder, record, rubric_path(root, config.rubric), finished)
    raise_if_failed(failures, f"judging stopped. {summary.describe()} Run `bench judge` (without --all) to resume. First failure")
    return summary
