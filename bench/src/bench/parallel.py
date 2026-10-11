"""Run work items in parallel and stoppably: a shared stop flag, Ctrl-C handling, collected failures."""

import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from typing import TypeVar

from bench.errors import BenchError, exception_text

T = TypeVar("T")


class Stopped(Exception):
    """Work gave up because the run is stopping (a failure elsewhere, the cap, Ctrl-C). Not a failure itself."""


def run_in_parallel(
    items: Sequence[T], work: Callable[[T], None], name: Callable[[T], str], concurrency: int, stop: threading.Event
) -> list[str]:
    """Run `work(item)` for every item, `concurrency` at a time. Returns the failures, named by `name`.

    The first failure sets `stop`: items not yet started never start, and work in progress checks `stop`
    (raising `Stopped` to give up quietly). Ctrl-C does the same, waits for running items, and re-raises.
    It waits on the futures, not thread joins: on Python 3.11 a join interrupted by Ctrl-C can return while
    the thread still runs, so the command would "end" with work still writing and spending.
    """
    failures: list[str] = []

    def guarded(item: T) -> None:
        if stop.is_set():
            return
        try:
            work(item)
        except Stopped:
            pass
        except Exception as e:
            stop.set()
            failures.append(f"{name(item)}: {exception_text(e)}")

    pool = ThreadPoolExecutor(max_workers=concurrency)
    futures = [pool.submit(guarded, item) for item in items]
    try:
        wait(futures)
    except BaseException:
        stop.set()
        for future in futures:
            future.cancel()  # only queued ones can be cancelled
        wait(futures)
        raise
    finally:
        pool.shutdown(wait=False)
    uncaught = [e for e in (future.exception() for future in futures) if e is not None]
    if uncaught:
        raise uncaught[0]  # anything `guarded` couldn't catch (not an Exception)
    return failures


def raise_if_failed(failures: list[str], what: str) -> None:
    if failures:
        more = f" (and {len(failures) - 1} more)" if len(failures) > 1 else ""
        raise BenchError(f"{what}: {failures[0]}{more}")
