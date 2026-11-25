"""The shared LLM client (bench spec §4).

Every model call in the bench goes through one `LLMClient`. It picks the model, temperature and
`max_tokens` for the role from config, times the call, and appends it to `calls.jsonl`. The call
itself goes to a `Provider`: `OpenAIProvider` (real) or `FakeProvider`, which tests inject.
"""

import copy
import json
import os
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple, Protocol, cast

from openai import OpenAI, omit
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from bench.config import ROLES, Config, ReasoningEffort, Role
from bench.errors import BenchError, exception_text
from bench.files import read_jsonl, write_atomic


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Message(_Frozen):
    role: Literal["system", "user", "assistant"]
    content: str


class ProviderRequest(_Frozen):
    role: Role
    model: str
    messages: tuple[Message, ...]
    temperature: float
    max_tokens: int
    reasoning_effort: ReasoningEffort | None = None


class ProviderReply(_Frozen):
    text: str
    tokens_in: int
    tokens_out: int
    returned_model: str
    system_fingerprint: str | None
    retries: int = 0
    finish_reason: str | None = None


class Provider(Protocol):
    def complete(self, request: ProviderRequest) -> ProviderReply: ...

    def list_models(self) -> list[str]: ...


class CallResult(_Frozen):
    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: int
    retries: int
    requested_model: str
    returned_model: str
    system_fingerprint: str | None
    cost_usd: float
    finish_reason: str | None = None


RunStatus = Literal["running", "complete", "incomplete"]


class RoleSpend(BaseModel):
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0


def read_cost(cost_file: Path) -> dict[str, Any]:
    """A cost.json written by `LLMClient`; empty if there is none or it can't be read."""
    try:
        data: dict[str, Any] = json.loads(cost_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data


class SpendUnknown(BenchError):
    """A run's spend so far can't be reconstructed, so no further API call may be made (fail closed)."""


class LoggedCall(BaseModel):
    """One line of calls.jsonl (other fields are ignored)."""

    role: Role
    conversation: str | None = None
    returned_model: str | None = None
    system_fingerprint: str | None = None
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    cost_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    retries: int = Field(default=0, ge=0)
    error: str | None = None


class Served(NamedTuple):
    """The model IDs and `system_fingerprint`s the provider returned for some calls."""

    models: tuple[str, ...]
    fingerprints: tuple[str, ...]

    @classmethod
    def of(cls, models: Iterable[str | None], fingerprints: Iterable[str | None]) -> "Served":
        return cls(tuple(sorted({m for m in models if m})), tuple(sorted({f for f in fingerprints if f})))

    def __str__(self) -> str:
        return f"{', '.join(self.models) or '–'}; {', '.join(self.fingerprints) or '–'}"


def read_logged_calls(calls_log: Path) -> list[LoggedCall]:
    """The calls in calls.jsonl that can be read, for metrics and reports. Lines that can't are skipped:
    spend recovery (`recover_spent`) is the strict reader, which fails closed instead."""
    calls = []
    for record in read_jsonl(calls_log):
        try:
            calls.append(LoggedCall.model_validate(record))
        except ValidationError:
            continue
    return calls


def sum_by_role(calls: Iterable[LoggedCall]) -> dict[Role, RoleSpend]:
    """Calls, tokens and cost by role. A failed call counts as a call, with no usage."""
    totals = {role: RoleSpend() for role in ROLES}
    for call in calls:
        spend = totals[call.role]
        spend.calls += 1
        spend.tokens_in += call.tokens_in
        spend.tokens_out += call.tokens_out
        spend.cost_usd += call.cost_usd or 0.0
    return totals


def log_is_whole(calls_log: Path, cost_file: Path) -> bool:
    """Whether calls.jsonl holds every call: no unreadable line and none lost (spend recovery's checks).
    A damaged log may be missing any call, so whatever is read from it is incomplete."""
    try:
        recover_spent(calls_log, cost_file)
    except SpendUnknown:
        return False
    return True


def recover_spent(calls_log: Path, cost_file: Path) -> dict[Role, RoleSpend]:
    """A run's spend so far, for a later command to carry on from under the same cap.

    Rebuilt from calls.jsonl, which gets each call's line before cost.json is rewritten, so the log is
    never behind. cost.json is only a cross-check: it may lag after a crash, be missing or be malformed.
    Fails closed (`SpendUnknown`) rather than undercount: an unreadable log line (a call whose cost is
    unknown), a missing log for a run that made calls, or cost.json showing more than the log (lost lines).
    """
    on_record: dict[str, RoleSpend] = {}
    try:
        on_record = {role: RoleSpend.model_validate(s) for role, s in read_cost(cost_file).get("by_role", {}).items()}
    except (ValidationError, AttributeError, TypeError):
        on_record = {}  # malformed cost.json: the log decides
    if not calls_log.is_file():
        if on_record and all(spend.calls == 0 for spend in on_record.values()):
            return {role: RoleSpend() for role in ROLES}  # cost.json says no call was ever made
        raise SpendUnknown(f"{calls_log} is missing, so this run's spend can't be reconstructed. No API calls were made.")

    calls = []
    for n, line in enumerate(calls_log.read_text(encoding="utf-8").splitlines(), 1):
        try:
            call = LoggedCall.model_validate_json(line)
            if call.error is None and call.cost_usd is None:
                raise ValueError("a successful call without cost_usd")
        except (ValidationError, ValueError):
            raise SpendUnknown(
                f"{calls_log} line {n} can't be read, so the cost of that call is unknown and this run's spend "
                "can't be reconstructed. No API calls were made."
            ) from None
        calls.append(call)

    logged = sum_by_role(calls)
    for role, log in logged.items():
        recorded = on_record.get(role)
        if recorded is not None and (recorded.calls > log.calls or recorded.cost_usd > log.cost_usd + 1e-9):
            raise SpendUnknown(
                f"cost.json shows more {role} spend than calls.jsonl, so log lines may be lost and this run's "
                "spend can't be reconstructed. No API calls were made."
            )
    return logged


class BudgetExhausted(BenchError):
    """The spending cap is reached: no new model call may start."""


class _Ledger:
    """What every view of one client shares (see `LLMClient.for_conversation`): the lock, the totals by
    role, and the run status. Views only ever change it in place, so they can never drift apart."""

    def __init__(self, spent: Mapping[Role, RoleSpend] | None) -> None:
        self.lock = threading.Lock()
        self.by_role = {role: (spent[role].model_copy() if spent and role in spent else RoleSpend()) for role in ROLES}
        self.status: RunStatus = "running"


class LLMClient:
    """Shared by every role in a command. Prices each call, enforces the spending cap, logs every call
    to `calls.jsonl` (never message text) and keeps `cost.json`: calls, tokens and spend by role, the cap,
    and the run status, which the runner sets with `finish`.

    The cap is checked once per call, before it starts, under one lock. The lock keeps the total exact
    but reserves nothing, so spend can pass the cap by at most the calls already running (§13).
    """

    def __init__(
        self,
        config: Config,
        provider: Provider,
        calls_log: Path | None,
        cost_file: Path | None = None,
        spent: Mapping[Role, RoleSpend] | None = None,
    ) -> None:
        """`spent` carries on from an earlier command's totals (e.g. `bench judge` after `bench run`)."""
        self._config = config
        self._provider = provider
        self._calls_log = calls_log
        self._cost_file = cost_file
        self._ledger = _Ledger(spent)
        self._conversation: str | None = None  # set on a view from for_conversation()
        with self._ledger.lock:
            self._write_cost()

    def for_conversation(self, conversation_id: str) -> "LLMClient":
        """A view of this client whose calls are tagged with `conversation_id` in calls.jsonl.

        It shares everything else through the same ledger: the lock, the budget and its totals, the run
        status, the call log and cost.json.
        """
        view = copy.copy(self)  # the copy points at the same _Ledger
        view._conversation = conversation_id
        return view

    @property
    def spent_usd(self) -> float:
        return sum(spend.cost_usd for spend in self._ledger.by_role.values())

    def finish(self, status: RunStatus) -> None:
        """Record the run's final status in cost.json."""
        with self._ledger.lock:
            self._ledger.status = status
            self._write_cost()

    def check_budget(self) -> None:
        """Raise `BudgetExhausted` if spend has reached the cap."""
        cap = self._config.run.max_cost_usd
        with self._ledger.lock:
            if cap is not None and self.spent_usd >= cap:
                raise BudgetExhausted(f"spending cap reached: ${self.spent_usd:.4f} of ${cap:.4f}")

    def complete(self, role: Role, messages: list[Message], max_tokens: int | None = None) -> CallResult:
        """One call for `role`. `max_tokens` can lower the role's limit (for tiny check calls), never raise it."""
        limit = self._config.max_tokens_for(role)
        if max_tokens is not None:
            if max_tokens < 1:
                raise ValueError(f"max_tokens must be at least 1, got {max_tokens}")
            limit = min(max_tokens, limit)
        model = self._config.model_for(role)
        price = self._config.prices_usd_per_mtok.get(model)
        if price is None:
            raise BenchError(f"no price for model {model!r} in prices_usd_per_mtok")
        self.check_budget()
        request = ProviderRequest(
            role=role,
            model=model,
            messages=tuple(messages),
            temperature=self._config.temperature_for(role),
            max_tokens=limit,
            reasoning_effort=self._config.reasoning_effort_for(role),
        )
        start = time.monotonic()
        try:
            reply = self._provider.complete(request)
        except Exception as e:
            latency_ms = round((time.monotonic() - start) * 1000)
            error = exception_text(e, limit=200)  # short: a provider error must not copy prompt text here
            with self._ledger.lock:
                # Counted once, like any call, so cost.json matches calls.jsonl. No usage comes back
                # from a failure, so tokens and spend stay as they are.
                self._ledger.by_role[role].calls += 1
                self._log({"role": role, "requested_model": model, "latency_ms": latency_ms, "error": error})
                self._write_cost()
            raise
        result = CallResult(
            text=reply.text,
            tokens_in=reply.tokens_in,
            tokens_out=reply.tokens_out,
            latency_ms=round((time.monotonic() - start) * 1000),
            retries=reply.retries,
            requested_model=model,
            returned_model=reply.returned_model,
            system_fingerprint=reply.system_fingerprint,
            cost_usd=price.cost(reply.tokens_in, reply.tokens_out),
            finish_reason=reply.finish_reason,
        )
        with self._ledger.lock:
            spend = self._ledger.by_role[role]
            spend.calls += 1
            spend.tokens_in += result.tokens_in
            spend.tokens_out += result.tokens_out
            spend.cost_usd += result.cost_usd
            self._log({"role": role, **result.model_dump(exclude={"text"})})
            self._write_cost()
        return result

    def _write_cost(self) -> None:
        """Rewrite cost.json. Call with the lock held."""
        if self._cost_file is None:
            return
        cost = {
            "status": self._ledger.status,
            "cap_usd": self._config.run.max_cost_usd,
            "spent_usd": self.spent_usd,
            "by_role": {role: spend.model_dump() for role, spend in self._ledger.by_role.items()},
        }
        write_atomic(self._cost_file, json.dumps(cost, indent=2) + "\n")

    def _log(self, line: dict[str, object]) -> None:
        """Append one call to calls.jsonl, tagged with its conversation if any. Call with the lock held."""
        if self._conversation is not None:
            line = {"conversation": self._conversation, **line}
        if self._calls_log is not None:
            with self._calls_log.open("a", encoding="utf-8") as log:
                log.write(json.dumps(line) + "\n")


class FakeProvider:
    """Scripted replies per role, for offline tests. Records every request it gets.

    `delay_s` makes each call take that long, so tests can have several calls in flight at once.
    Thread-safe; `max_in_flight` records the most calls it ever had running together. Every reply is
    served as the requested model, with `fingerprint` as its `system_fingerprint`.
    """

    def __init__(
        self,
        replies: Mapping[Role, Sequence[str] | Callable[[ProviderRequest], str]],
        delay_s: float = 0.0,
        models: Sequence[str] = (),
        fingerprint: str = "fake",
    ) -> None:
        self._lock = threading.Lock()
        # Per role: a function of the request. A list of replies becomes a function that uses them in order.
        self._scripts = {
            role: script if callable(script) else self._in_order(role, script) for role, script in replies.items()
        }
        self._delay_s = delay_s
        self._models = list(models)
        self._fingerprint = fingerprint
        self._in_flight = 0
        self.max_in_flight = 0
        self.requests: list[ProviderRequest] = []

    def complete(self, request: ProviderRequest) -> ProviderReply:
        with self._lock:
            self.requests.append(request)
            self._in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self._in_flight)
        try:
            time.sleep(self._delay_s)
            script = self._scripts.get(request.role)
            if script is None:
                raise RuntimeError(f"FakeProvider: no script for role {request.role!r}")
            text = script(request)  # outside the lock: a reply function may look at the provider
        finally:
            with self._lock:
                self._in_flight -= 1
        return ProviderReply(
            text=text,
            tokens_in=sum(len(m.content.split()) for m in request.messages),
            tokens_out=len(text.split()),
            returned_model=request.model,
            system_fingerprint=self._fingerprint,
        )

    def list_models(self) -> list[str]:
        return self._models

    def _in_order(self, role: Role, texts: Sequence[str]) -> Callable[[ProviderRequest], str]:
        queue = list(texts)

        def next_reply(_: ProviderRequest) -> str:
            with self._lock:
                if not queue:
                    raise RuntimeError(f"FakeProvider: no scripted reply left for role {role!r}")
                return queue.pop(0)

        return next_reply


class OpenAIProvider:
    """The real provider: Cheaper Inference through the `openai` SDK (bench spec §4).

    Timeout and retries are the SDK's own: 60 s, at most 3 retries with backoff (on 408, 409, 429,
    5xx and connection errors). Retries happen inside one call, which already passed the cap check.
    """

    def __init__(self, base_url: str, api_key: str) -> None:
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=60.0, max_retries=3)

    def complete(self, request: ProviderRequest) -> ProviderReply:
        raw = self._client.chat.completions.with_raw_response.create(
            model=request.model,
            messages=[cast(ChatCompletionMessageParam, m.model_dump()) for m in request.messages],
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            reasoning_effort=request.reasoning_effort if request.reasoning_effort is not None else omit,
        )
        completion = raw.parse()
        if completion.usage is None:
            raise RuntimeError("the provider returned no token usage, so the cost can't be tracked")
        return ProviderReply(
            text=completion.choices[0].message.content or "",
            tokens_in=completion.usage.prompt_tokens,
            tokens_out=completion.usage.completion_tokens,
            returned_model=completion.model,
            system_fingerprint=completion.system_fingerprint,
            retries=raw.retries_taken,
            finish_reason=completion.choices[0].finish_reason,
        )

    def list_models(self) -> list[str]:
        return [model.id for model in self._client.models.list()]


def real_provider(config: Config) -> OpenAIProvider:
    """The real provider, only behind a spending cap and with the API key set."""
    if config.run.max_cost_usd is None:
        raise BenchError("run.max_cost_usd must be set in bench.yaml before any real-provider call (bench spec §13)")
    api_key = os.environ.get(config.provider.api_key_env)
    if not api_key:
        raise BenchError(f"set {config.provider.api_key_env} to call the real provider")
    free = config.zero_priced_models()
    if free:
        raise BenchError(
            f"price is 0 in and out for {', '.join(free)}: spend would never grow and the cap would never fire. "
            "Copy the real prices into prices_usd_per_mtok."
        )
    return OpenAIProvider(config.provider.base_url, api_key)
