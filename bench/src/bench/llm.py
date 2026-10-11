"""The shared LLM client (bench spec §4).

Every model call in the bench goes through one `LLMClient`. It picks the model, temperature and
`max_tokens` for the role from config, times the call, and appends it to `calls.jsonl`. The call
itself goes to a `Provider`: `OpenAIProvider` (real) or `FakeProvider`, which tests inject.
"""

import json
import os
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, Protocol, cast

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ConfigDict

from bench.config import Config, Role
from bench.errors import BenchError, exception_text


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


class ProviderReply(_Frozen):
    text: str
    tokens_in: int
    tokens_out: int
    returned_model: str
    system_fingerprint: str | None
    retries: int = 0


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


class BudgetExhausted(BenchError):
    """The spending cap is reached: no new model call may start."""


class LLMClient:
    """Shared by every role in a command. Prices each call, enforces the spending cap and logs every
    call to `calls.jsonl` (never message text).

    The cap is checked once per call, before it starts, under one lock. The lock keeps the total exact
    but reserves nothing, so spend can pass the cap by at most the calls already running (§13).
    """

    def __init__(self, config: Config, provider: Provider, calls_log: Path | None) -> None:
        self._config = config
        self._provider = provider
        self._calls_log = calls_log
        self._lock = threading.Lock()
        self._spent_usd = 0.0

    @property
    def spent_usd(self) -> float:
        return self._spent_usd

    def check_budget(self) -> None:
        """Raise `BudgetExhausted` if spend has reached the cap."""
        cap = self._config.run.max_cost_usd
        with self._lock:
            if cap is not None and self._spent_usd >= cap:
                raise BudgetExhausted(f"spending cap reached: ${self._spent_usd:.4f} of ${cap:.4f}")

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
        )
        start = time.monotonic()
        try:
            reply = self._provider.complete(request)
        except Exception as e:
            latency_ms = round((time.monotonic() - start) * 1000)
            error = exception_text(e, limit=200)  # short: a provider error must not copy prompt text here
            with self._lock:
                self._log({"role": role, "requested_model": model, "latency_ms": latency_ms, "error": error})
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
            cost_usd=(reply.tokens_in * price.in_ + reply.tokens_out * price.out) / 1_000_000,
        )
        with self._lock:
            self._spent_usd += result.cost_usd
            self._log({"role": role, **result.model_dump(exclude={"text"})})
        return result

    def _log(self, line: dict[str, object]) -> None:
        """Append one call to calls.jsonl. Call with the lock held."""
        if self._calls_log is not None:
            with self._calls_log.open("a", encoding="utf-8") as log:
                log.write(json.dumps(line) + "\n")


class FakeProvider:
    """Scripted replies per role, for offline tests. Records every request it gets.

    `delay_s` makes each call take that long, so tests can have several calls in flight at once.
    Thread-safe; `max_in_flight` records the most calls it ever had running together.
    """

    def __init__(
        self, replies: Mapping[Role, Sequence[str]], delay_s: float = 0.0, models: Sequence[str] = ()
    ) -> None:
        self._queues = {role: list(texts) for role, texts in replies.items()}
        self._delay_s = delay_s
        self._models = list(models)
        self._lock = threading.Lock()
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
            with self._lock:
                queue = self._queues.get(request.role)
                if not queue:
                    raise RuntimeError(f"FakeProvider: no scripted reply left for role {request.role!r}")
                text = queue.pop(0)
        finally:
            with self._lock:
                self._in_flight -= 1
        return ProviderReply(
            text=text,
            tokens_in=sum(len(m.content.split()) for m in request.messages),
            tokens_out=len(text.split()),
            returned_model=request.model,
            system_fingerprint="fake",
        )

    def list_models(self) -> list[str]:
        return self._models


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
