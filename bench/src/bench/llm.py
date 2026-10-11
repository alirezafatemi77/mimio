"""The shared LLM client (bench spec §4).

Every model call in the bench goes through one `LLMClient`. It picks the model, temperature and
`max_tokens` for the role from config, times the call, and appends it to `calls.jsonl`. The call
itself goes to a `Provider`: the real one (T6) or `FakeProvider`, which tests inject.
"""

import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict

from bench.config import Config, Role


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


class CallResult(_Frozen):
    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: int
    retries: int
    requested_model: str
    returned_model: str
    system_fingerprint: str | None


class LLMClient:
    """Shared by every role in a command. Logs every call to `calls.jsonl` (never message text)."""

    def __init__(self, config: Config, provider: Provider, calls_log: Path) -> None:
        self._config = config
        self._provider = provider
        self._calls_log = calls_log

    def complete(self, role: Role, messages: list[Message]) -> CallResult:
        request = ProviderRequest(
            role=role,
            model=self._config.model_for(role),
            messages=tuple(messages),
            temperature=self._config.temperature_for(role),
            max_tokens=self._config.max_tokens_for(role),
        )
        start = time.monotonic()
        reply = self._provider.complete(request)
        result = CallResult(
            text=reply.text,
            tokens_in=reply.tokens_in,
            tokens_out=reply.tokens_out,
            latency_ms=round((time.monotonic() - start) * 1000),
            retries=reply.retries,
            requested_model=request.model,
            returned_model=reply.returned_model,
            system_fingerprint=reply.system_fingerprint,
        )
        with self._calls_log.open("a", encoding="utf-8") as log:
            log.write(json.dumps({"role": role, **result.model_dump(exclude={"text"})}) + "\n")
        return result


class FakeProvider:
    """Scripted replies per role, for offline tests. Records every request it gets."""

    def __init__(self, replies: Mapping[Role, Sequence[str]]) -> None:
        self._queues = {role: list(texts) for role, texts in replies.items()}
        self.requests: list[ProviderRequest] = []

    def complete(self, request: ProviderRequest) -> ProviderReply:
        self.requests.append(request)
        queue = self._queues.get(request.role)
        if not queue:
            raise RuntimeError(f"FakeProvider: no scripted reply left for role {request.role!r}")
        text = queue.pop(0)
        return ProviderReply(
            text=text,
            tokens_in=sum(len(m.content.split()) for m in request.messages),
            tokens_out=len(text.split()),
            returned_model=request.model,
            system_fingerprint="fake",
        )
