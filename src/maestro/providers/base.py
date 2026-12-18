
from __future__ import annotations

import abc
import hashlib
import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from maestro.telemetry.usage import Usage
from maestro.tools.base import Tool
from maestro.tools.schema import ToolCall

logger = logging.getLogger("maestro.providers")


@dataclass
class LLMResponse:

    text: str = ""
    model: str = ""
    usage: Usage = field(default_factory=Usage)
    raw: Any = None
    error: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = ""

    def ok(self) -> bool:
        return not self.error and bool(self.text.strip())

    def wants_tools(self) -> bool:
        return not self.error and bool(self.tool_calls)


@dataclass
class StreamEvent:

    text: str = ""
    done: bool = False
    response: LLMResponse | None = None
    error: str = ""


def collect_stream(events: Iterator[StreamEvent]) -> LLMResponse:
    parts: list[str] = []
    final: LLMResponse | None = None
    for event in events:
        if event.text:
            parts.append(event.text)
        if event.done:
            final = event.response
    if final is not None:
        return final
    text = "".join(parts)
    return LLMResponse(text=text, error="" if text else "stream ended without a result")


class LLMClient(abc.ABC):

    name: str = "base"
    model: str = ""
    supports_streaming: bool = False
    supports_tools: bool = False

    @property
    @abc.abstractmethod
    def available(self) -> bool:
        pass

    @abc.abstractmethod
    def complete(
        self,
        messages: list[dict[str, Any]],
        system: str = "",
        max_tokens: int | None = None,
        temperature: float | None = None,
        tools: list[Tool] | None = None,
    ) -> LLMResponse:
        pass

    def complete_stream(
        self,
        messages: list[dict[str, Any]],
        system: str = "",
        max_tokens: int | None = None,
        temperature: float | None = None,
        tools: list[Tool] | None = None,
    ) -> Iterator[StreamEvent]:
        if tools:
            response = self.complete(messages, system, max_tokens, temperature, tools)
        else:
            response = self.complete(messages, system, max_tokens, temperature)
        if response.text:
            yield StreamEvent(text=response.text)
        yield StreamEvent(done=True, response=response, error=response.error)

    def ask(self, prompt: str, system: str = "", max_tokens: int | None = None) -> str:
        return self.complete([{"role": "user", "content": prompt}], system, max_tokens).text

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"{type(self).__name__}(name={self.name!r}, model={self.model!r})"


class NullClient(LLMClient):

    name = "null"

    @property
    def available(self) -> bool:
        return False

    def complete(
        self, messages, system="", max_tokens=None, temperature=None, tools=None
    ) -> LLMResponse:
        return LLMResponse(
            model="null",
            usage=Usage(provider=self.name, model="null"),
            error="no LLM backend configured",
        )


class EchoClient(LLMClient):

    name = "echo"
    supports_streaming = True

    def __init__(self, model: str = "echo-1", persona: str = "") -> None:
        self.model = model
        self.persona = persona

    @property
    def available(self) -> bool:
        return True

    def _render(self, messages, system: str) -> LLMResponse:
        last_user = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user = str(msg.get("content", ""))
                break
        digest = hashlib.sha1(
            (system + "\n" + last_user).encode("utf-8", "replace"), usedforsecurity=False
        ).hexdigest()[:8]
        who = self.persona or "echo"
        snippet = " ".join(last_user.split())[:280]
        text = f"[{who}#{digest}] {snippet}" if snippet else f"[{who}#{digest}] (no input)"
        return LLMResponse(
            text=text,
            model=self.model,
            usage=Usage(
                provider=self.name,
                model=self.model,
                input_tokens=len(last_user.split()),
                output_tokens=len(text.split()),
            ),
            stop_reason="end_turn",
        )

    def complete(
        self, messages, system="", max_tokens=None, temperature=None, tools=None
    ) -> LLMResponse:
        return self._render(messages, system)

    def complete_stream(
        self, messages, system="", max_tokens=None, temperature=None, tools=None
    ) -> Iterator[StreamEvent]:
        response = self._render(messages, system)
        words = response.text.split(" ")
        for i, word in enumerate(words):
            yield StreamEvent(text=word if i == len(words) - 1 else word + " ")
        yield StreamEvent(done=True, response=response)


class FallbackClient(LLMClient):

    def __init__(self, primary: LLMClient, fallback: LLMClient) -> None:
        self.primary = primary
        self.fallback = fallback
        self.name = primary.name
        self.model = primary.model
        self.supports_streaming = primary.supports_streaming
        self.supports_tools = primary.supports_tools

    @property
    def available(self) -> bool:
        return self.primary.available or self.fallback.available

    def complete(
        self, messages, system="", max_tokens=None, temperature=None, tools=None
    ) -> LLMResponse:
        try:
            if tools:
                response = self.primary.complete(messages, system, max_tokens, temperature, tools)
            else:
                response = self.primary.complete(messages, system, max_tokens, temperature)
        except Exception as exc:
            response = LLMResponse(
                model=self.primary.model,
                usage=Usage(provider=self.primary.name, model=self.primary.model),
                error=f"backend error: {exc}",
            )
        if not response.error:
            return response
        logger.warning(
            "STUB fallback active for %r: %s — using 'echo' backend",
            self.primary.name,
            response.error,
        )
        fallback = self.fallback.complete(messages, system, max_tokens, temperature)
        fallback.raw = {
            "fallback": True,
            "primary_error": response.error,
            "primary_raw": response.raw,
        }
        return fallback

    def complete_stream(
        self, messages, system="", max_tokens=None, temperature=None, tools=None
    ) -> Iterator[StreamEvent]:
        parts: list[str] = []
        final: LLMResponse | None = None
        try:
            if tools:
                events = self.primary.complete_stream(
                    messages, system, max_tokens, temperature, tools
                )
            else:
                events = self.primary.complete_stream(messages, system, max_tokens, temperature)
            for event in events:
                if event.text:
                    parts.append(event.text)
                if event.done:
                    final = event.response
                yield event
        except Exception as exc:
            final = LLMResponse(
                model=self.primary.model,
                usage=Usage(provider=self.primary.name, model=self.primary.model),
                text="".join(parts),
                error=f"backend error: {exc}",
            )
            yield StreamEvent(done=True, response=final, error=final.error)
            return
        if final is None:
            text = "".join(parts)
            final = LLMResponse(
                model=self.primary.model,
                usage=Usage(provider=self.primary.name, model=self.primary.model),
                text=text,
                error="stream ended without a result"
                if not text
                else "stream truncated without a terminal event",
            )
            yield StreamEvent(done=True, response=final, error=final.error)
            return
        if final.error and not parts:
            yield from self.fallback.complete_stream(
                messages, system, max_tokens, temperature, tools=None
            )
