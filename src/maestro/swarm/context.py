
from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field

from maestro.swarm.blackboard import Blackboard
from maestro.swarm.message import Message
from maestro.telemetry.tracer import Tracer
from maestro.telemetry.usage import Usage


@dataclass
class RunContext:
    task: str = ""
    blackboard: Blackboard = field(default_factory=Blackboard)
    tracer: Tracer = field(default_factory=Tracer)
    scratch: dict = field(default_factory=dict)
    depth: int = 0
    stream: bool = False
    on_token: Callable[[str, str], None] | None = None
    usage_log: list[tuple[str, Usage]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def post(self, sender: str, content: str, role: str = "assistant", **meta) -> Message:
        msg = Message(sender=sender, content=content, role=role, meta=meta)
        self.blackboard.post(msg)
        return msg

    def record_usage(self, sender: str, usage: Usage) -> None:
        with self._lock:
            self.usage_log.append((sender, usage))

    def emit_token(self, sender: str, text: str) -> None:
        if not text or self.on_token is None:
            return
        with self._lock:
            self.on_token(sender, text)

    def context_digest(self, limit: int = 6, width: int = 500) -> str:
        msgs = self.blackboard.messages()[-limit:]
        if not msgs:
            return ""
        lines = ["Prior contributions from the swarm:"]
        lines.extend(f"- {m.short(width)}" for m in msgs)
        return "\n".join(lines)

    def child(self, blackboard: Blackboard | None = None) -> RunContext:
        return RunContext(
            task=self.task,
            blackboard=self.blackboard if blackboard is None else blackboard,
            tracer=self.tracer,
            scratch=self.scratch,
            depth=self.depth + 1,
            stream=self.stream,
            on_token=self.on_token,
            usage_log=self.usage_log,
            _lock=self._lock,
        )
