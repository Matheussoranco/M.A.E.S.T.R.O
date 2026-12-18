
from __future__ import annotations

import abc
from dataclasses import dataclass, field

from maestro.swarm.context import RunContext
from maestro.telemetry.usage import Usage


@dataclass
class AgentResult:
    name: str
    role: str = ""
    output: str = ""
    error: str = ""
    meta: dict = field(default_factory=dict)
    usage: list[Usage] = field(default_factory=list)

    def ok(self) -> bool:
        return not self.error and bool(self.output.strip())


class Agent(abc.ABC):

    kind: str = "base"

    def __init__(self, name: str, role: str = "", description: str = "") -> None:
        self.name = name
        self.role = role
        self.description = description
        self.timeout: float = 300.0

    @property
    def available(self) -> bool:
        return True

    @abc.abstractmethod
    def run(self, task: str, context: RunContext | None = None) -> AgentResult:
        pass

    def _finish(self, context: RunContext | None, result: AgentResult) -> AgentResult:
        if context is not None:
            if result.ok():
                context.post(self.name, result.output, role="assistant", role_name=self.role)
            context.tracer.emit(
                "agent_end",
                name=self.name,
                detail=(result.error or f"{len(result.output)} chars"),
            )
        return result

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"{type(self).__name__}(name={self.name!r}, role={self.role!r})"
