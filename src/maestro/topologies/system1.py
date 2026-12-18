
from __future__ import annotations

from maestro.agents.base import Agent
from maestro.swarm.context import RunContext
from maestro.topologies.base import SwarmResult, Topology


class System1Topology(Topology):

    name = "system1"

    def run(self, task: str, agents: list[Agent], context: RunContext) -> SwarmResult:
        if not agents:
            return SwarmResult(task=task, topology=self.name, error="no agents provided")

        decision_agent = agents[0]

        if decision_agent.kind not in ("decision", "laya", "laya-onnx", "jev"):
            return SwarmResult(
                task=task,
                topology=self.name,
                error=(
                    "System 1 topology requires a decision-model agent "
                    f"(laya, laya-onnx, jev), got {decision_agent.kind}"
                ),
            )

        context.tracer.emit("system1_start", name=decision_agent.name, detail=decision_agent.role)

        result = decision_agent.run(task, context)

        context.tracer.emit(
            "system1_end", name=decision_agent.name, detail="ok" if result.ok() else "error"
        )

        if result.ok():
            return SwarmResult(
                task=task,
                final=result.output,
                topology=self.name,
                per_agent=[result],
                tracer=context.tracer,
            )
        return SwarmResult(
            task=task,
            final="",
            topology=self.name,
            per_agent=[result],
            tracer=context.tracer,
            error=result.error,
        )
