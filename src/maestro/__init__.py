
from __future__ import annotations

__version__ = "0.3.0"


def __getattr__(name: str):
    if name == "Orchestrator":
        from maestro.orchestrator import Orchestrator

        return Orchestrator
    if name == "SwarmSpec":
        from maestro.orchestrator import SwarmSpec

        return SwarmSpec
    if name == "Swarm":
        from maestro.swarm import Swarm

        return Swarm
    if name == "build_agent":
        from maestro.agents import build_agent

        return build_agent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["Orchestrator", "Swarm", "SwarmSpec", "__version__", "build_agent"]
