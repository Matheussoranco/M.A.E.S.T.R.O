from __future__ import annotations

from maestro.agents.base import Agent
from maestro.agents.cli_agent import CLIAgent, split_command
from maestro.agents.mcp_agent import MCPAgent
from maestro.config.settings import settings as default_settings

OLIVIA_SUBCOMMANDS = ("ask", "solve")


def _olivia_cmd(base: list[str], subcommand: str) -> list[str]:
    if not base:
        return ["olivia", subcommand]
    if len(base) == 1:
        return [base[0], subcommand]
    if base[1] == subcommand:
        return list(base)
    if base[1] in OLIVIA_SUBCOMMANDS:
        return [base[0], subcommand, *base[2:]]
    if subcommand in base:
        return list(base)
    for i, tok in enumerate(base):
        if tok in OLIVIA_SUBCOMMANDS:
            return [*base[:i], subcommand, *base[i + 1 :]]
    return [*base, subcommand]


def isaac_agent(
    name: str = "isaac",
    role: str = "deep-reasoner",
    mode: str = "cli",
    command: str = "",
    timeout: float = 600.0,
    cwd: str | None = None,
    settings=None,
) -> Agent:
    s = settings or default_settings
    description = "I.S.A.A.C. — neuro-symbolic autonomous agent (ARC-AGI, program synthesis)."
    if mode == "mcp":
        # I.S.A.A.C.'s isaac_ask tool requires args["task"] (its MCP schema
        # marks "task" as the only required field); "question" would KeyError.
        return MCPAgent(
            name=name,
            role=role,
            description=description,
            server_cmd="isaac mcp-serve",
            tool="isaac_ask",
            arg_key="task",
            timeout=timeout,
            cwd=cwd,
        )
    cmd = split_command(command) if command else split_command(s.isaac_cmd)
    return CLIAgent(
        name=name,
        role=role,
        description=description,
        command=cmd,
        input_mode="arg",
        timeout=timeout,
        cwd=cwd,
    )


def olivia_agent(
    name: str = "olivia",
    role: str = "researcher",
    mode: str = "cli",
    subcommand: str = "ask",
    command: str = "",
    timeout: float = 600.0,
    cwd: str | None = None,
    settings=None,
) -> Agent:
    s = settings or default_settings
    description = "O.L.I.V.I.A. — study, learning & scientific-discovery agent."
    if mode == "mcp":
        return MCPAgent(
            name=name,
            role=role,
            description=description,
            server_cmd="olivia mcp-serve",
            tool="olivia_ask",
            arg_key="question",
            timeout=timeout,
            cwd=cwd,
        )
    if command:
        cmd = split_command(command)
    else:
        base = split_command(s.olivia_cmd)
        cmd = _olivia_cmd(base, subcommand)
    return CLIAgent(
        name=name,
        role=role,
        description=description,
        command=cmd,
        input_mode="arg",
        timeout=timeout,
        cwd=cwd,
    )
