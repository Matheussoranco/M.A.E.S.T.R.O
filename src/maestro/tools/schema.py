
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from maestro.tools.base import Tool


@dataclass
class ToolCall:

    name: str
    arguments: dict = field(default_factory=dict)
    id: str = ""

    def summary(self, width: int = 80) -> str:
        try:
            args = json.dumps(self.arguments, ensure_ascii=False)
        except (TypeError, ValueError):  # pragma: no cover - defensive
            args = str(self.arguments)
        return f"{self.name}({args})"[:width]


def parse_arguments(raw: object) -> dict:
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return {}
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {"input": raw}
        return parsed if isinstance(parsed, dict) else {"input": parsed}
    return {"input": raw}


def to_anthropic(tools: list[Tool]) -> list[dict]:
    return [
        {"name": t.name, "description": t.description, "input_schema": t.schema()} for t in tools
    ]


def to_openai(tools: list[Tool]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.schema(),
            },
        }
        for t in tools
    ]


to_ollama = to_openai


def to_react_catalogue(tools: list[Tool]) -> str:
    return "\n".join(f"- {t.name}: {t.description}" for t in tools)


__all__ = [
    "ToolCall",
    "parse_arguments",
    "to_anthropic",
    "to_ollama",
    "to_openai",
    "to_react_catalogue",
]
