
from __future__ import annotations

import abc
import json
from collections.abc import Callable

DEFAULT_ARG = "input"


class ToolError(RuntimeError):
    pass


class Tool(abc.ABC):
    name: str = "tool"
    description: str = ""
    parameters: dict | None = None

    def schema(self) -> dict:
        if self.parameters:
            return self.parameters
        return {
            "type": "object",
            "properties": {
                DEFAULT_ARG: {
                    "type": "string",
                    "description": self.description or "The argument for this tool.",
                }
            },
            "required": [DEFAULT_ARG],
        }

    @abc.abstractmethod
    def run(self, arg: str) -> str:
        pass

    def call(self, arguments: dict) -> str:
        if not isinstance(arguments, dict):
            return self.run(str(arguments))
        if DEFAULT_ARG in arguments:
            return self.run(str(arguments[DEFAULT_ARG]))
        if len(arguments) == 1:
            return self.run(str(next(iter(arguments.values()))))
        if not arguments:
            return self.run("")
        try:
            return self.run(json.dumps(arguments, ensure_ascii=False))
        except (TypeError, ValueError):  # pragma: no cover - defensive
            return self.run(str(arguments))


class FunctionTool(Tool):

    def __init__(
        self,
        name: str,
        description: str,
        fn: Callable[[str], str],
        parameters: dict | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.parameters = parameters
        self._fn = fn

    def run(self, arg: str) -> str:
        try:
            return str(self._fn(arg))
        except Exception as exc:
            return f"error: {exc}"
