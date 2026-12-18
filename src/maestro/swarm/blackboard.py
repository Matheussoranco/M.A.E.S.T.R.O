
from __future__ import annotations

import threading

from maestro.swarm.message import Message


class Blackboard:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._facts: dict[str, object] = {}
        self._log: list[Message] = []

    def set(self, key: str, value: object) -> None:
        with self._lock:
            self._facts[key] = value

    def get(self, key: str, default: object = None) -> object:
        with self._lock:
            return self._facts.get(key, default)

    def facts(self) -> dict[str, object]:
        with self._lock:
            return dict(self._facts)

    def post(self, message: Message) -> None:
        with self._lock:
            self._log.append(message)

    def messages(self) -> list[Message]:
        with self._lock:
            return list(self._log)

    def transcript(self, width: int = 100) -> str:
        with self._lock:
            return "\n".join(m.short(width) for m in self._log)

    def snapshot(self) -> Blackboard:
        copy = Blackboard()
        with self._lock:
            copy._facts = dict(self._facts)
            copy._log = list(self._log)
        return copy

    def merge_from(self, other: Blackboard, message_offset: int = 0) -> None:
        with other._lock:
            messages = list(other._log[message_offset:])
            facts = dict(other._facts)
        with self._lock:
            self._log.extend(messages)
            self._facts.update(facts)
