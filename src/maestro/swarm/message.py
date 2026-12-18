
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Message:

    sender: str
    content: str
    role: str = "assistant"
    meta: dict = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def as_chat(self) -> dict[str, str]:
        role = "user" if self.role == "user" else "assistant"
        return {"role": role, "content": self.content}

    def short(self, width: int = 100) -> str:
        body = " ".join(self.content.split())
        if len(body) > width:
            body = body[: width - 1] + "…"
        return f"{self.sender}: {body}"
