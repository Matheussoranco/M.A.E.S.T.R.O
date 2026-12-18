
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

logger = logging.getLogger("maestro.config")


def _env(*names: str, default: str = "") -> str:
    for name in names:
        val = os.environ.get(name)
        if val:
            return val
    return default


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _default_stub_fallback() -> bool:
    import sys as _sys

    raw = os.environ.get("MAESTRO_ALLOW_STUB")
    if raw is not None:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if os.environ.get("MAESTRO_DEMO", "").strip().lower() in {"1", "true", "yes", "on"}:
        return True
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return True
    return "pytest" in _sys.modules


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        logger.warning("invalid float for %s=%r — using default %r", name, raw, default)
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except (TypeError, ValueError):
        logger.warning("invalid int for %s=%r — using default %r", name, raw, default)
        return default


@dataclass
class Settings:

    default_provider: str = field(default_factory=lambda: _env("MAESTRO_PROVIDER", default="echo"))
    default_model: str = field(default_factory=lambda: _env("MAESTRO_MODEL", default=""))

    anthropic_api_key: str = field(
        default_factory=lambda: _env("MAESTRO_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY")
    )
    openai_api_key: str = field(
        default_factory=lambda: _env("MAESTRO_OPENAI_API_KEY", "OPENAI_API_KEY")
    )

    ollama_base_url: str = field(
        default_factory=lambda: _env(
            "MAESTRO_OLLAMA_BASE_URL", "OLLAMA_HOST", default="http://localhost:11434"
        )
    )
    openai_base_url: str = field(
        default_factory=lambda: _env(
            "MAESTRO_OPENAI_BASE_URL", "OPENAI_BASE_URL", default="https://api.openai.com/v1"
        )
    )
    anthropic_base_url: str = field(
        default_factory=lambda: _env(
            "MAESTRO_ANTHROPIC_BASE_URL", default="https://api.anthropic.com"
        )
    )
    llamacpp_base_url: str = field(
        default_factory=lambda: _env(
            "MAESTRO_LLAMACPP_BASE_URL", default="http://localhost:8080/v1"
        )
    )

    allow_stub_fallback: bool = field(default_factory=_default_stub_fallback)

    request_timeout: float = field(default_factory=lambda: _env_float("MAESTRO_TIMEOUT", 120.0))
    max_tokens: int = field(default_factory=lambda: _env_int("MAESTRO_MAX_TOKENS", 1024))

    isaac_cmd: str = field(default_factory=lambda: _env("MAESTRO_ISAAC_CMD", default="isaac agent"))
    olivia_cmd: str = field(
        default_factory=lambda: _env("MAESTRO_OLIVIA_CMD", default="olivia ask")
    )

    def redacted(self) -> dict[str, object]:
        return {
            "default_provider": self.default_provider,
            "default_model": self.default_model or "(provider default)",
            "anthropic_api_key": bool(self.anthropic_api_key),
            "openai_api_key": bool(self.openai_api_key),
            "anthropic_base_url": self.anthropic_base_url,
            "openai_base_url": self.openai_base_url,
            "ollama_base_url": self.ollama_base_url,
            "llamacpp_base_url": self.llamacpp_base_url,
            "allow_stub_fallback": self.allow_stub_fallback,
            "request_timeout": self.request_timeout,
            "max_tokens": self.max_tokens,
            "isaac_cmd": self.isaac_cmd,
            "olivia_cmd": self.olivia_cmd,
        }


settings = Settings()


def reload() -> Settings:
    global settings
    settings = Settings()
    return settings
