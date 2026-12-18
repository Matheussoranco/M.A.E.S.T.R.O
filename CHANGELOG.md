# Changelog

All notable changes to M.A.E.S.T.R.O. are documented here.

## [Unreleased]

### Fixed

- `POST /v1/systemone` now delivers request questions to decision agents: the
  server's dict payloads are rebuilt into question instances instead of being
  silently dropped, and a real end-to-end integration test covers the endpoint.
- `GET /v1/models` requires the same Bearer auth as `POST /v1/systemone`, and
  the `max_len`, `head_max_len` and `min_confidence` request parameters are
  honored instead of discarded.
- `isaac_agent(mode="mcp")` calls `isaac_ask` with `task` — the argument
  I.S.A.A.C. requires — instead of `question`.
- Supervisor synthesis no longer injects the context digest twice when the
  supervisor is itself context-aware (LLM/CLI agents).
- Decision agents report missing token usage as unmeasured (`None`) instead of
  zero, preserving the unknown-is-not-zero telemetry invariant.
- IPv6 zone IDs no longer break provider URL validation.
- Malformed question specs in swarm files now fail at build time with a clear
  message instead of being silently skipped.

### Added

- `examples/parallel_synthesis.yaml` — the parallel ensemble spec the CI
  Ollama validation step referenced but that was missing from the repo.
- New CI `typecheck` job running mypy on `src/maestro`.

### Changed

- Repository hygiene: `.scratch/` untracked and ignored; personal Windows
  paths removed from `examples/isaac_olivia_swarm.yaml`; README documents
  `MAESTRO_ALLOW_PRIVATE_URLS` for local Ollama and the System 1 decision API.

## [0.3.0] — 2026-12-04

### Added

- System 1 decision models with optional Laya and Jev backends.
- Live-validation swarms and reporters for optional provider runs.

### Changed

- Serve System 1 on loopback and require a configured API key.
- Distribute the original project code under AGPL-3.0-only. Earlier versions
  retain their original licenses.
- Document the dependency-free core and provider setup separately.

### Fixed

- Bound parallel-worker waits and handle worker failures.
- Preserve unknown pricing in telemetry instead of reporting it as zero.

[0.3.0]: https://github.com/Matheussoranco/M.A.E.S.T.R.O/compare/v0.2.1...v0.3.0
