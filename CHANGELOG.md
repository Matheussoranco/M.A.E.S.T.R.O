# Changelog

All notable changes to M.A.E.S.T.R.O. are documented here.

## [Unreleased]

## [0.3.0] ? 2026-12-04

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
