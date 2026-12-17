# Security Policy

## Reporting a Vulnerability

Please do not open public GitHub issues for suspected security vulnerabilities, credential leaks, or model-bundle integrity bypasses.

Report issues privately to the repository maintainer via GitHub Security Advisories (`Asperant/EarthCast`) with:

- Affected component or endpoint
- Reproduction steps or proof-of-concept
- Expected vs actual behavior

## Security Design Principles

- Production model bundles (`earthcast-v1.0.0`) are verified against `TRUSTED_RELEASE_SPEC` SHA-256 digests and loaded with `weights_only=True`.
- Symlinks, path traversal, and untrusted pickle deserialization are rejected.
- Docker runtime containers run as non-root (`earthcast`, UID `10001`) with `read_only: true` root filesystems.
- No secrets, API keys, raw datasets, or runtime SQLite databases are tracked in Git.
