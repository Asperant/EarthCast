# Contributing to EarthCast

Thank you for your interest in EarthCast.

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3"
pip install -e ".[dev,serving,autodiff]"
cd frontend && npm ci
```

## Code Quality Checks

Run all static and unit checks before opening a pull request:

```bash
.venv/bin/ruff check src/earthcast tests scripts
.venv/bin/pytest -q -m "not integration"
cd frontend && npm run lint && npm test && npm run build
```

## Scientific & Scope Boundaries

- Do not modify frozen `earthcast-v1.0.0` model weights, ensemble weights, or the `0.40` decision threshold.
- Do not bypass chronological train (`2015–2022`), development (`2023`), comparison (`2024`), or holdout (`2025`) isolation guards.
- Use Conventional Commits (`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `ci:`, `chore:`).
