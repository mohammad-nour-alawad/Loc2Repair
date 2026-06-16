# Contributing

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .[dev]
```

## Before Opening a PR

```bash
ruff check src
mypy
pytest
```

## Standards

- Keep modules focused by domain and avoid generic utility dumping.
- Keep local run outputs, logs, and datasets out of git unless they are part of the published artifact subset.
- Update docs when changing CLI behavior, structure, or configuration.
- Preserve behavior in benchmark-critical paths unless fixing a clear bug.
