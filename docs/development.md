# Development

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .[dev]
cp .env.example .env
```

## Common Commands

```bash
# Lint
ruff check src

# Type check
mypy

# Test
pytest
```

## Packaging Model

- Build backend: `hatchling`
- Source layout: `src/`
- Main package: `loc2repair`
- Console entry point: `loc2repair`

## Coding Guidelines

- Keep modules small and responsibility-focused.
- Avoid introducing new generic dumping modules (`common.py`, `helpers.py`) when domain names are possible.
- Prefer explicit imports from `loc2repair.<domain>`.
- Keep runtime behavior stable unless a change is clearly corrective.

## Working with Artifacts

- Generated benchmark outputs must stay under `artifacts/`.
- Do not commit local run outputs, logs, or datasets unless they are part of the published artifact subset.
- Use `loc2repair summarize-runs` for compact run summaries.
