# Paper Artifacts

This folder keeps the small paper-facing outputs and the two scripts that rebuild them from
`artifacts/runs` and `artifacts/protocol/labels/verified_test.jsonl`.

The corresponding paper is accepted at the Generative Code Intelligence Workshop (GeCoIn 2026),
co-located with IJCAI-ECAI 2026. Use the root `CITATION.bib` file when citing Loc2Repair.

## Outputs

- `out/PAPER_TABLES.md`
- `out/effectiveness_efficiency_tradeoff.png`
- `out/comparison_dashboard.png`

## Reproduce

Run these commands from the repository root:

```bash
PYTHONPATH=src python3 artifacts/paper/generate_paper_comparison.py \
  --runs-root artifacts/runs \
  --labels artifacts/protocol/labels/verified_test.jsonl \
  --out artifacts/paper/out/PAPER_TABLES.md

PYTHONPATH=src python3 artifacts/paper/plot_runs_comparison.py \
  --runs-root artifacts/runs \
  --out-dir artifacts/paper/out \
  --dpi 240
```

`generate_paper_comparison.py` writes the markdown tables.
`plot_runs_comparison.py` writes the dashboard and effectiveness/efficiency trade-off plot.
