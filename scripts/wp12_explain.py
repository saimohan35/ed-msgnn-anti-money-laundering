"""SHAP, edge-mask explainer, gate analysis, case studies (and LLM rationale checks when language-model cascade output exists).

  uv run python scripts/wp12_explain.py --edmsgnn-run results/runs/wp9_edmsgnn_sanitised_default_s0
  uv run python scripts/wp12_explain.py --edmsgnn-run <dir> --skip-shap     # gates + explainer only
  uv run python scripts/wp12_explain.py --edmsgnn-run <dir> --llm-run results/runs/<wp10 run>   # adds rationale checks
  uv run python scripts/wp12_explain.py --rationales-only --llm-run <wp10 run> [<wp10 run> ...]  # checks only, saved explainer edges

Outputs: results/figures/wp12/, results/tables/wp12_*.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from amlgnn import explain


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edmsgnn-run", type=Path, default=None)
    ap.add_argument("--llm-run", type=Path, nargs="+", default=None, help="language-model cascade run directories holding llm_outputs.parquet")
    ap.add_argument("--rationales-only", action="store_true", help="only the LLM rationale checks, with the saved explainer edges")
    ap.add_argument("--n-shap", type=int, default=20_000, help="sampled test rows for SHAP (all positives are added)")
    ap.add_argument("--n-seeds", type=int, default=10, help="explainer seeds per category (TP, FP, FN)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-shap", action="store_true")
    ap.add_argument("--skip-gnn", action="store_true")
    ap.add_argument("--allow-refit-mismatch", action="store_true", help="continue when a refit does not reproduce the saved AP to 1e-4")
    a = ap.parse_args(argv)
    if a.rationales_only:
        if not a.llm_run:
            ap.error("--rationales-only needs --llm-run")
        print(explain.run_rationales(a.llm_run).round(3).to_string(index=False))
        return
    if a.edmsgnn_run is None:
        ap.error("--edmsgnn-run is required")
    explain.run_all(a.edmsgnn_run, skip_shap=a.skip_shap, skip_gnn=a.skip_gnn, n_shap=a.n_shap, n_seeds=a.n_seeds, seed=a.seed,
                    allow_mismatch=a.allow_refit_mismatch, llm_run=a.llm_run[0] if a.llm_run else None)


if __name__ == "__main__":
    main()
