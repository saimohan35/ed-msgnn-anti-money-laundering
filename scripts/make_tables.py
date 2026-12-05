"""Aggregate ``results/runs/*/metrics.json`` into mean ± std over seeds (CSV, Markdown, LaTeX)."""

from __future__ import annotations

import argparse

from amlgnn import evaluate as ev
from amlgnn.config import REPO_ROOT

DEFAULT_METRICS = [
    "ap", "auc", "f1", "recall@0.5%", "recall@fpr1%", "stage_a.ap", "stage_b.auc",
    "person_sender.ap", "person_sender.stage_b_auc", "case_level.recall@0.5%",
]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(REPO_ROOT / "results" / "runs"))
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "tables"))
    ap.add_argument("--name", default="main")
    ap.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS)
    ap.add_argument("--wp", nargs="*", help="only runs with these run-id prefixes, e.g. wp9")
    ap.add_argument("--digits", type=int, default=3)
    ap.add_argument("--no-errors", action="store_true", help="skip the error and cost tables")
    args = ap.parse_args(argv)

    runs = ev.collect_runs(args.runs)
    if args.wp:
        runs = runs[runs["wp"].isin(args.wp)]
    else:  # the stress test re-scores fixed models on edited test tables; it has its own tables (wp11_*.csv)
        runs = runs[runs["wp"] != "wp11"]
    if runs.empty:
        raise SystemExit("no scored runs found")
    metrics = [m for m in args.metrics if m in runs.columns]
    missing = sorted(set(args.metrics) - set(metrics))
    if missing:
        print(f"note: metrics not present in any run: {missing}")
    agg = ev.aggregate(runs, metrics)
    tab = ev.format_table(agg, metrics, digits=args.digits)
    from pathlib import Path

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out / f"{args.name}_raw.csv", index=False)
    tab.to_csv(out / f"{args.name}.csv", index=False)
    (out / f"{args.name}.md").write_text(ev.to_markdown(tab), encoding="utf-8")
    (out / f"{args.name}.tex").write_text(ev.to_latex(tab), encoding="utf-8")
    print(ev.to_markdown(tab))
    if not args.no_errors and not args.wp:
        from amlgnn import errors

        for p in errors.run_tables(out, Path(args.runs)).values():
            print(p)


if __name__ == "__main__":
    main()
