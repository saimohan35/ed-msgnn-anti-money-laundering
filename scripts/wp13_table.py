"""AMLWorld results table next to the published numbers.

Reads ``results/runs/wp13_*`` (and merges ``results/tables/hparams_wp13.csv`` from a GPU session into
``hparams.csv``), writes ``results/tables/wp13_amlworld.{csv,md,tex}``. ``notail`` rows are the cross-model
comparison; ``default`` rows are the full test split.

Run: ``uv run python scripts/wp13_table.py``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from amlgnn import evaluate as ev
from amlgnn import wp13
from amlgnn.config import REPO_ROOT
from amlgnn.neural_runs import update_hparams


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(REPO_ROOT / "results" / "runs"))
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "tables"))
    ap.add_argument("--digits", type=int, default=3)
    a = ap.parse_args(argv)
    out = Path(a.out)

    extra = out / "hparams_wp13.csv"
    if extra.exists():
        update_hparams(pd.read_csv(extra).to_dict("records"), out / "hparams.csv")
        print(f"merged {extra.name} into hparams.csv")

    tab = wp13.results_table(a.runs, a.digits)
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "wp13_amlworld.csv", index=False)
    md = ev.to_markdown(tab) + "\n" + wp13.PROTOCOL_NOTE + "\n"
    (out / "wp13_amlworld.md").write_text(md, encoding="utf-8")
    (out / "wp13_amlworld.tex").write_text(ev.to_latex(tab), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
