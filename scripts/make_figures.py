"""Error-analysis figures: precision-recall, recall at alert budget, cost curves, score distribution by group, surprise.

Reads saved predictions (scored through ``amlgnn.evaluate``) and the tables written by ``make_tables.py``; the audit,
stress-test and explanation figures are written by their own scripts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from amlgnn import errors


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(errors.OUT_FIG))
    ap.add_argument("--tables", default=str(errors.OUT_TAB))
    args = ap.parse_args(argv)
    for p in errors.run_figures(Path(args.out), Path(args.tables)):
        print(p)


if __name__ == "__main__":
    main()
