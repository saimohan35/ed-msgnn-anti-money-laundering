"""Artefact audit of AMLWorld HI-Small and its rule baselines.

Writes ``results/tables/audit_amlworld.csv`` (long format: section, item, split, value) and
scores ``rule_ach`` and ``rule_tail`` through ``amlgnn.evaluate`` twice: on the full test split
(variant ``default``) and with the time tail removed (variant ``notail``).

The tail is the part of the timeline after the last calendar day with at least
``MIN_DAY_TX`` transactions. Rules are stateless flags, not detectors; ``injected`` is undefined
for AMLWorld, so Stage A/B metrics are NaN.

Run: ``uv run python -m amlgnn.audit_amlworld``.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from amlgnn import evaluate as ev
from amlgnn.config import REPO_ROOT, Config, make_run_dir
from amlgnn.data import artifacts_dir, load_accounts, load_tx

DATASET = "amlworld"
MIN_DAY_TX = 10_000
TABLES = REPO_ROOT / "results" / "tables"
RULES = ("rule_ach", "rule_tail")
COLS = ["row_id", "raw_row", "split", "ts", "ts_min", "amount_raw", "amount_recv_raw", "fmt", "y", "src", "comp_id", "typology", "injected"]


# --------------------------------------------------------------------------- tail


def tail_start(ts: pd.Series, min_day_tx: int = MIN_DAY_TX) -> pd.Timestamp:
    """Midnight after the last calendar day that has at least ``min_day_tx`` transactions."""
    per_day = ts.dt.floor("D").value_counts().sort_index()
    big = per_day[per_day >= min_day_tx]
    if big.empty:
        raise ValueError(f"no day has {min_day_tx} transactions")
    return pd.Timestamp(big.index[-1]) + pd.Timedelta(days=1)


def tail_mask(tx: pd.DataFrame, start: pd.Timestamp) -> np.ndarray:
    return (tx["ts"] >= start).to_numpy()


# --------------------------------------------------------------------------- rules


def rule_scores(tx: pd.DataFrame, start: pd.Timestamp) -> dict[str, np.ndarray]:
    """Rule baselines. ``rule_tail`` = 1 from the tail start on; ``rule_ach`` = payment format ACH."""
    return {
        "rule_ach": (tx["fmt"].astype(str) == "ACH").to_numpy(),
        "rule_tail": tail_mask(tx, start),
    }


def score_rules(tx: pd.DataFrame, acc: pd.DataFrame, start: pd.Timestamp, force: bool = False, n_boot: int = ev.N_BOOT) -> dict[str, dict]:
    """Score each rule on the full test split (``default``) and without the tail (``notail``)."""
    flags = rule_scores(tx, start)
    in_tail = tail_mask(tx, start)
    out: dict[str, dict] = {}
    for name, flag in flags.items():
        for variant in ("default", "notail"):
            cfg = Config(dataset=DATASET, wp="wp13", model=name, view="SANITISED", variant=variant, seed=0)
            rd = make_run_dir(cfg, force=force)
            key = f"{name}/{variant}"
            if rd.skip:
                out[key] = json.loads((rd.path / "metrics.json").read_text(encoding="utf-8"))
                continue
            # tail-removed: tail rows leave the evaluation table entirely (preds cover the remaining rows)
            tx_eval = tx if variant == "default" else tx.loc[~in_tail]
            keep = np.ones(len(tx), bool) if variant == "default" else ~in_tail
            for split in ("val", "test"):
                m = (tx["split"] == split).to_numpy() & keep
                pd.DataFrame({"row_id": tx["row_id"].to_numpy()[m], "score": flag[m].astype(np.float32)}).to_parquet(
                    rd.path / f"preds_{split}.parquet", index=False
                )
            out[key] = ev.score_run(rd.path, tx=tx_eval, accounts=acc, n_boot=n_boot)
    return out


# --------------------------------------------------------------------------- audit rows


def _decimals(s: pd.Series) -> np.ndarray:
    from amlgnn.data import decimal_places

    return decimal_places(s)


def audit_rows(tx: pd.DataFrame, acc: pd.DataFrame, start: pd.Timestamp, raw_paid: pd.Series | None = None) -> list[dict]:
    rows: list[dict] = []

    def add(section: str, item: str, value, split: str = "all") -> None:
        rows.append({"section": section, "item": item, "split": split, "value": value})

    y = tx["y"].to_numpy().astype(bool)
    in_tail = tail_mask(tx, start)

    # facts
    add("facts", "rows", len(tx))
    add("facts", "positives", int(y.sum()))
    add("facts", "positive_rate", float(y.mean()))
    add("facts", "accounts", len(acc))
    add("facts", "first_ts", str(tx["ts"].iloc[0]))
    add("facts", "last_ts", str(tx["ts"].iloc[-1]))
    for sp, g in tx.groupby("split", observed=True):
        add("facts", "rows", len(g), sp)
        add("facts", "positives", int(g["y"].sum()), sp)
        add("facts", "positive_rate", float(g["y"].mean()), sp)
        add("facts", "first_ts", str(g["ts"].iloc[0]), sp)
        add("facts", "last_ts", str(g["ts"].iloc[-1]), sp)

    # time tail
    add("tail", "min_day_tx", MIN_DAY_TX)
    add("tail", "tail_start", str(start))
    add("tail", "last_full_day", str((start - pd.Timedelta(days=1)).date()))
    for label, m in (("before", ~in_tail), ("tail", in_tail)):
        add("tail", f"{label}_rows", int(m.sum()))
        add("tail", f"{label}_positives", int(y[m].sum()))
        add("tail", f"{label}_positive_rate", float(y[m].mean()) if m.any() else float("nan"))
    for sp in ("train", "val", "test"):
        m_sp = (tx["split"] == sp).to_numpy()
        add("tail", "tail_rows", int((m_sp & in_tail).sum()), sp)
        add("tail", "tail_positives", int((y & m_sp & in_tail).sum()), sp)
        add("tail", "positives_without_tail", int((y & m_sp & ~in_tail).sum()), sp)
        add("tail", "rows_without_tail", int((m_sp & ~in_tail).sum()), sp)
        add("tail", "positive_rate_without_tail", float(y[m_sp & ~in_tail].mean()), sp)
    add("tail", "test_share_of_tail_rows_in_test", float((in_tail & (tx["split"] == "test").to_numpy()).sum() / max(in_tail.sum(), 1)))
    per_day = tx["ts"].dt.floor("D").value_counts().sort_index()
    pos_day = tx.loc[y, "ts"].dt.floor("D").value_counts()
    for d, n in per_day.items():
        add("daily", f"{d.date()} rows", int(n))
        add("daily", f"{d.date()} positives", int(pos_day.get(d, 0)))

    # payment format (whole dataset and without the tail)
    fmt = tx["fmt"].astype(str)
    for scope, m in (("all", np.ones(len(tx), bool)), ("notail", ~in_tail)):
        for f in sorted(fmt.unique()):
            is_f = (fmt == f).to_numpy() & m
            add("format", f"{f} share of laundering ({scope})", float(is_f[y & m].mean()))
            add("format", f"{f} share of other ({scope})", float(is_f[~y & m].mean()))
        ach = (fmt == "ACH").to_numpy() & m
        add("format", f"ACH precision ({scope})", float(y[ach].mean()))

    # candidate artifacts that are checked and expected not to separate the classes: decimal places, equal paid and received amounts
    paid = tx["amount_raw"].to_numpy()
    if raw_paid is not None:
        more2 = _decimals(raw_paid) > 2
        add("not_artifact", "share with more than 2 decimals, laundering", float(more2[y].mean()))
        add("not_artifact", "share with more than 2 decimals, other", float(more2[~y].mean()))
    eq = paid == tx["amount_recv_raw"].to_numpy()
    add("not_artifact", "paid equals received, laundering", float(eq[y].mean()))
    add("not_artifact", "paid equals received, other", float(eq[~y].mean()))
    add("not_artifact", "injected_defined", False)
    return rows


def rule_rows(metrics: dict[str, dict]) -> list[dict]:
    rows = []
    for key, m in metrics.items():
        name, variant = key.split("/")
        tag = "full_test" if variant == "default" else "tail_removed_test"
        for k in ("n_test", "n_pos_test", "ap", "auc", "precision", "recall", "f1", "threshold"):
            rows.append({"section": "rule_baselines", "item": f"{name} {k}", "split": tag, "value": m[k]})
    return rows


def load_raw_paid() -> pd.Series:
    """Amount Paid strings in ``raw_row`` order (column 8 of the CSV)."""
    from amlgnn.data import DATASETS

    s = pd.read_csv(DATASETS[DATASET].tx_csv, usecols=[7], header=None, skiprows=1, dtype=str, keep_default_na=False).iloc[:, 0]
    return s


def run(force: bool = False, n_boot: int = ev.N_BOOT) -> pd.DataFrame:
    tx = load_tx(DATASET, columns=COLS)
    acc = load_accounts(DATASET)
    start = tail_start(tx["ts"])
    raw_paid = load_raw_paid().iloc[tx["raw_row"].to_numpy()].reset_index(drop=True)
    rows = audit_rows(tx, acc, start, raw_paid=raw_paid)
    metrics = score_rules(tx, acc, start, force=force, n_boot=n_boot)
    rows += rule_rows(metrics)
    df = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / "audit_amlworld.csv", index=False, float_format="%.6g")
    return df


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n-boot", type=int, default=ev.N_BOOT)
    args = ap.parse_args(argv)
    df = run(force=args.force, n_boot=args.n_boot)
    print(df[~df["section"].isin(["daily"])].to_string(index=False))
    print(f"wrote {TABLES / 'audit_amlworld.csv'} ({len(df)} rows); artifacts in {artifacts_dir(DATASET)}")


if __name__ == "__main__":
    main()
