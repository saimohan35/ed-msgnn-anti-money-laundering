"""Score the artefact rules through ``amlgnn.evaluate`` and regenerate the published-vs-rule table.

Rules are stateless flags and may look at the whole split; they are artifact rules, not detectors.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import yaml

from amlgnn import evaluate as ev
from amlgnn.config import REPO_ROOT, Config, make_run_dir
from amlgnn.data import load_accounts, load_tx

TABLES = REPO_ROOT / "results" / "tables"

RAW_RULES = ("rule_decimals_raw", "rule_zero_fee_raw", "rule_twin_second_raw")
SAN_RULES = ("rule_merchant_sender", "rule_twin_minute")

COLS = ["row_id", "split", "ts", "ts_min", "src", "dst", "pair_id", "amount_raw", "zero_fee", "injected", "y", "comp_id", "typology"]


def _dup_in_split(tx: pd.DataFrame, keys: list[str]) -> np.ndarray:
    return tx.duplicated(["split", *keys], keep=False).to_numpy()


def rule_scores(tx: pd.DataFrame, is_merchant: np.ndarray) -> dict[str, np.ndarray]:
    return {
        # injected is defined as "Amount Paid has > 2 decimals", so this rule is that definition (RAW)
        "rule_decimals_raw": tx["injected"].to_numpy(),
        "rule_zero_fee_raw": (tx["zero_fee"] & (tx["amount_raw"] > 10)).to_numpy(),
        # same second, same unordered pair (the audit definition), within a split
        "rule_twin_second_raw": _dup_in_split(tx, ["ts", "pair_id"]),
        # SANITISED: sender type, and another transaction on the same ORDERED pair in the same minute
        "rule_merchant_sender": is_merchant[tx["src"].to_numpy()],
        "rule_twin_minute": _dup_in_split(tx, ["ts_min", "src", "dst"]),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n-boot", type=int, default=ev.N_BOOT)
    args = ap.parse_args(argv)

    tx = load_tx("transxion", columns=COLS)
    acc = load_accounts("transxion")
    merch = acc.set_index("acc")["is_merchant"].reindex(range(int(acc["acc"].max()) + 1)).fillna(False).to_numpy(bool)
    scores = rule_scores(tx, merch)

    for name, flag in scores.items():
        view = "RAW" if name in RAW_RULES else "SANITISED"
        cfg = Config(wp="wp2", model=name, view=view, variant="default", seed=0)
        rd = make_run_dir(cfg, force=args.force)
        if rd.skip:
            print(f"skip {cfg.run_id} (metrics.json exists)")
            continue
        for split in ("val", "test"):
            m = (tx["split"] == split).to_numpy()
            pd.DataFrame({"row_id": tx["row_id"].to_numpy()[m], "score": flag[m].astype(np.float32)}).to_parquet(
                rd.path / f"preds_{split}.parquet", index=False
            )
        met = ev.score_run(rd.path, tx=tx.assign(), accounts=acc, n_boot=args.n_boot)
        print(f"{cfg.run_id}: ap={met['ap']:.4f} auc={met['auc']:.4f} P={met['precision']:.3f} R={met['recall']:.3f} F1={met['f1']:.3f}")

    write_published_vs_rule()


def write_published_vs_rule() -> None:
    pub = yaml.safe_load((REPO_ROOT / "configs" / "published_transxion.yaml").read_text(encoding="utf-8"))
    rows = [{"model": k, "source": pub["source"], **v} for k, v in pub["models"].items()]
    for name, view in [(n, "raw") for n in RAW_RULES] + [(n, "sanitised") for n in SAN_RULES]:
        mp = REPO_ROOT / "results" / "runs" / f"wp2_{name}_{view}_default_s0" / "metrics.json"
        m = pd.read_json(mp, typ="series")
        rows.append({"model": name.replace("rule_", "rule:"), "source": f"this work, amlgnn.evaluate (test, {view.upper()})",
                     "auc": m["auc"], "ap": m["ap"], "f1": m["f1"]})
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(TABLES / "audit_published_vs_rule.csv", index=False, float_format="%.6g")
    print("wrote results/tables/audit_published_vs_rule.csv")


if __name__ == "__main__":
    main()
