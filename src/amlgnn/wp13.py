"""AMLWorld helpers: score a trained AMLWorld run on the tail-removed test split and build the results table.

Every AMLWorld model is scored twice: variant ``default`` on the full test split and variant
``notail`` on the test rows up to the last calendar day with at least ``MIN_DAY_TX`` transactions. The
``notail`` run directory is derived from the ``default`` one: same config except ``variant``, predictions
restricted to the kept rows. Nothing is retrained and ``amlgnn.evaluate`` does all the scoring.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from amlgnn import evaluate as ev
from amlgnn.audit_amlworld import MIN_DAY_TX, tail_mask, tail_start
from amlgnn.config import config_from_dict, make_run_dir

DATASET = "amlworld"


def is_amlworld(dataset: str) -> bool:
    return dataset == DATASET


def score_notail(default_dir: str | Path, tx: pd.DataFrame, acc: pd.DataFrame, n_boot: int = ev.N_BOOT,
                 force: bool = False, min_day_tx: int = MIN_DAY_TX) -> dict:
    """Derive and score the ``notail`` run of ``default_dir`` (needs ``ts`` in ``tx``). Idempotent."""
    default_dir = Path(default_dir)
    cfg = yaml.safe_load((default_dir / "config.yaml").read_text(encoding="utf-8"))
    cfg["variant"] = "notail"
    rd = make_run_dir(config_from_dict(cfg), force=force)
    if rd.skip:
        return json.loads((rd.path / "metrics.json").read_text(encoding="utf-8"))
    in_tail = tail_mask(tx, tail_start(tx["ts"], min_day_tx))
    keep_ids = tx["row_id"].to_numpy()[~in_tail]
    for split in ("val", "test"):
        p = pd.read_parquet(default_dir / f"preds_{split}.parquet")
        p[p["row_id"].isin(keep_ids)].to_parquet(rd.path / f"preds_{split}.parquet", index=False)
    return ev.score_run(rd.path, tx=tx.loc[~in_tail], accounts=acc, n_boot=n_boot)


def fmt_metrics(m: dict) -> str:
    """One-line summary that survives undefined (None) metrics such as Stage B."""
    return f"ap={m['ap']:.4f} auc={m['auc']:.4f} f1={m['f1']:.3f} recall@0.5%={m['recall@0.5%']:.3f}"


# --------------------------------------------------------------------------- published numbers

# Quoted from the papers in ref/literature review/. All values are as printed there.
PUBLISHED = [
    # Multi-GNN paper (arXiv 2306.11586v3), Table 2, "AML Small HI", minority-class F1 (%), mean over runs.
    # 60-20-20 temporal split of the transactions; F1 only (no AP/AUC reported).
    {"source": "Egressy et al. 2024 (Multi-GNN), Table 2, AML Small HI", "model": "LightGBM+GFs", "f1": 0.6286},
    {"source": "Egressy et al. 2024 (Multi-GNN), Table 2, AML Small HI", "model": "XGBoost+GFs", "f1": 0.6323},
    {"source": "Egressy et al. 2024 (Multi-GNN), Table 2, AML Small HI", "model": "GIN", "f1": 0.2870},
    {"source": "Egressy et al. 2024 (Multi-GNN), Table 2, AML Small HI", "model": "PNA", "f1": 0.5677},
    {"source": "Egressy et al. 2024 (Multi-GNN), Table 2, AML Small HI", "model": "Multi-GIN", "f1": 0.5715},
    {"source": "Egressy et al. 2024 (Multi-GNN), Table 2, AML Small HI", "model": "Multi-GIN+EU", "f1": 0.6479},
    {"source": "Egressy et al. 2024 (Multi-GNN), Table 2, AML Small HI", "model": "Multi-PNA", "f1": 0.6459},
    {"source": "Egressy et al. 2024 (Multi-GNN), Table 2, AML Small HI", "model": "Multi-PNA+EU", "f1": 0.6816},
    # TransXion paper (arXiv 2604.17420v2), Tables 2 and 3, row "AMLWorld". The paper does not say which AMLWorld
    # variant (HI/LI, Small/Medium) it used nor how F1 is defined; chronological 6:2:2 split, edge features only.
    {"source": "TransXion paper, Table 2, AMLWorld (variant not stated)", "model": "LightGBM", "auc": 0.8549, "ap": 0.1369, "f1": 0.2569},
    {"source": "TransXion paper, Table 2, AMLWorld (variant not stated)", "model": "XGBoost", "auc": 0.9631, "ap": 0.3761, "f1": 0.4046},
    {"source": "TransXion paper, Table 3, AMLWorld (variant not stated)", "model": "Multi-GIN", "auc": 0.986481, "ap": 0.638040, "f1": 0.636644},
    {"source": "TransXion paper, Table 3, AMLWorld (variant not stated)", "model": "Multi-GIN+EU", "auc": 0.982223, "ap": 0.504771, "f1": 0.652040},
    {"source": "TransXion paper, Table 3, AMLWorld (variant not stated)", "model": "Multi-PNA", "auc": 0.982513, "ap": 0.630889, "f1": 0.627935},
    {"source": "TransXion paper, Table 3, AMLWorld (variant not stated)", "model": "Multi-PNA+EU", "auc": 0.985354, "ap": 0.672263, "f1": 0.709499},
    {"source": "TransXion paper, Table 3, AMLWorld (variant not stated)", "model": "Multi-GAT", "auc": 0.978961, "ap": 0.395064, "f1": 0.451544},
]

PROTOCOL_NOTE = (
    "Protocol differences. This work: HI-Small, 60/20/20 split by time on the transaction table; every model is "
    "scored by amlgnn.evaluate on the full test split ('default') and on the test rows up to the last day with at "
    "least 10,000 transactions ('notail', the cross-model comparison); F1 is the minority-class F1 at the threshold "
    "that maximises F1 on validation; SANITISED inputs with currency-standardised amounts and no profiles. "
    "Multi-GNN: AML Small HI, 60-20-20 temporal split, minority-class F1 only, graph-mining features for the GBT rows, "
    "no time-tail handling is described in the text read here, and the threshold rule is not stated there. "
    "TransXion paper: AMLWorld variant not stated, chronological 6:2:2 split, edge features only, F1 definition "
    "and threshold rule not stated. Published rows are therefore reference points, not like-for-like baselines."
)

TABLE_METRICS = ["ap", "auc", "f1", "recall@0.5%", "recall@fpr1%", "case_level.recall@0.5%"]
MODEL_ORDER = ["rule_ach", "rule_tail", "xgb_edge", "lgbm_all", "multi_pna", "seq_pretrained", "edmsgnn_nosem",
               "edmsgnn_nosem_surp_none"]


def results_table(runs_dir: str | Path, digits: int = 3) -> pd.DataFrame:
    """Our AMLWorld rows (mean ± std over seeds, per variant) followed by the published rows."""
    runs = ev.collect_runs(runs_dir)
    runs = runs[runs["dataset"] == DATASET]
    if runs.empty:
        raise SystemExit("no scored AMLWorld runs found")
    metrics = [m for m in TABLE_METRICS if m in runs.columns]
    tab = ev.format_table(ev.aggregate(runs, metrics), metrics, digits=digits)
    tab["source"] = "this work"
    rank = {m: i for i, m in enumerate(MODEL_ORDER)}
    tab = tab.assign(_o=tab["model"].map(rank).fillna(len(rank)), _v=(tab["variant"] != "notail").astype(int))
    tab = tab.sort_values(["_v", "_o", "model"]).drop(columns=["_o", "_v"]).reset_index(drop=True)
    pub_rows = []
    for r in PUBLISHED:
        row = {"source": r["source"], "dataset": "amlworld (published)", "model": r["model"], "variant": "published",
               "n_seeds": "–"}
        for m in metrics:
            row[m] = f"{r[m]:.{digits}f}" if m in r else "–"
        pub_rows.append(row)
    cols = ["source", "dataset", "model", "variant", "n_seeds", *metrics]
    return pd.concat([tab.reindex(columns=cols), pd.DataFrame(pub_rows).reindex(columns=cols)], ignore_index=True)
