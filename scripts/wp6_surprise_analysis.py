"""Behaviour-model analysis: what does behavioural surprise say about laundering? (label-free score, labels only for scoring)

Writes results/tables/wp6_*.csv:
  wp6_loss.csv                next-event loss per split and head: model vs cohort-frequency vs unconditional
  wp6_surprise_sample.csv     mean / median total surprise of random train, val, test rows (label-free sample)
  wp6_surprise_val_dist.csv   quantiles of total surprise on val, normal vs laundering
  wp6_surprise_auc.csv        Stage A / Stage B AUC (val) of total and per-head surprise, three scores
  wp6_surprise_typology.csv   AUC (val) per typology: laundering rows of the typology vs backbone rows

AUCs are computed by ``amlgnn.evaluate.evaluate_scores`` (single scoring path); ``y`` and ``injected`` enter
only through that call. The cache is produced by a model trained on the train rows, so the train-vs-val loss
gap is reported as the in-sample check.

Run: ``uv run python scripts/wp6_surprise_analysis.py``
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from amlgnn import evaluate as ev_mod
from amlgnn import features
from amlgnn.config import REPO_ROOT
from amlgnn.data import artifacts_dir, load_accounts, load_tx
from amlgnn.models import behaviour as bh
from amlgnn.sequences import AccountEvents, acc_events_path

OUT = REPO_ROOT / "results" / "tables"
TX_COLS = ["row_id", "ts", "ts_min", "src", "dst", "amount", "fmt", "split", "pair_id"]
LAB_COLS = ["y", "injected", "comp_id", "typology"]


def _standardised(a: np.ndarray, train_rows: np.ndarray) -> np.ndarray:
    mu, sd = a[train_rows].mean(0), np.maximum(a[train_rows].std(0), 1e-6)
    return (a - mu) / sd


def auc_row(df: pd.DataFrame, score: np.ndarray, rows: np.ndarray | None = None) -> dict:
    """Stage A / B AUC and overall AP/AUC for ``score`` on ``df`` rows (``df`` = val split frame)."""
    d = df if rows is None else df.iloc[rows]
    f = d[["row_id", "y", "injected", "comp_id", "typology", "src_is_merchant"]].copy()
    f["score"] = (score if rows is None else score[rows]).astype(np.float32)
    m = ev_mod.evaluate_scores(f, f, n_boot=0)
    return {"stage_a_auc": m["stage_a"]["auc"], "stage_b_auc": m["stage_b"]["auc"], "auc": m["auc"], "ap": m["ap"]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="transxion")
    ap.add_argument("--n-sample", type=int, default=100_000)
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    art = artifacts_dir(args.dataset)

    tx = load_tx(args.dataset, columns=TX_COLS)
    lab = load_tx(args.dataset, columns=["row_id", *LAB_COLS])
    acc = load_accounts(args.dataset)
    ev = AccountEvents.load(acc_events_path(args.dataset, "SANITISED"))
    tok = bh.tokenise(tx, ev, acc["is_merchant"].to_numpy())
    n_tx = len(tx)
    split = tx["split"].astype(str).to_numpy()
    train_rows = np.flatnonzero(split == "train")
    val_rows = np.flatnonzero(split == "val")

    meta = json.loads((art / "beh_meta.json").read_text())
    heads = tuple(meta["heads"])
    s_src = np.load(art / "beh_surp_src.npy", mmap_mode="r")
    s_dst = np.load(art / "beh_surp_dst.npy", mmap_mode="r")
    model_h = np.asarray(s_src, np.float64) + np.asarray(s_dst, np.float64)  # (N, H) per head, both endpoints

    cid = features.cohort_ids(acc)
    names = sorted(cid.unique())
    ev_coh = pd.Categorical(cid, categories=names).codes.astype(np.int64)[tok.group]
    scores: dict[str, np.ndarray] = {"model": model_h}
    for name, groups in (("cohort_frequency", ev_coh), ("unconditional", None)):
        nll = bh.frequency_nll(tok, heads, groups, len(names))
        a, b = bh.scatter_endpoints(ev, nll, n_tx)
        scores[name] = _standardised(a.astype(np.float64), train_rows) + _standardised(b.astype(np.float64), train_rows)

    # ---- loss table
    loss_rows = []
    for s in ("train", "val", "test"):
        row = {"split": s, "scorer": "model", **{h: meta["next_event_loss_by_split"][s][h] for h in heads}}
        row["total"] = meta["next_event_loss_by_split"][s]["total"]
        loss_rows.append(row)
    code = {"train": 0, "val": 1, "test": 2}
    for name, groups in (("cohort_frequency", ev_coh), ("unconditional", None)):
        nll = bh.frequency_nll(tok, heads, groups, len(names))
        for s in ("train", "val", "test"):
            m = tok.split == code[s]
            r = {"split": s, "scorer": name, **{h: float(nll[m, j].mean()) for j, h in enumerate(heads)}}
            r["total"] = float(nll[m].sum(1).mean())
            loss_rows.append(r)
    loss = pd.DataFrame(loss_rows)
    loss.to_csv(OUT / "wp6_loss.csv", index=False)
    tr, va = (float(loss[(loss.scorer == "model") & (loss.split == s)]["total"].iloc[0]) for s in ("train", "val"))
    print(loss.round(4).to_string(index=False))
    print(f"in-sample check: val/train loss = {va / tr:.4f} ({'OVER 5%' if va > 1.05 * tr else 'within 5%'})")

    # ---- label-free sample of total surprise per split
    rng = np.random.default_rng(0)
    tot = {k: v.sum(1) for k, v in scores.items()}
    samp = []
    for s in ("train", "val", "test"):
        idx = rng.choice(np.flatnonzero(split == s), args.n_sample, replace=False)
        for k, v in tot.items():
            samp.append({"split": s, "scorer": k, "mean": float(v[idx].mean()), "median": float(np.median(v[idx]))})
    pd.DataFrame(samp).to_csv(OUT / "wp6_surprise_sample.csv", index=False)
    print(pd.DataFrame(samp).round(3).to_string(index=False))

    # ---- evaluation on val (labels enter through evaluate_scores only)
    merch = acc.set_index("acc")["is_merchant"].reindex(tx["src"].to_numpy()).fillna(False).to_numpy(bool)
    vdf = lab.iloc[val_rows].copy()
    vdf["src_is_merchant"] = merch[val_rows]
    vdf = vdf.reset_index(drop=True)
    y_val = vdf["y"].to_numpy().astype(bool)
    q = [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
    dist = pd.DataFrame({"quantile": q, **{
        f"{k}_{nm}": np.quantile(tot[k][val_rows][m], q)
        for k in tot for nm, m in (("normal", ~y_val), ("laundering", y_val))}})
    dist.to_csv(OUT / "wp6_surprise_val_dist.csv", index=False)

    rows = []
    for k, arr in scores.items():
        for j, h in enumerate([*heads, "total"]):
            sc = arr[:, j] if h != "total" else arr.sum(1)
            rows.append({"scorer": k, "head": h, **auc_row(vdf, sc[val_rows])})
    auc = pd.DataFrame(rows)
    auc.to_csv(OUT / "wp6_surprise_auc.csv", index=False)
    print(auc.round(4).to_string(index=False))

    # ---- by typology: typology laundering rows vs backbone rows (val)
    inj = vdf["injected"].to_numpy().astype(bool)
    typ = vdf["typology"].astype(str).to_numpy()
    trows = []
    for t in sorted(set(typ[y_val])):
        keep = np.flatnonzero((~inj) | (y_val & (typ == t)))
        for k, arr in scores.items():
            r = auc_row(vdf, arr.sum(1)[val_rows], keep)
            trows.append({"typology": t, "scorer": k, "n_pos": int((y_val & (typ == t)).sum()), "auc_vs_backbone": r["auc"]})
    pd.DataFrame(trows).to_csv(OUT / "wp6_surprise_typology.csv", index=False)
    print(pd.DataFrame(trows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
