"""Inputs shared by the neural models.

* ``load_feature_matrix``: per-row feature matrix for chosen groups, NaN imputed with the train median
  (+ a missing flag per column that has NaN), standardised with train-split statistics (saved as JSON).
* ``TrainPlan`` / ``epoch_batches``: epoch composition (train positives, their pair-mates within
  +-30 days, 60,000 random train negatives re-drawn per epoch; positives and mates share a batch).
* ``validation_subset``: fixed val subset for early stopping (val positives, their pair-mates, 100,000 random
  val negatives, seeded).

Labels are read only here, only to compose training batches and the validation subset;
no feature, sampler or model reads ``y`` or ``injected``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from amlgnn import sanitize
from amlgnn.data import artifacts_dir

PAIR_WINDOW_MIN = 30 * 24 * 60  # +-30 days in minutes
N_TRAIN_NEG = 60_000
N_VAL_NEG = 100_000
VAL_SUBSET_SEED = 20261116


# --------------------------------------------------------------------------- features


def select_group_columns(columns, groups: str) -> list[str]:
    """Columns whose group prefix letter is in ``groups`` (``T``, ``B``, ``R``, ``G``; never ``P`` or ``X``)."""
    return [c for c in columns if c.split("_", 1)[0] in tuple(groups)]


def load_feature_matrix(dataset: str, view: str, groups: str, train_mask: np.ndarray,
                        cache: bool = True) -> tuple[np.ndarray, list[str]]:
    """(N, F) float32 matrix for ``groups`` plus the column names (missing flags get a ``_isna`` suffix).

    Statistics (median for imputation, mean/std for standardisation) come from the train rows only and are
    stored in ``artifacts/<dataset>/wp7_featstats_<view>_<groups>.json``.
    """
    d = artifacts_dir(dataset)
    f = pd.read_parquet(d / f"feat_{view}.parquet")
    cols = select_group_columns([c for c in f.columns if c != "row_id"], groups)
    if view == "SANITISED":
        sanitize.assert_clean(cols)
    stats_path = d / f"wp7_featstats_{view}_{groups}.json"
    stats = json.loads(stats_path.read_text()) if cache and stats_path.exists() else None
    fit = stats is None
    if fit:
        flag = [c for c in cols if not np.isfinite(f[c].to_numpy(np.float64)).all()]
        stats = {"columns": cols, "flag": flag, "median": {}, "mean": {}, "std": {},
                 "fitted_on": "train split rows only, no labels"}
    assert stats["columns"] == cols, "feature columns changed since the statistics were fitted"
    n = len(f)
    out = np.empty((n, len(cols) + len(stats["flag"])), dtype=np.float32)
    for j, c in enumerate(cols):
        v = f[c].to_numpy(np.float64)
        v = np.where(np.isfinite(v), v, np.nan)
        if fit:
            tr = v[train_mask]
            med = float(np.nanmedian(tr)) if np.isfinite(tr).any() else 0.0
            filled = np.where(np.isnan(v), med, v)
            mu, sd = float(filled[train_mask].mean()), float(filled[train_mask].std())
            stats["median"][c], stats["mean"][c], stats["std"][c] = med, mu, (sd if sd > 1e-9 else 1.0)
        filled = np.where(np.isnan(v), stats["median"][c], v)
        out[:, j] = ((filled - stats["mean"][c]) / stats["std"][c]).astype(np.float32)
    for k, c in enumerate(stats["flag"]):
        out[:, len(cols) + k] = (~np.isfinite(f[c].to_numpy(np.float64))).astype(np.float32)
    if fit and cache:
        stats_path.write_text(json.dumps(stats))
    return out, cols + [f"{c}_isna" for c in stats["flag"]]


# --------------------------------------------------------------------------- epoch composition


def pair_mates(pair_id: np.ndarray, ts_min: np.ndarray, y: np.ndarray, rows_in_split: np.ndarray) -> np.ndarray:
    """Rows of ``rows_in_split`` with ``y == 0`` on the pair of a positive of that split, within +-30 days of it."""
    r = rows_in_split
    pos = r[y[r] == 1]
    key_pos = np.sort(pair_id[pos].astype(np.int64) * (1 << 32) + ts_min[pos])
    cand = r[y[r] == 0]
    key = cand.astype(np.int64) * 0 + pair_id[cand].astype(np.int64) * (1 << 32) + ts_min[cand]
    if len(key_pos) == 0:
        return np.empty(0, np.int64)
    i = np.searchsorted(key_pos, key)
    ok = np.zeros(len(cand), dtype=bool)
    for j in (i - 1, i):
        jj = np.clip(j, 0, len(key_pos) - 1)
        same = (key_pos[jj] >> 32) == pair_id[cand]
        ok |= same & (np.abs((key_pos[jj] & 0xFFFFFFFF) - ts_min[cand]) <= PAIR_WINDOW_MIN)
    return cand[ok]


@dataclass
class TrainPlan:
    pos: np.ndarray        # train positives
    mates: np.ndarray      # train negatives on a positive's pair within +-30 days
    neg_pool: np.ndarray   # all train rows with y == 0
    pair_id: np.ndarray    # global array

    @classmethod
    def build(cls, y: np.ndarray, split: np.ndarray, pair_id: np.ndarray, ts_min: np.ndarray) -> TrainPlan:
        rows = np.flatnonzero(split == "train")
        return cls(pos=rows[y[rows] == 1], mates=pair_mates(pair_id, ts_min, y, rows),
                   neg_pool=rows[y[rows] == 0], pair_id=pair_id)


def epoch_batches(plan: TrainPlan, epoch: int, seed: int, batch_size: int, n_neg: int = N_TRAIN_NEG) -> list[np.ndarray]:
    """Batches for one epoch; a positive and its pair-mates (same ``pair_id``) land in the same batch."""
    rng = np.random.default_rng(seed * 100_003 + epoch)
    neg = rng.choice(plan.neg_pool, min(n_neg, len(plan.neg_pool)), replace=False)
    grouped = np.concatenate([plan.pos, plan.mates])
    neg = np.setdiff1d(neg, grouped, assume_unique=False)
    # units: one per pair_id among grouped rows; every random negative is its own unit
    g_pair = plan.pair_id[grouped]
    order = np.argsort(g_pair, kind="stable")
    grouped, g_pair = grouped[order], g_pair[order]
    cuts = np.flatnonzero(np.diff(g_pair)) + 1
    units = list(np.split(grouped, cuts)) + [neg[i:i + 1] for i in range(len(neg))]
    perm = rng.permutation(len(units))
    batches, cur, size = [], [], 0
    for u in perm:
        unit = units[u]
        if size and size + len(unit) > batch_size:
            batches.append(np.concatenate(cur))
            cur, size = [], 0
        cur.append(unit)
        size += len(unit)
        while size > batch_size:  # a unit larger than a batch is split
            whole = np.concatenate(cur)
            batches.append(whole[:batch_size])
            cur, size = [whole[batch_size:]], len(whole) - batch_size
    if cur:
        batches.append(np.concatenate(cur))
    return [rng.permutation(b) for b in batches]


def validation_subset(dataset: str, y: np.ndarray, split: np.ndarray, pair_id: np.ndarray, ts_min: np.ndarray,
                      n_neg: int = N_VAL_NEG, seed: int = VAL_SUBSET_SEED, cache: bool = True) -> np.ndarray:
    """Fixed validation subset: positives, their pair-mates, ``n_neg`` random negatives."""
    path = artifacts_dir(dataset) / "wp7_valsub.npy"
    if cache and path.exists():
        return np.load(path)
    rows = np.flatnonzero(split == "val")
    pos = rows[y[rows] == 1]
    mates = pair_mates(pair_id, ts_min, y, rows)
    rng = np.random.default_rng(seed)
    negs = rows[y[rows] == 0]
    chosen = rng.choice(negs, min(n_neg, len(negs)), replace=False)
    sub = np.unique(np.concatenate([pos, mates, chosen])).astype(np.int64)
    if cache:
        np.save(path, sub)
    return sub
