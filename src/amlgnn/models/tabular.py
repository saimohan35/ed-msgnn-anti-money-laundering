"""Tabular and rule baselines: LR, RF, XGBoost, LightGBM, MLP, legacy rule score.

All functions are pure over a feature frame ``F`` (rows aligned with ``tx``), a boolean/int label
vector ``y`` and a ``split`` array. Labels are used for fitting on the train split only; model
selection (early stopping, grid) uses the validation split only; the test split is only predicted.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

NEG_PER_FIT = 200_000
GRID = {
    "xgb": {"depth": (6, 8), "lr": (0.03, 0.1), "min_child": (20, 100)},
    "lgbm": {"depth": (31, 63), "lr": (0.03, 0.1), "min_child": (20, 100)},  # num_leaves for lgbm
}
MAX_ROUNDS = 2000
EARLY_STOP = 100

# Inputs of the legacy-style rule score (prefix = feature group letter).
LEGACY_RULE_INPUTS = (
    "B_src_amt_z",                # amount z-score vs the sender's own history
    "B_src_cnt_1d",               # sender events in the previous day (both roles; B has no out-only count)
    "G_src_outdeg_1d",            # distinct receivers in the previous day
    "G_src_passthru_1d_lratio",   # pass-through ratio
    "B_src_new_counterparty",     # new counterparty
)


# --------------------------------------------------------------------------- column selection


def select_columns(columns: Sequence[str], groups: str, drop_type: bool = False) -> list[str]:
    """Columns whose group letter is in ``groups`` (e.g. ``"TPB"``).

    ``drop_type`` removes sender/receiver type, all of P and the peer-group features (B_peer_*).
    """
    cols = [c for c in columns if c != "row_id" and c.split("_", 1)[0] in set(groups)]
    if drop_type:
        cols = [c for c in cols if not (c in ("T_src_is_merchant", "T_dst_is_merchant") or c.startswith(("P_", "B_peer_")))]
    return cols


def sample_train_index(y: np.ndarray, split: np.ndarray, seed: int, n_neg: int = NEG_PER_FIT) -> np.ndarray:
    """Train rows: all positives plus ``n_neg`` seeded negatives (sorted)."""
    tr = split == "train"
    pos = np.flatnonzero(tr & (y == 1))
    neg = np.flatnonzero(tr & (y == 0))
    rng = np.random.default_rng(seed)
    if len(neg) > n_neg:
        neg = rng.choice(neg, n_neg, replace=False)
    return np.sort(np.concatenate([pos, neg]))


# --------------------------------------------------------------------------- dense encoding (LR / RF / MLP)


@dataclass
class Dense:
    """Train-fitted encoder: categoricals -> one-hot (or codes), NaN -> train median, standardise, clip."""

    cols: list[str]
    cat_cols: list[str] = field(default_factory=list)
    num_cols: list[str] = field(default_factory=list)
    cats: dict[str, list] = field(default_factory=dict)
    median: np.ndarray | None = None
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    onehot: bool = True
    standardise: bool = True

    def fit(self, X: pd.DataFrame) -> "Dense":
        self.cat_cols = [c for c in self.cols if isinstance(X[c].dtype, pd.CategoricalDtype)]
        self.num_cols = [c for c in self.cols if c not in self.cat_cols]
        self.cats = {c: list(X[c].cat.categories) for c in self.cat_cols}
        num = X[self.num_cols].to_numpy(np.float32)
        self.median = np.nan_to_num(np.nanmedian(num, axis=0), nan=0.0)
        num = np.where(np.isnan(num), self.median, num)
        self.mean = num.mean(0)
        self.std = np.maximum(num.std(0), 1e-6)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        num = X[self.num_cols].to_numpy(np.float32)
        num = np.where(np.isnan(num), self.median, num)
        if self.standardise:
            num = np.clip((num - self.mean) / self.std, -10, 10)
        parts = [num]
        for c in self.cat_cols:
            codes = pd.Categorical(X[c], categories=self.cats[c]).codes.astype(np.int64)
            if self.onehot:
                oh = np.zeros((len(X), len(self.cats[c]) + 1), np.float32)  # last column = missing
                oh[np.arange(len(X)), np.where(codes < 0, len(self.cats[c]), codes)] = 1
                parts.append(oh)
            else:
                parts.append(codes[:, None].astype(np.float32))
        return np.concatenate(parts, axis=1).astype(np.float32)


# --------------------------------------------------------------------------- fit helpers


def _ap(y: np.ndarray, s: np.ndarray) -> float:
    return float(average_precision_score(y, s)) if y.sum() > 0 else 0.0


@dataclass
class FitResult:
    val_score: np.ndarray
    test_score: np.ndarray
    val_ap: float
    params: dict
    n_rounds: int | None = None
    model: object = None   # fitted tree model (xgb / lgbm only), kept for SHAP


def _split_rows(split: np.ndarray) -> dict[str, np.ndarray]:
    return {s: np.flatnonzero(split == s) for s in ("train", "val", "test")}


def fit_tree(kind: str, X: pd.DataFrame, y: np.ndarray, split: np.ndarray, params: dict, seed: int,
             n_neg: int = NEG_PER_FIT, max_rounds: int = MAX_ROUNDS, early_stop: int = EARLY_STOP) -> FitResult:
    """Fit XGBoost (``xgb``) or LightGBM (``lgbm``) on a negative-downsampled train set; early stop on val AP."""
    rows = _split_rows(split)
    tr = sample_train_index(y, split, seed, n_neg)
    Xtr, ytr = X.iloc[tr], y[tr]
    Xva, yva = X.iloc[rows["val"]], y[rows["val"]]
    spw = params.get("scale_pos_weight", 1.0)
    if kind == "xgb":
        import xgboost as xgb

        m = xgb.XGBClassifier(
            n_estimators=max_rounds, learning_rate=params["lr"], max_depth=params["depth"],
            min_child_weight=params["min_child"], subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            tree_method="hist", enable_categorical=True, eval_metric="aucpr", early_stopping_rounds=early_stop,
            random_state=seed, n_jobs=-1, verbosity=0,
        )
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        n_rounds = int(m.best_iteration) + 1
        val = m.predict_proba(Xva, iteration_range=(0, n_rounds))[:, 1]
        test = m.predict_proba(X.iloc[rows["test"]], iteration_range=(0, n_rounds))[:, 1]
    elif kind == "lgbm":
        import lightgbm as lgb

        m = lgb.LGBMClassifier(
            n_estimators=max_rounds, learning_rate=params["lr"], num_leaves=params["depth"],
            min_child_samples=params["min_child"], subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            scale_pos_weight=spw, random_state=seed, n_jobs=-1, verbose=-1,
        )
        m.fit(Xtr, ytr, eval_X=Xva, eval_y=yva, eval_metric="average_precision",
              callbacks=[lgb.early_stopping(early_stop, verbose=False)])
        n_rounds = int(m.best_iteration_)
        val = m.predict_proba(Xva, num_iteration=n_rounds)[:, 1]
        test = m.predict_proba(X.iloc[rows["test"]], num_iteration=n_rounds)[:, 1]
    else:
        raise ValueError(kind)
    return FitResult(val.astype(np.float32), test.astype(np.float32), _ap(yva, val), dict(params), n_rounds, m)


def select_tree_params(kind: str, X: pd.DataFrame, y: np.ndarray, split: np.ndarray, seed: int = 0,
                       n_neg: int = NEG_PER_FIT, log: Callable[[str], None] = print, **kw) -> dict:
    """Grid over depth/leaves x lr x min child, then ``scale_pos_weight`` on the best cell. Val AP decides."""
    g = GRID[kind]
    best, best_ap = None, -1.0
    for depth, lr, mc in itertools.product(g["depth"], g["lr"], g["min_child"]):
        p = {"depth": depth, "lr": lr, "min_child": mc, "scale_pos_weight": 1.0}
        r = fit_tree(kind, X, y, split, p, seed, n_neg, **kw)
        log(f"    grid {p} val_ap={r.val_ap:.4f} rounds={r.n_rounds}")
        if r.val_ap > best_ap:
            best, best_ap = p, r.val_ap
    ratio = n_neg / max(int(((split == "train") & (y == 1)).sum()), 1)
    for spw in sorted({float(np.sqrt(ratio)), float(ratio)}):
        p = {**best, "scale_pos_weight": round(spw, 2)}
        r = fit_tree(kind, X, y, split, p, seed, n_neg, **kw)
        log(f"    spw {p['scale_pos_weight']} val_ap={r.val_ap:.4f} rounds={r.n_rounds}")
        if r.val_ap > best_ap:
            best, best_ap = p, r.val_ap
    return {**best, "val_ap": best_ap}


def fit_lr(X: pd.DataFrame, y: np.ndarray, split: np.ndarray, seed: int, n_neg: int = NEG_PER_FIT,
           C: float = 1.0) -> FitResult:
    from sklearn.linear_model import LogisticRegression

    rows = _split_rows(split)
    tr = sample_train_index(y, split, seed, n_neg)
    enc = Dense(list(X.columns)).fit(X.iloc[tr])
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=seed)
    m.fit(enc.transform(X.iloc[tr]), y[tr])
    val = m.decision_function(enc.transform(X.iloc[rows["val"]]))
    test = m.decision_function(enc.transform(X.iloc[rows["test"]]))
    return FitResult(val.astype(np.float32), test.astype(np.float32), _ap(y[rows["val"]], val), {"C": C})


def fit_rf(X: pd.DataFrame, y: np.ndarray, split: np.ndarray, seed: int, n_neg: int = NEG_PER_FIT,
           n_trees: int = 500) -> FitResult:
    from sklearn.ensemble import RandomForestClassifier

    rows = _split_rows(split)
    tr = sample_train_index(y, split, seed, n_neg)
    enc = Dense(list(X.columns), onehot=False, standardise=False).fit(X.iloc[tr])
    m = RandomForestClassifier(n_estimators=n_trees, class_weight="balanced_subsample", min_samples_leaf=5,
                               n_jobs=-1, random_state=seed)
    m.fit(enc.transform(X.iloc[tr]), y[tr])
    val = m.predict_proba(enc.transform(X.iloc[rows["val"]]))[:, 1]
    test = m.predict_proba(enc.transform(X.iloc[rows["test"]]))[:, 1]
    return FitResult(val.astype(np.float32), test.astype(np.float32), _ap(y[rows["val"]], val), {"n_trees": n_trees})


def legacy_rule(X: pd.DataFrame, y: np.ndarray, split: np.ndarray, seed: int, n_neg: int = NEG_PER_FIT) -> tuple[FitResult, dict]:
    """``rule_legacy``: logistic regression over at most five standardised rule signals."""
    from sklearn.linear_model import LogisticRegression

    cols = list(LEGACY_RULE_INPUTS)
    assert len(cols) <= 5
    rows = _split_rows(split)
    tr = sample_train_index(y, split, seed, n_neg)
    enc = Dense(cols).fit(X.iloc[tr][cols])
    m = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
    m.fit(enc.transform(X.iloc[tr][cols]), y[tr])
    val = m.decision_function(enc.transform(X.iloc[rows["val"]][cols]))
    test = m.decision_function(enc.transform(X.iloc[rows["test"]][cols]))
    weights = dict(zip(cols, map(float, m.coef_[0])))
    return FitResult(val.astype(np.float32), test.astype(np.float32), _ap(y[rows["val"]], val), {"weights": weights}), weights


# --------------------------------------------------------------------------- MLP with focal loss


def focal_loss(logits, target, gamma: float = 2.0, alpha: float = 0.75):
    """Focal loss; ``alpha`` is the weight of the positive class."""
    import torch
    import torch.nn.functional as Fn

    bce = Fn.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    pt = target * p + (1 - target) * (1 - p)
    a = target * alpha + (1 - target) * (1 - alpha)
    return (a * (1 - pt) ** gamma * bce).mean()


def fit_mlp(X: pd.DataFrame, y: np.ndarray, split: np.ndarray, seed: int, device: str = "cpu", n_neg: int = NEG_PER_FIT,
            hidden: int = 128, epochs: int = 30, patience: int = 5, batch: int = 2048, lr: float = 1e-3) -> FitResult:
    """3-layer MLP trained with focal loss; a fresh seeded negative sample each epoch; early stop on val AP."""
    import torch
    from torch import nn

    from amlgnn.config import set_seed

    set_seed(seed)
    rows = _split_rows(split)
    enc = Dense(list(X.columns)).fit(X.iloc[sample_train_index(y, split, seed, n_neg)])
    Xva = torch.tensor(enc.transform(X.iloc[rows["val"]]), device=device)
    Xte = torch.tensor(enc.transform(X.iloc[rows["test"]]), device=device)
    yva = y[rows["val"]]
    d = Xva.shape[1]
    net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, hidden), nn.ReLU(),
                        nn.Dropout(0.1), nn.Linear(hidden, 1)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)

    def predict(Z) -> np.ndarray:
        net.eval()
        with torch.no_grad():
            return torch.cat([net(Z[i:i + 65536]).squeeze(1) for i in range(0, len(Z), 65536)]).cpu().numpy()

    best_ap, best_state, bad, best_ep = -1.0, None, 0, 0
    for ep in range(epochs):
        tr = sample_train_index(y, split, seed * 1000 + ep, n_neg)
        Xtr = torch.tensor(enc.transform(X.iloc[tr]), device=device)
        ytr = torch.tensor(y[tr], dtype=torch.float32, device=device)
        perm = torch.randperm(len(tr), device=device)
        net.train()
        for i in range(0, len(tr), batch):
            ix = perm[i:i + batch]
            opt.zero_grad()
            focal_loss(net(Xtr[ix]).squeeze(1), ytr[ix]).backward()
            opt.step()
        ap = _ap(yva, predict(Xva))
        if ap > best_ap:
            best_ap, bad, best_ep = ap, 0, ep
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return FitResult(predict(Xva).astype(np.float32), predict(Xte).astype(np.float32), best_ap,
                     {"hidden": hidden, "best_epoch": best_ep}, best_ep + 1)
