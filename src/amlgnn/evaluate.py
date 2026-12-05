"""Single scoring path for every model.

``score_run(run_dir)`` joins ``preds_{val,test}.parquet`` with ``tx.parquet`` and writes
``metrics.json``. Nothing else in the repository computes headline metrics.

Conventions
-----------
* Ranking: score descending; ties broken by a fixed hash of ``row_id`` (never by label).
* AP and AUC treat tied scores as one threshold (same convention as scikit-learn), so a
  binary rule scores AP = precision of the flagged set. They are computed by the weighted
  routine below, which is also what the bootstrap uses; tests compare it to scikit-learn.
* Threshold tau = argmax F1 on val (first maximum in descending-score order); a row is
  predicted positive when ``score >= tau``.
* Top-k selects exactly ``ceil(frac * n_test)`` rows by the tie-broken ranking.
* ``injected`` is used here only (Stage A/B). The person-sender stratum keeps tau and the
  top-k cut from the full split.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from amlgnn.config import REPO_ROOT

K_FRACS: tuple[float, ...] = (0.001, 0.005, 0.01)
FPRS: tuple[float, ...] = (0.001, 0.01)
COST_RATIOS: tuple[float, ...] = (10, 50, 100)
N_BOOT = 1000
TIE_SEED = 20241115  # fixed; tie order never depends on labels or on the bootstrap seed

TX_COLUMNS = ["row_id", "split", "y", "injected", "src", "comp_id", "typology"]


# --------------------------------------------------------------------------- ranking


def _tie_key(row_id: np.ndarray, seed: int = TIE_SEED) -> np.ndarray:
    """splitmix64 hash of ``row_id``: a label-free, reproducible tie-break key."""
    with np.errstate(over="ignore"):
        z = row_id.astype(np.uint64) + np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def rank_order(score: np.ndarray, row_id: np.ndarray) -> np.ndarray:
    """Indices that sort rows by score descending, ties by ``row_id`` hash."""
    return np.lexsort((_tie_key(np.asarray(row_id)), -np.asarray(score, dtype=np.float64)))


def _group_ends(s_sorted: np.ndarray) -> np.ndarray:
    """Index of the last element of each run of equal scores (``s_sorted`` is descending)."""
    if len(s_sorted) == 0:
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero(np.r_[s_sorted[1:] != s_sorted[:-1], True])


def _nan_to_none(x):
    if isinstance(x, dict):
        return {str(k): _nan_to_none(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_nan_to_none(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _lab(frac: float) -> str:
    """'0.5%' for 0.005."""
    return f"{round(frac * 100, 6):g}%"


# --------------------------------------------------------------------------- weighted curves


class _Sub:
    """A row subset (given in ranked order) with a binary target; weighted AP / AUC."""

    def __init__(self, s_sorted: np.ndarray, mask: np.ndarray, target: np.ndarray):
        self.idx = np.flatnonzero(mask)
        self.tgt = target[self.idx].astype(bool)
        self.ends = _group_ends(s_sorted[self.idx])

    def curves(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ws = w[self.idx]
        ctp = np.cumsum(ws * self.tgt)[self.ends]
        cfp = np.cumsum(ws * ~self.tgt)[self.ends]
        return ctp, cfp

    def ap(self, w: np.ndarray) -> float:
        ctp, cfp = self.curves(w)
        if len(ctp) == 0 or ctp[-1] <= 0:
            return float("nan")
        denom = ctp + cfp
        prec = np.divide(ctp, denom, out=np.zeros_like(ctp), where=denom > 0)
        return float((np.diff(ctp, prepend=0.0) / ctp[-1] * prec).sum())

    def auc(self, w: np.ndarray) -> float:
        ctp, cfp = self.curves(w)
        if len(ctp) == 0 or ctp[-1] <= 0 or cfp[-1] <= 0:
            return float("nan")
        tpr, fpr = ctp / ctp[-1], cfp / cfp[-1]
        return float((np.diff(fpr, prepend=0.0) * (tpr + np.r_[0.0, tpr[:-1]]) / 2).sum())

    def recall_at_fpr(self, w: np.ndarray, f: float) -> float:
        ctp, cfp = self.curves(w)
        if len(ctp) == 0 or ctp[-1] <= 0 or cfp[-1] <= 0:
            return float("nan")
        j = np.searchsorted(cfp / cfp[-1], f, side="right") - 1
        return float(ctp[j] / ctp[-1]) if j >= 0 else 0.0


def _fbeta(tp: float, fp: float, fn: float, beta: float = 1.0) -> float:
    b2 = beta * beta
    den = (1 + b2) * tp + b2 * fn + fp
    return float((1 + b2) * tp / den) if den > 0 else 0.0


def _mcc(tp: float, fp: float, fn: float, tn: float) -> float:
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / den) if den > 0 else 0.0


def _val_thresholds(val_score: np.ndarray, val_y: np.ndarray, cost_ratios: Sequence[float]) -> tuple[float, dict]:
    """tau = argmax F1 on val, and one cost-minimising threshold per c_fn:c_fp ratio."""
    s = np.asarray(val_score, dtype=np.float64)
    y = np.asarray(val_y).astype(bool)
    if y.sum() == 0:
        raise ValueError("val split has no positives; cannot choose a threshold")
    o = np.argsort(-s, kind="stable")
    s, y = s[o], y[o]
    ends = _group_ends(s)
    tp = np.cumsum(y)[ends].astype(np.float64)
    fp = (ends + 1) - tp
    fn = y.sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    tau = float(s[ends][int(np.argmax(f1))])
    costs = {}
    for r in cost_ratios:
        c = r * fn + fp  # c_fn = r, c_fp = 1
        none_cost = r * y.sum()  # flag nothing
        j = int(np.argmin(c))
        costs[r] = float(s[ends][j]) if c[j] < none_cost else float("inf")
    return tau, costs


# --------------------------------------------------------------------------- scorer


class _Scorer:
    """All test-side metrics for one run, as functions of integer row weights.

    Weights are indexed in canonical order (test rows sorted by ``row_id``); all-ones weights
    give the point estimates, bootstrap counts give resamples.
    """

    def __init__(
        self,
        val: pd.DataFrame,
        test: pd.DataFrame,
        k_fracs: Sequence[float] = K_FRACS,
        fprs: Sequence[float] = FPRS,
        cost_ratios: Sequence[float] = COST_RATIOS,
    ):
        test = test.sort_values("row_id", kind="stable").reset_index(drop=True)
        self.row_id = test["row_id"].to_numpy()
        self.n = len(test)
        score = test["score"].to_numpy(np.float32).astype(np.float64)
        self.order = rank_order(score, self.row_id)
        o = self.order
        self.s = score[o]
        self.y = test["y"].to_numpy().astype(bool)[o]
        self.inj = test["injected"].to_numpy().astype(bool)[o]
        self.person = ~test["src_is_merchant"].to_numpy().astype(bool)[o]
        comp = test["comp_id"].to_numpy()[o]
        typ = test["typology"].astype(str).to_numpy()[o]
        self.k_fracs, self.fprs, self.cost_ratios = tuple(k_fracs), tuple(fprs), tuple(cost_ratios)
        self.ks = {f: int(math.ceil(round(f * self.n, 9))) for f in self.k_fracs}

        self.tau, self.cost_tau = _val_thresholds(
            val["score"].to_numpy(np.float32).astype(np.float64), val["y"].to_numpy(), self.cost_ratios
        )
        self.pred = self.s >= self.tau

        allm = np.ones(self.n, bool)
        self.sub = {
            "all": _Sub(self.s, allm, self.y),
            "A": _Sub(self.s, allm, self.inj),
            "B": _Sub(self.s, self.inj, self.y),
            "p_all": _Sub(self.s, self.person, self.y),
            "p_A": _Sub(self.s, self.person, self.inj),
            "p_B": _Sub(self.s, self.person & self.inj, self.y),
        }

        # case level: rank position of the best-ranked test laundering row of each component
        rank = np.arange(self.n)
        m = self.y & (comp >= 0)
        df = pd.DataFrame({"comp": comp[m], "rank": rank[m], "typ": typ[m]})
        g = df.groupby("comp").agg(rank=("rank", "min"), typ=("typ", "first"))
        self.case_rank = g["rank"].to_numpy()
        self.case_typ = g["typ"].to_numpy()

        self._fn: dict[str, Callable[[np.ndarray], float]] = {}
        self._register()

    # ---- helpers on ranked arrays
    def _tp_fp_fn_tn(self, w: np.ndarray, pred: np.ndarray, sel: np.ndarray | None = None) -> tuple[float, ...]:
        y, p = self.y, pred
        if sel is not None:
            w = w * sel
        tp = float((w * (p & y)).sum())
        fp = float((w * (p & ~y)).sum())
        fn = float((w * (~p & y)).sum())
        tn = float((w * (~p & ~y)).sum())
        return tp, fp, fn, tn

    def _topk_tp(self, w: np.ndarray, k: int, flag: np.ndarray) -> float:
        """Weighted count of ``flag`` rows among the top-k weighted units (partial last unit)."""
        cw = np.cumsum(w)
        j = int(np.searchsorted(cw, k, side="left"))
        cf = np.cumsum(w * flag)
        prev_w = cw[j - 1] if j > 0 else 0.0
        tp = cf[j - 1] if j > 0 else 0.0
        if j < len(w):
            tp += (k - prev_w) * float(flag[j])
        return float(tp)

    def _register(self) -> None:
        fn = self._fn
        fn["ap"] = lambda w: self.sub["all"].ap(w)
        fn["auc"] = lambda w: self.sub["all"].auc(w)
        fn["f1"] = lambda w: _fbeta(*self._tp_fp_fn_tn(w, self.pred)[:3])
        fn["stage_a_ap"] = lambda w: self.sub["A"].ap(w)
        fn["stage_a_auc"] = lambda w: self.sub["A"].auc(w)
        fn["stage_b_ap"] = lambda w: self.sub["B"].ap(w)
        fn["stage_b_auc"] = lambda w: self.sub["B"].auc(w)
        fn["person_ap"] = lambda w: self.sub["p_all"].ap(w)
        fn["person_auc"] = lambda w: self.sub["p_all"].auc(w)
        fn["person_f1"] = lambda w: _fbeta(*self._tp_fp_fn_tn(w, self.pred, self.person)[:3])
        fn["person_stage_a_ap"] = lambda w: self.sub["p_A"].ap(w)
        fn["person_stage_b_auc"] = lambda w: self.sub["p_B"].auc(w)
        for f, k in self.ks.items():
            lab = _lab(f)
            fn[f"recall@{lab}"] = lambda w, k=k: self._topk_tp(w, k, self.y) / max((w * self.y).sum(), 1e-300)
            fn[f"precision@{lab}"] = lambda w, k=k: self._topk_tp(w, k, self.y) / k
            fn[f"person_recall@{lab}"] = lambda w, k=k: (
                self._topk_tp(w, k, self.y & self.person) / max((w * self.y * self.person).sum(), 1e-300)
            )
        for f in self.fprs:
            fn[f"recall@fpr{_lab(f)}"] = lambda w, f=f: self.sub["all"].recall_at_fpr(w, f)

    def value(self, name: str, w: np.ndarray | None = None) -> float:
        """Metric ``name`` under canonical-order weights ``w`` (default: all ones)."""
        if name not in self._fn:
            raise KeyError(f"unknown metric {name!r}; known: {sorted(self._fn)}")
        ws = np.ones(self.n) if w is None else np.asarray(w, dtype=np.float64)[self.order]
        return float(self._fn[name](ws))

    # ---- point report
    def _threshold_block(self, w: np.ndarray, pred: np.ndarray, sel: np.ndarray | None = None) -> dict:
        tp, fp, fn, tn = self._tp_fp_fn_tn(w, pred, sel)
        return {
            "precision": tp / (tp + fp) if tp + fp > 0 else 0.0,
            "recall": tp / (tp + fn) if tp + fn > 0 else 0.0,
            "f1": _fbeta(tp, fp, fn), "f2": _fbeta(tp, fp, fn, 2.0), "mcc": _mcc(tp, fp, fn, tn),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        }

    def case_level(self, case_idx: np.ndarray | None = None) -> dict:
        rank = self.case_rank if case_idx is None else self.case_rank[case_idx]
        typ = self.case_typ if case_idx is None else self.case_typ[case_idx]
        out: dict = {"n_cases": int(len(rank))}
        for f, k in self.ks.items():
            hit = rank < k
            out[f"recall@{_lab(f)}"] = float(hit.mean()) if len(hit) else float("nan")
        by: dict = {}
        for t in sorted(set(typ.tolist())):
            m = typ == t
            by[t] = {"n_cases": int(m.sum()), **{f"recall@{_lab(f)}": float((rank[m] < k).mean()) for f, k in self.ks.items()}}
        out["by_typology"] = by
        return out

    def report(self) -> dict:
        w = np.ones(self.n)
        ws = w  # ranked order equals canonical order for all-ones
        n_pos = int(self.y.sum())
        out: dict = {
            "n_test": self.n, "n_pos_test": n_pos, "threshold": self.tau,
            "ap": self.value("ap"), "auc": self.value("auc"),
            **self._threshold_block(ws, self.pred),
        }
        for f in self.ks:
            lab = _lab(f)
            out[f"recall@{lab}"] = self.value(f"recall@{lab}")
            out[f"precision@{lab}"] = self.value(f"precision@{lab}")
        for f in self.fprs:
            out[f"recall@fpr{_lab(f)}"] = self.value(f"recall@fpr{_lab(f)}")
        out["stage_a"] = {"ap": self.value("stage_a_ap"), "auc": self.value("stage_a_auc")}
        out["stage_b"] = {"ap": self.value("stage_b_ap"), "auc": self.value("stage_b_auc")}
        pb = self._threshold_block(ws, self.pred, self.person)
        out["person_sender"] = {
            "n_test": int(self.person.sum()), "n_pos_test": int((self.y & self.person).sum()),
            "ap": self.value("person_ap"), "auc": self.value("person_auc"),
            "f1": pb["f1"], "precision": pb["precision"], "recall": pb["recall"],
            **{f"recall@{_lab(f)}": self.value(f"person_recall@{_lab(f)}") for f in self.ks},
            "stage_a_ap": self.value("person_stage_a_ap"), "stage_b_auc": self.value("person_stage_b_auc"),
        }
        out["case_level"] = self.case_level()
        cost = {}
        for r, tau_r in self.cost_tau.items():
            pred = self.s >= tau_r
            tp, fp, fn, _ = self._tp_fp_fn_tn(np.ones(self.n), pred)
            cost[f"{r:g}"] = {"threshold": tau_r, "fn": int(fn), "fp": int(fp), "cost": float(r * fn + fp)}
        out["cost"] = cost
        return out


# --------------------------------------------------------------------------- bootstrap

BOOT_METRICS = ("ap", "f1", "recall@0.5%", "stage_b_auc", "person_ap")


def _boot_weights(rng: np.random.Generator, n: int) -> np.ndarray:
    return np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)


def _interval(vals: np.ndarray) -> list[float]:
    v = vals[np.isfinite(vals)]
    if len(v) == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def bootstrap_intervals(sc: _Scorer, n_boot: int, seed: int, metrics: Iterable[str] = BOOT_METRICS) -> dict:
    """95% percentile intervals; test rows resampled, case-level metrics resample components."""
    metrics = [m for m in metrics if m in sc._fn]
    rng = np.random.default_rng(seed)
    draws = {m: np.empty(n_boot) for m in metrics}
    for b in range(n_boot):
        w = _boot_weights(rng, sc.n)[sc.order]
        for m in metrics:
            draws[m][b] = sc._fn[m](w)
    out = {m: _interval(v) for m, v in draws.items()}
    nc = len(sc.case_rank)
    if nc:
        idx = rng.integers(0, nc, (n_boot, nc))
        for f, k in sc.ks.items():
            out[f"case_recall@{_lab(f)}"] = _interval((sc.case_rank[idx] < k).mean(axis=1))
    return out


# --------------------------------------------------------------------------- public API


def evaluate_scores(
    val: pd.DataFrame,
    test: pd.DataFrame,
    *,
    k_fracs: Sequence[float] = K_FRACS,
    fprs: Sequence[float] = FPRS,
    cost_ratios: Sequence[float] = COST_RATIOS,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> dict:
    """Pure metric computation.

    ``val``: ``row_id, score, y``. ``test``: ``row_id, score, y, injected, src_is_merchant,
    comp_id, typology``.
    """
    sc = _Scorer(val, test, k_fracs, fprs, cost_ratios)
    out = sc.report()
    out["n_boot"] = n_boot
    out["seed"] = seed
    out["bootstrap"] = bootstrap_intervals(sc, n_boot, seed) if n_boot > 0 else {}
    return _nan_to_none(out)


def _read_preds(run_dir: Path, split: str, expected_ids: np.ndarray) -> pd.DataFrame:
    p = pd.read_parquet(run_dir / f"preds_{split}.parquet")
    if set(p.columns) != {"row_id", "score"}:
        raise ValueError(f"preds_{split}.parquet must have exactly row_id, score; got {list(p.columns)}")
    if p["row_id"].duplicated().any():
        raise ValueError(f"preds_{split}.parquet has duplicate row_id")
    if p["score"].isna().any() or not np.isfinite(p["score"].to_numpy(np.float64)).all():
        raise ValueError(f"preds_{split}.parquet has NaN or infinite scores")
    if len(p) != len(expected_ids) or not np.array_equal(np.sort(p["row_id"].to_numpy()), expected_ids):
        raise ValueError(f"preds_{split}.parquet must cover exactly the {len(expected_ids)} {split} rows")
    return p


def _load_inputs(run_dir: Path, tx: pd.DataFrame | None, accounts: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    from amlgnn.data import load_accounts, load_tx

    run_dir = Path(run_dir)
    cfg_path = run_dir / "config.yaml"
    dataset = "transxion"
    if cfg_path.exists():
        dataset = (yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}).get("dataset", dataset)
    if tx is None:
        tx = load_tx(dataset, columns=TX_COLUMNS)
    if accounts is None:
        accounts = load_accounts(dataset)
    merch = accounts.set_index("acc")["is_merchant"]
    frames = {}
    for split in ("val", "test"):
        t = tx[tx["split"] == split]
        ids = np.sort(t["row_id"].to_numpy())
        p = _read_preds(run_dir, split, ids)
        d = t.merge(p, on="row_id", how="inner", validate="one_to_one")
        d["src_is_merchant"] = merch.reindex(d["src"].to_numpy()).fillna(False).to_numpy(bool)
        frames[split] = d
    return frames["val"], frames["test"]


def score_run(
    run_dir: str | Path,
    tx: pd.DataFrame | None = None,
    accounts: pd.DataFrame | None = None,
    n_boot: int = N_BOOT,
    seed: int = 0,
    write: bool = True,
    **kw,
) -> dict:
    """Score ``run_dir`` and write ``metrics.json``. ``tx`` / ``accounts`` may be injected (tests)."""
    run_dir = Path(run_dir)
    val, test = _load_inputs(run_dir, tx, accounts)
    metrics = evaluate_scores(val, test, n_boot=n_boot, seed=seed, **kw)
    if write:
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def paired_bootstrap(
    run_a: str | Path,
    run_b: str | Path,
    metric: str,
    tx: pd.DataFrame | None = None,
    accounts: pd.DataFrame | None = None,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> dict:
    """Difference ``metric(a) - metric(b)`` on the test split with the same resampled rows.

    Metric names: ``ap, auc, f1, recall@0.5%, precision@1%, stage_b_auc, person_ap, ...``
    (anything in ``_Scorer._fn``). Returns point values, the difference and a 95% interval.
    """
    scs = []
    for rd in (run_a, run_b):
        val, test = _load_inputs(Path(rd), tx, accounts)
        scs.append(_Scorer(val, test))
    a, b = scs
    if not np.array_equal(a.row_id, b.row_id):
        raise ValueError("runs score different test rows")
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        w = _boot_weights(rng, a.n)
        diffs[i] = a.value(metric, w) - b.value(metric, w)
    va, vb = a.value(metric), b.value(metric)
    lo, hi = _interval(diffs)
    return _nan_to_none({"metric": metric, "a": va, "b": vb, "diff": va - vb, "lo": lo, "hi": hi, "n_boot": n_boot})


# --------------------------------------------------------------------------- tables


def flatten(d: dict, prefix: str = "") -> dict[str, float]:
    out: dict = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (int, float)) or v is None:
            out[key] = np.nan if v is None else v
    return out


def collect_runs(runs_dir: str | Path) -> pd.DataFrame:
    """One row per run that has ``metrics.json``: config identity columns + flattened metrics."""
    rows = []
    for d in sorted(Path(runs_dir).glob("*/")):
        mp, cp = d / "metrics.json", d / "config.yaml"
        if not (mp.exists() and cp.exists()):
            continue
        cfg = yaml.safe_load(cp.read_text(encoding="utf-8"))
        m = json.loads(mp.read_text(encoding="utf-8"))
        rows.append({
            "run_id": d.name, "wp": cfg.get("wp"), "model": cfg.get("model"), "view": cfg.get("view"),
            "variant": cfg.get("variant"), "dataset": cfg.get("dataset"), "seed": cfg.get("seed"), **flatten(m),
        })
    return pd.DataFrame(rows)


def aggregate(runs: pd.DataFrame, metrics: Sequence[str], by: Sequence[str] = ("dataset", "model", "view", "variant")) -> pd.DataFrame:
    """Mean and sample std (ddof=1) over seeds, per group."""
    g = runs.groupby(list(by), dropna=False)
    mean, std = g[list(metrics)].mean(), g[list(metrics)].std(ddof=1)
    out = pd.concat({"mean": mean, "std": std}, axis=1).swaplevel(axis=1).sort_index(axis=1)
    out.insert(0, ("n_seeds", ""), g.size())
    return out.reset_index()


def format_table(agg: pd.DataFrame, metrics: Sequence[str], by: Sequence[str] = ("dataset", "model", "view", "variant"), digits: int = 3) -> pd.DataFrame:
    """Strings ``mean ± std`` (``mean`` alone for a single seed)."""
    rows = []
    for _, r in agg.iterrows():
        row = {c: r[(c, "")] if (c, "") in agg.columns else r[c] for c in by}
        row["n_seeds"] = int(r[("n_seeds", "")]) if ("n_seeds", "") in agg.columns else int(r["n_seeds"])
        for m in metrics:
            mu, sd = r[(m, "mean")], r[(m, "std")]
            row[m] = "–" if pd.isna(mu) else (f"{mu:.{digits}f}" if pd.isna(sd) else f"{mu:.{digits}f} ± {sd:.{digits}f}")
        rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def to_latex(df: pd.DataFrame) -> str:
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("±", r"$\pm$").replace("@", "@")  # noqa: E731
    cols = list(df.columns)
    lines = [r"\begin{tabular}{" + "l" * len(cols) + "}", r"\toprule", " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    lines += [" & ".join(esc(v) for v in row) + r" \\" for row in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- plotting helpers


def _test_frame(run_dir: Path, tx: pd.DataFrame | None, accounts: pd.DataFrame | None) -> pd.DataFrame:
    return _load_inputs(Path(run_dir), tx, accounts)[1]


def stage_groups(run_dir: str | Path, tx: pd.DataFrame | None = None, accounts: pd.DataFrame | None = None) -> pd.DataFrame:
    """Test rows of ``run_dir`` with their evaluation group (explanation analyses; ``injected`` stays inside this module).

    Columns: those of the scored test frame (``row_id, score, y, injected, comp_id, typology, src_is_merchant, ...``) plus
    ``group``: ``laundering`` (y = 1), ``companion`` (injected, y = 0) or ``backbone`` (not injected), and ``tau``, the
    run's validation threshold (argmax F1 on val) read from ``metrics.json`` when present.
    """
    run_dir = Path(run_dir)
    d = _test_frame(run_dir, tx, accounts).copy()
    d["group"] = np.where(d["y"].to_numpy() == 1, "laundering", np.where(d["injected"].to_numpy(bool), "companion", "backbone"))
    mp = run_dir / "metrics.json"
    d["tau"] = json.loads(mp.read_text())["threshold"] if mp.exists() else np.nan
    return d


def stage_b_auc_within(row_id: np.ndarray, scores: dict[str, np.ndarray], tx: pd.DataFrame, n_boot: int = N_BOOT,
                       seed: int = 0) -> dict:
    """AUC (laundering vs companion) among the INJECTED rows of a row subset, for several score vectors (language-model cascade).

    ``row_id`` is the subset (e.g. the candidate set of a cascade); ``scores`` maps a name to a vector aligned with
    ``row_id``; ``tx`` carries ``row_id, y, injected`` (``injected`` stays inside this module). The first score is the
    reference: for every other score the paired bootstrap difference to it is reported. Intervals are 95% over rows.
    """
    from sklearn.metrics import roc_auc_score

    t = tx.set_index("row_id").loc[np.asarray(row_id), ["y", "injected"]]
    m = t["injected"].to_numpy(bool)
    y = t["y"].to_numpy()[m].astype(int)
    S = {k: np.asarray(v, dtype=np.float64)[m] for k, v in scores.items()}
    names = list(S)
    out: dict = {"n_injected": int(m.sum()), "n_pos": int(y.sum())}
    if y.sum() == 0 or y.sum() == len(y):
        return {**out, **{k: {"auc": None} for k in names}}
    auc = {k: float(roc_auc_score(y, S[k])) for k in names}
    rng = np.random.default_rng(seed)
    boots = {k: np.full(n_boot, np.nan) for k in names}
    for b in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() in (0, len(i)):
            continue
        for k in names:
            boots[k][b] = roc_auc_score(y[i], S[k][i])
    ref = names[0]
    for k in names:
        lo, hi = np.nanpercentile(boots[k], [2.5, 97.5])
        d = boots[k] - boots[ref]
        dlo, dhi = np.nanpercentile(d, [2.5, 97.5])
        out[k] = {"auc": auc[k], "lo": float(lo), "hi": float(hi), "diff_vs_ref": auc[k] - auc[ref],
                  "diff_lo": float(dlo), "diff_hi": float(dhi)}
    return out


def pr_curve_points(score: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(recall, precision) at each distinct score threshold, for plotting only."""
    o = np.argsort(-np.asarray(score, dtype=np.float64), kind="stable")
    s, yy = np.asarray(score, dtype=np.float64)[o], np.asarray(y).astype(bool)[o]
    ends = _group_ends(s)
    tp = np.cumsum(yy)[ends].astype(float)
    return tp / max(yy.sum(), 1), tp / (ends + 1)


def recall_at_k_points(score: np.ndarray, y: np.ndarray, row_id: np.ndarray, fracs: Sequence[float]) -> np.ndarray:
    o = rank_order(score, row_id)
    yy = np.asarray(y).astype(bool)[o]
    cum, n = np.cumsum(yy), len(yy)
    return np.array([cum[int(math.ceil(f * n)) - 1] / max(yy.sum(), 1) for f in fracs])


def plot_pr_curves(runs: dict[str, str | Path], out: str | Path, tx: pd.DataFrame | None = None, accounts: pd.DataFrame | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))
    for label, rd in runs.items():
        te = _test_frame(Path(rd), tx, accounts)
        r, p = pr_curve_points(te["score"].to_numpy(), te["y"].to_numpy())
        ax.step(r, p, where="post", label=label)
    ax.set(xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.02), title="Precision–recall (test)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_recall_at_k(
    runs: dict[str, str | Path], out: str | Path, fracs: Sequence[float] = (0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02),
    tx: pd.DataFrame | None = None, accounts: pd.DataFrame | None = None,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))
    for label, rd in runs.items():
        te = _test_frame(Path(rd), tx, accounts)
        ax.plot([100 * f for f in fracs], recall_at_k_points(te["score"].to_numpy(), te["y"].to_numpy(), te["row_id"].to_numpy(), fracs), marker="o", ms=3, label=label)
    ax.set(xlabel="alert budget (% of test rows)", ylabel="recall", xscale="log", ylim=(0, 1.02), title="Recall at alert budget (test)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Score a run directory and write metrics.json.")
    ap.add_argument("run_dir", nargs="+")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    for rd in args.run_dir:
        m = score_run(rd, n_boot=args.n_boot, seed=args.seed)
        print(f"{rd}: ap={m['ap']:.4f} auc={m['auc']:.4f} f1={m['f1']:.4f}")


if __name__ == "__main__":
    main()
