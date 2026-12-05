"""Error and cost analysis of the headline models.

Every number comes from saved predictions through ``amlgnn.evaluate``: the test frame (scores, labels, groups) from
``evaluate.stage_groups`` and costs from ``evaluate.score_run(write=False)``. Errors are counted at the 0.5% alert
budget, the operating point of the main tables: a transaction is flagged when it is in the top 0.5% of the test period
by score (ties broken as in ``evaluate.rank_order``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from amlgnn import evaluate as ev
from amlgnn.config import REPO_ROOT

RUNS = REPO_ROOT / "results" / "runs"
OUT_TAB = REPO_ROOT / "results" / "tables"
OUT_FIG = REPO_ROOT / "results" / "figures" / "wp14"
BUDGET = 0.005
HIST_BANDS = (0, 1, 5, 20, 100)  # lower edges: 0, 1-4, 5-19, 20-99, 100+
COST_RATIOS = (1, 2, 5, 10, 20, 50, 100, 200, 500)

# seed-0 runs; colours follow the entity and match the stress-test figures
MODELS = {
    "lgbm_all": ("LightGBM, all features", "wp5_lgbm_all_sanitised_default", "#1b6ca8"),
    "edmsgnn": ("ED-MSGNN", "wp9_edmsgnn_sanitised_default", "#c0392b"),
    "multi_pna_tab": ("Multi-PNA with engineered features", "wp7_multi_pna_tab_sanitised_default", "#1baf7a"),
    "graph_tf": ("Graph transformer", "wp7_graph_tf_sanitised_default", "#6250d6"),
    "multi_pna": ("Multi-PNA", "wp7_multi_pna_sanitised_default", "#8a8d91"),
    "rule_legacy": ("Legacy-style rule score", "wp5_rule_legacy_sanitised_default", "#eda100"),
}
ERROR_MODELS = ("edmsgnn", "lgbm_all")


def run_dir(key: str, seed: int = 0, runs: Path = RUNS) -> Path:
    return runs / f"{MODELS[key][1]}_s{seed}"


# --------------------------------------------------------------------------- pure transforms


def flag_top(score: np.ndarray, row_id: np.ndarray, frac: float = BUDGET) -> np.ndarray:
    """Boolean flag of the top ``ceil(frac * n)`` rows in ``evaluate.rank_order``."""
    o = ev.rank_order(np.asarray(score), np.asarray(row_id))
    k = int(math.ceil(frac * len(o)))
    f = np.zeros(len(o), dtype=bool)
    f[o[:k]] = True
    return f


def prior_activity(tx: pd.DataFrame, acc_col: str = "src") -> np.ndarray:
    """Per row, the number of transactions with a strictly earlier time key in which ``tx[acc_col]`` was sender or
    receiver (the account's history length at the time of the transaction)."""
    t = tx["ts"].to_numpy().astype("datetime64[ms]").astype(np.int64)
    uniq, t_rank = np.unique(t, return_inverse=True)
    width = np.int64(len(uniq) + 1)
    acc = np.concatenate([tx["src"].to_numpy(np.int64), tx["dst"].to_numpy(np.int64)])
    keys = np.sort(acc * width + np.concatenate([t_rank, t_rank]).astype(np.int64))
    a = tx[acc_col].to_numpy(np.int64)
    return np.searchsorted(keys, a * width + t_rank, "left") - np.searchsorted(keys, a * width, "left")


def band_labels(values: np.ndarray, lower_edges: Sequence[float], fmt: str = "{:g}", integer: bool = False) -> np.ndarray:
    """Label each value with its band ``[edge_i, edge_{i+1})``; the last band is open. With ``integer`` the bands are
    counts and are labelled by their inclusive range (``1-4``)."""
    edges = list(lower_edges)
    idx = np.searchsorted(np.asarray(edges, dtype=float), np.asarray(values, dtype=float), "right") - 1
    names = []
    for i, lo in enumerate(edges):
        if i + 1 < len(edges):
            hi = edges[i + 1]
            if integer:
                names.append(fmt.format(lo) if hi - lo == 1 else f"{fmt.format(lo)}–{fmt.format(hi - 1)}")
            else:
                names.append(f"{fmt.format(lo)}–{fmt.format(hi)}")
        else:
            names.append(f"{fmt.format(lo)}+")
    idx = np.clip(idx, 0, len(edges) - 1)
    return np.asarray(names, dtype=object)[idx]


def miss_table(d: pd.DataFrame, by: str, flag: str = "flagged") -> pd.DataFrame:
    """Laundering rows of ``d`` grouped by ``by``: count, share of all laundering, recall and miss rate at the budget."""
    lau = d[d["y"] == 1]
    g = lau.groupby(by, observed=True, sort=True)[flag].agg(n="size", caught="sum").reset_index()
    g["share"] = g["n"] / len(lau)
    g["recall"] = g["caught"] / g["n"]
    g["missed"] = g["n"] - g["caught"]
    return g.rename(columns={by: "level"}).assign(factor=by)


def alert_table(d: pd.DataFrame, by: str, flag: str = "flagged") -> pd.DataFrame:
    """Flagged rows grouped by ``by``: alerts, false positives and precision; also the false-positive share by level."""
    a = d[d[flag]]
    g = a.groupby(by, observed=True, sort=True)["y"].agg(alerts="size", tp="sum").reset_index()
    g["fp"] = g["alerts"] - g["tp"]
    g["precision"] = g["tp"] / g["alerts"]
    g["fp_share"] = g["fp"] / max(int(g["fp"].sum()), 1)
    return g.rename(columns={by: "level"}).assign(factor=by)


def rank_percentile(score: np.ndarray, row_id: np.ndarray) -> np.ndarray:
    """Position of each row in the ranking as a percentile (0 = top)."""
    o = ev.rank_order(np.asarray(score), np.asarray(row_id))
    r = np.empty(len(o), dtype=np.float64)
    r[o] = np.arange(len(o))
    return 100.0 * r / len(o)


# --------------------------------------------------------------------------- data assembly


def analysis_frame(rd: Path, tx: pd.DataFrame, accounts: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    """Test rows of one run with group, flag at the budget, rank percentile and the analysis factors in ``extra``."""
    d = ev.stage_groups(rd, tx[ev.TX_COLUMNS], accounts)
    d = d.merge(extra, on="row_id", how="left", validate="one_to_one")
    d["flagged"] = flag_top(d["score"].to_numpy(), d["row_id"].to_numpy())
    d["rank_pct"] = rank_percentile(d["score"].to_numpy(), d["row_id"].to_numpy())
    return d


def factors(tx: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    """Per test row: amount band (training-period quintiles), sender and receiver type, sender history band, and
    whether the sender or receiver takes part in any injected laundering component (any period)."""
    merch = accounts.set_index("acc")["is_merchant"]
    hist = prior_activity(tx, "src")
    te = tx["split"].to_numpy() == "test"
    q = np.quantile(tx.loc[tx["split"] == "train", "amount"].to_numpy(), [0, 0.2, 0.4, 0.6, 0.8])
    q[0] = 0.0
    lau_acc = set(tx.loc[tx["y"] == 1, "src"]).union(tx.loc[tx["y"] == 1, "dst"])
    t = tx.loc[te, ["row_id", "src", "dst", "amount"]].copy()
    amt = band_labels(t["amount"].to_numpy(), np.round(q, 0), "{:,.0f}")
    t["amount_band"] = pd.Categorical(amt, categories=list(dict.fromkeys(band_labels(np.round(q, 0), np.round(q, 0), "{:,.0f}"))), ordered=True)
    t["sender_type"] = np.where(merch.reindex(t["src"]).fillna(False).to_numpy(bool), "merchant", "person")
    t["receiver_type"] = np.where(merch.reindex(t["dst"]).fillna(False).to_numpy(bool), "merchant", "person")
    t["sender_history"] = pd.Categorical(band_labels(hist[te], HIST_BANDS, integer=True),
                                         categories=list(band_labels(np.asarray(HIST_BANDS), HIST_BANDS, integer=True)), ordered=True)
    t["in_laundering_component"] = np.where(t["src"].isin(lau_acc) | t["dst"].isin(lau_acc), "yes", "no")
    return t.drop(columns=["src", "dst", "amount"])


# --------------------------------------------------------------------------- tables


def error_tables(frames: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    miss, alerts, groups = [], [], []
    for key, d in frames.items():
        for by in ("typology", "amount_band", "sender_type", "receiver_type", "sender_history"):
            miss.append(miss_table(d, by).assign(model=key))
        for by in ("sender_type", "in_laundering_component", "group"):
            alerts.append(alert_table(d, by).assign(model=key))
        g = d.groupby("group")["rank_pct"].describe(percentiles=[0.1, 0.25, 0.5, 0.75])
        g["flagged_share"] = d.groupby("group")["flagged"].mean()
        groups.append(g.reset_index().assign(model=key))
    cols = ["model", "factor", "level"]
    m = pd.concat(miss, ignore_index=True)
    a = pd.concat(alerts, ignore_index=True)
    return m[cols + [c for c in m.columns if c not in cols]], a[cols + [c for c in a.columns if c not in cols]], \
        pd.concat(groups, ignore_index=True)


def overlap_table(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Laundering found at the budget by both, only one, or neither of the error-analysis models."""
    a, b = ERROR_MODELS
    fa = frames[a].set_index("row_id")
    fb = frames[b].set_index("row_id").loc[fa.index]
    lau = fa["y"].to_numpy() == 1
    ca, cb = fa["flagged"].to_numpy()[lau], fb["flagged"].to_numpy()[lau]
    rows = [("both", ca & cb), (f"{a} only", ca & ~cb), (f"{b} only", ~ca & cb), ("neither", ~ca & ~cb)]
    return pd.DataFrame({"found_by": [r[0] for r in rows], "n": [int(r[1].sum()) for r in rows],
                         "share": [float(r[1].mean()) for r in rows]})


def cost_table(tx: pd.DataFrame, accounts: pd.DataFrame, seeds: Sequence[int] = (0,), ratios: Sequence[float] = COST_RATIOS,
               runs: Path = RUNS) -> pd.DataFrame:
    """Test cost ``r * FN + FP`` at the validation threshold that minimises it, per model, seed and ratio, and the
    same as a share of the cost of flagging nothing (``r * P``). Scored by ``evaluate.score_run(write=False)``."""
    rows = []
    for key in MODELS:
        for s in seeds:
            rd = run_dir(key, s, runs)
            if not (rd / "preds_test.parquet").exists():
                continue
            m = ev.score_run(rd, tx[ev.TX_COLUMNS], accounts, n_boot=0, write=False, cost_ratios=ratios)
            for r, c in m["cost"].items():
                rows.append({"model": key, "seed": s, "ratio": float(r), "fn": c["fn"], "fp": c["fp"], "cost": c["cost"],
                             "relative_cost": c["cost"] / (float(r) * m["n_pos_test"]),
                             "alerts": c["fp"] + m["n_pos_test"] - c["fn"]})
    return pd.DataFrame(rows)


def cost_summary(cost: pd.DataFrame) -> pd.DataFrame:
    g = cost.groupby(["model", "ratio"]).agg(n_seeds=("seed", "nunique"), fn=("fn", "mean"), fp=("fp", "mean"),
                                             alerts=("alerts", "mean"), cost=("cost", "mean"),
                                             cost_sd=("cost", "std"), relative_cost=("relative_cost", "mean"))
    return g.reset_index()


# --------------------------------------------------------------------------- figures


def _plt():
    from amlgnn import figstyle as fs

    fs.apply()
    import matplotlib.pyplot as plt

    return plt


def _save(fig, path: Path) -> Path:
    from amlgnn import figstyle as fs

    return fs.save(fig, path)


def _line(key: str, markers: bool = True) -> dict:
    from amlgnn import figstyle as fs

    st = fs.model_line(key)
    if not markers:
        st.pop("marker")
    return st


def plot_pr(frames: dict[str, pd.DataFrame], out: Path) -> Path:
    """Figure 5.7: precision-recall curves on the test period."""
    from amlgnn import figstyle as fs

    plt = _plt()
    fig, ax = plt.subplots(figsize=(fs.WIDTH, 3.9))
    for key, d in frames.items():
        r, p = ev.pr_curve_points(d["score"].to_numpy(), d["y"].to_numpy())
        st = _line(key)
        ax.step(r, p, where="post", lw=1.4, **{k: v for k, v in st.items() if k != "marker"})
        # markers at fixed recall levels, so the curves stay apart in greyscale
        at = [int(np.argmin(np.abs(r - q))) for q in np.linspace(0.1, 0.9, 5)]
        ax.plot(np.asarray(r)[at], np.asarray(p)[at], ls="none", marker=st["marker"], color=st["color"])
    ax.legend(handles=[plt.Line2D([], [], **_line(k)) for k in frames], loc="upper right")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    return _save(fig, out)


def plot_recall_at_k(frames: dict[str, pd.DataFrame], out: Path,
                     fracs: Sequence[float] = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05)) -> Path:
    """Figure 5.8: recall against the alert budget on the test period."""
    from amlgnn import figstyle as fs

    plt = _plt()
    fig, ax = plt.subplots(figsize=(fs.WIDTH, 3.9))
    for key, d in frames.items():
        rec = ev.recall_at_k_points(d["score"].to_numpy(), d["y"].to_numpy(), d["row_id"].to_numpy(), fracs)
        ax.plot([100 * f for f in fracs], rec, **_line(key))
    n_pos, n = int(frames[next(iter(frames))]["y"].sum()), len(frames[next(iter(frames))])
    ax.axvline(100 * n_pos / n, color=fs.MUTED, lw=0.8, ls=":")
    ax.annotate("Share of laundering\nin the test period", (100 * n_pos / n, 0.97), xytext=(4, 0), textcoords="offset points",
                fontsize=8.5, color=fs.MUTED, va="top")
    ax.set(xlabel="Alert budget (% of test transactions, log scale)", ylabel="Recall", xscale="log", ylim=(0, 1.02))
    ax.set_xticks([100 * f for f in fracs], [f"{100 * f:g}" for f in fracs])
    ax.minorticks_off()
    fig.tight_layout()
    h, lab = ax.get_legend_handles_labels()  # below the axes: inside, it covers the rule-score line
    fig.legend(h, lab, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    return _save(fig, out)


def plot_cost(summary: pd.DataFrame, out: Path) -> Path:
    """Figure 5.10: test cost relative to flagging nothing, against the cost ratio."""
    from amlgnn import figstyle as fs

    plt = _plt()
    fig, ax = plt.subplots(figsize=(fs.WIDTH, 3.9))
    for key in MODELS:
        g = summary[summary["model"] == key].sort_values("ratio")
        if g.empty:
            continue
        ax.plot(g["ratio"], g["relative_cost"], **_line(key))
    ax.set(xlabel="Cost of a missed laundering transaction relative\nto the cost of a false alert (log scale)",
           ylabel="Cost relative to flagging nothing", xscale="log", ylim=(0, None))
    ax.set_xticks(sorted(summary["ratio"].unique()), [f"{r:g}" for r in sorted(summary["ratio"].unique())])
    ax.minorticks_off()
    fig.tight_layout()
    h, lab = ax.get_legend_handles_labels()  # below the axes: inside, it covers the rule-score line
    fig.legend(h, lab, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    return _save(fig, out)


def plot_score_groups(frames: dict[str, pd.DataFrame], out: Path) -> Path:
    """Figure 5.9: rank of laundering, injected non-laundering and normal test transactions, one panel per model."""
    from amlgnn import figstyle as fs

    plt = _plt()
    keys = list(frames)
    fig, axes = plt.subplots(len(keys), 1, figsize=(fs.WIDTH, 2.1 * len(keys) + 0.4), sharex=True, sharey=True)
    bins = np.logspace(-3, 2, 41)
    for ax, key, letter in zip(np.atleast_1d(axes), keys, "abcd"):
        d = frames[key]
        for grp in ("laundering", "companion", "backbone"):
            lab, col = fs.CLASS_STYLE[grp]
            v = np.clip(d.loc[d["group"] == grp, "rank_pct"].to_numpy(), 1e-3, 100)
            w = np.full(len(v), 1.0 / max(len(v), 1))
            ax.hist(v, bins=bins, weights=w, histtype="step", lw=1.4, color=col, label=lab)
        ax.axvline(100 * BUDGET, color=fs.MUTED, lw=0.8, ls=":")
        ax.set(xscale="log", ylabel="Share of group")
        ax.text(0.02, 0.95, fs.MODEL_STYLE[key][0], transform=ax.transAxes, ha="left", va="top")
        fs.panel_label(ax, letter)
    np.atleast_1d(axes)[-1].set_xlabel("Test transactions ranked above (%, log scale)")
    fig.tight_layout()
    h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(h), bbox_to_anchor=(0.5, 0.0))
    return _save(fig, out)


def plot_surprise(dist: pd.DataFrame, out: Path) -> Path:
    """Figure D.1: quantiles of total surprise on validation, laundering against other transactions (behaviour model)."""
    from amlgnn import figstyle as fs

    plt = _plt()
    # Two-line titles: one-line titles crowd the panel letters at this width.
    comps = [("model", "Behaviour\nmodel"), ("cohort_frequency", "Cohort\nfrequency"), ("unconditional", "Unconditional\nfrequency")]
    fig, axes = plt.subplots(1, 3, figsize=(fs.WIDTH, 2.9), sharey=True)
    for ax, (c, lab), letter in zip(axes, comps, "abc"):
        for cls, col, name, marker in (("normal", fs.GREY, "Not laundering", "o"), ("laundering", fs.VERMILION, "Laundering", "s")):
            ax.plot(dist["quantile"], dist[f"{c}_{cls}"], marker=marker, color=col, label=name)
        ax.set(title=lab, xlabel="Quantile", xlim=(0, 1.04))
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
        fs.panel_label(ax, letter)
    axes[0].set_ylabel("Total surprise\n(sum of standardised values)")
    axes[0].legend(loc="upper left")
    fig.tight_layout(w_pad=0.8)
    return _save(fig, out)


# --------------------------------------------------------------------------- entry points


def load_frames(keys: Sequence[str] = tuple(MODELS), runs: Path = RUNS) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    from amlgnn.data import load_accounts, load_tx

    tx = load_tx("transxion", columns=sorted(set(ev.TX_COLUMNS) | {"ts", "dst", "amount"}))
    accounts = load_accounts("transxion")
    extra = factors(tx, accounts)
    frames = {k: analysis_frame(run_dir(k, 0, runs), tx, accounts, extra) for k in keys if (run_dir(k, 0, runs) / "preds_test.parquet").exists()}
    return frames, tx, accounts


def run_tables(out: Path = OUT_TAB, runs: Path = RUNS, seeds: Sequence[int] = (0, 1, 2, 3, 4)) -> dict[str, Path]:
    frames, tx, accounts = load_frames(runs=runs)
    err = {k: frames[k] for k in ERROR_MODELS}
    miss, alerts, groups = error_tables(err)
    paths = {
        "miss": out / "wp14_misses.csv", "alerts": out / "wp14_alerts.csv", "groups": out / "wp14_score_groups.csv",
        "overlap": out / "wp14_overlap.csv", "cost": out / "wp14_cost.csv", "cost_summary": out / "wp14_cost_summary.csv",
    }
    out.mkdir(parents=True, exist_ok=True)
    miss.to_csv(paths["miss"], index=False)
    alerts.to_csv(paths["alerts"], index=False)
    groups.to_csv(paths["groups"], index=False)
    overlap_table(err).to_csv(paths["overlap"], index=False)
    cost = cost_table(tx, accounts, seeds=seeds, runs=runs)
    cost.to_csv(paths["cost"], index=False)
    cost_summary(cost).to_csv(paths["cost_summary"], index=False)
    meta = {"budget": BUDGET, "error_models": {k: str(run_dir(k).name) for k in ERROR_MODELS},
            "curve_models": {k: str(run_dir(k).name) for k in frames}, "cost_ratios": list(COST_RATIOS)}
    (out / "wp14_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return paths


def run_figures(out: Path = OUT_FIG, tables: Path = OUT_TAB, runs: Path = RUNS) -> list[Path]:
    frames, _, _ = load_frames(runs=runs)
    paths = [plot_pr(frames, out / "pr_curves.png"), plot_recall_at_k(frames, out / "recall_at_k.png"),
             plot_score_groups({k: frames[k] for k in ERROR_MODELS}, out / "score_by_group.png")]
    cs = tables / "wp14_cost_summary.csv"
    if cs.exists():
        paths.append(plot_cost(pd.read_csv(cs), out / "cost_curves.png"))
    sd = tables / "wp6_surprise_val_dist.csv"
    if sd.exists():
        paths.append(plot_surprise(pd.read_csv(sd), out / "surprise_distribution.png"))
    return paths
