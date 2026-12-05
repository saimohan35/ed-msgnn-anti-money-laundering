"""Artefact audit, typology census, exploratory analysis and leakage probe for TransXion.

Writes ``results/tables/audit_*.csv`` and ``results/figures/audit_*.png``.

These are dataset diagnostics, not model results: the precision/recall/AP here
describe one-line rules and a probe that predicts ``injected``. Model scores go
through ``amlgnn.evaluate`` only.

Run: ``uv run python -m amlgnn.audit --dataset transxion``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from amlgnn.config import REPO_ROOT  # noqa: E402
from amlgnn.data import SPLITS, TYPOLOGIES, decimal_places, load_accounts, load_tx  # noqa: E402

TABLES = REPO_ROOT / "results" / "tables"
FIGURES = REPO_ROOT / "results" / "figures"


# --------------------------------------------------------------------------- rules


def rule_flags(tx: pd.DataFrame) -> dict[str, np.ndarray]:
    """The three artefact rules (decimal places, zero fee, same-second pair repeat), computed without labels."""
    twin = tx.duplicated(["ts", "pair_id"], keep=False).to_numpy()
    flags = {
        "decimals_gt2": tx["injected"].to_numpy(),  # injected is defined by this rule
        "zero_fee_amt_gt10": (tx["zero_fee"] & (tx["amount_raw"] > 10)).to_numpy(),
        "same_second_pair_twin": twin,
    }
    flags["any_rule"] = flags["decimals_gt2"] | flags["zero_fee_amt_gt10"] | flags["same_second_pair_twin"]
    return flags


def binary_stats(flag: np.ndarray, target: np.ndarray) -> dict[str, float]:
    flag, target = flag.astype(bool), target.astype(bool)
    tp = int((flag & target).sum())
    n_flag, n_pos = int(flag.sum()), int(target.sum())
    prec = tp / n_flag if n_flag else float("nan")
    rec = tp / n_pos if n_pos else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if n_flag and n_pos and (prec + rec) > 0 else float("nan")
    both = 0 < n_pos < len(target)
    return {
        "precision": prec, "recall": rec, "f1": f1,
        "ap": float(average_precision_score(target, flag)) if both else float("nan"),
        "auc": float(roc_auc_score(target, flag)) if both else float("nan"),
    }


def artifact_table(tx: pd.DataFrame) -> pd.DataFrame:
    flags = rule_flags(tx)
    rows = []
    for scope in [*SPLITS, "all"]:
        m = np.ones(len(tx), bool) if scope == "all" else (tx["split"] == scope).to_numpy()
        y, inj = tx["y"].to_numpy()[m], tx["injected"].to_numpy()[m]
        for name, f in flags.items():
            fm = f[m]
            sy, si = binary_stats(fm, y), binary_stats(fm, inj)
            rows.append({
                "rule": name, "split": scope, "n_rows": int(m.sum()), "flagged": int(fm.sum()),
                "flagged_backbone": int((fm & ~inj).sum()),
                **{f"{k}_y": v for k, v in sy.items()},
                **{f"{k}_injected": v for k, v in si.items()},
            })
    return pd.DataFrame(rows)


def published_vs_rule(art: pd.DataFrame, published_yaml: Path) -> pd.DataFrame:
    pub = yaml.safe_load(published_yaml.read_text(encoding="utf-8"))
    rows = [{"model": k, "source": pub["source"], **v} for k, v in pub["models"].items()]
    test = art[art["split"] == "test"]
    for _, r in test.iterrows():
        rows.append({"model": f"rule:{r['rule']}", "source": "this audit (test split)",
                     "auc": r["auc_y"], "ap": r["ap_y"], "f1": r["f1_y"]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- injected set


def injected_structure(tx: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pair-group structure of injected transactions (laundering and companion transactions on the same pairs).

    Returns a key-value summary and the joint distribution of
    (laundering, companion) counts per pair group.
    """
    inj = tx["injected"].to_numpy()
    y = tx["y"].to_numpy().astype(bool)
    g = pd.DataFrame({"pair_id": tx["pair_id"], "inj": inj, "pos": y, "comp": inj & ~y, "bb": ~inj})
    per_pair = g.groupby("pair_id").sum()
    ip = per_pair[per_pair["inj"] > 0]

    # Companion position relative to laundering on the same pair.
    ts = tx["ts"].to_numpy().astype("datetime64[s]").astype(np.int64)
    comp_idx = np.flatnonzero(inj & ~y)
    pos_idx = np.flatnonzero(y)
    pos_df = pd.DataFrame({"pair_id": tx["pair_id"].to_numpy()[pos_idx], "t": ts[pos_idx]}).sort_values("t")
    comp_df = pd.DataFrame({"pair_id": tx["pair_id"].to_numpy()[comp_idx], "t": ts[comp_idx]}).sort_values("t")
    near = pd.merge_asof(comp_df, pos_df.rename(columns={"t": "t_pos"}), left_on="t", right_on="t_pos",
                         by="pair_id", direction="nearest")
    gap = (near["t"] - near["t_pos"]).abs()

    launder_accounts = set(tx.loc[y, "src"]) | set(tx.loc[y, "dst"])
    c_src, c_dst = tx["src"].to_numpy()[comp_idx], tx["dst"].to_numpy()[comp_idx]
    in_case = np.isin(c_src, list(launder_accounts)) | np.isin(c_dst, list(launder_accounts))

    summary = {
        "injected_tx": int(inj.sum()),
        "laundering_tx": int(y.sum()),
        "companion_tx": int((inj & ~y).sum()),
        "companions_per_laundering": float((inj & ~y).sum() / y.sum()),
        "injected_pairs": len(ip),
        "injected_pairs_with_laundering": int((ip["pos"] > 0).sum()),
        "injected_pairs_companion_only": int((ip["pos"] == 0).sum()),
        "share_injected_pairs_with_backbone": float((ip["bb"] > 0).mean()),
        "injected_tx_per_pair_median": float(ip["inj"].median()),
        "injected_tx_per_pair_max": int(ip["inj"].max()),
        "laundering_per_pair_median": float(ip.loc[ip["pos"] > 0, "pos"].median()),
        "share_pairs_companions_eq_2x_laundering": float((ip["comp"] == 2 * ip["pos"]).mean()),
        "share_companions_on_pair_with_laundering": float(gap.notna().mean()),
        "companion_gap_to_nearest_laundering_same_pair_s_median": float(gap.median()),
        "companion_gap_s_p90": float(gap.quantile(0.9)),
        "share_companions_touching_case_account": float(in_case.mean()),
    }
    summ = pd.DataFrame({"metric": list(summary), "value": list(summary.values())})
    joint = (ip.groupby(["pos", "comp"]).size().rename("n_pairs").reset_index()
             .rename(columns={"pos": "laundering_tx", "comp": "companion_tx"})
             .sort_values("n_pairs", ascending=False))
    return summ, joint


# --------------------------------------------------------------------------- typology census


def component_table(tx: pd.DataFrame) -> pd.DataFrame:
    pos = tx[tx["y"] == 1]
    nodes = pd.concat([pos[["comp_id", "src"]].rename(columns={"src": "a"}),
                       pos[["comp_id", "dst"]].rename(columns={"dst": "a"})])
    n_nodes = nodes.drop_duplicates().groupby("comp_id").size()
    grp = pos.groupby("comp_id")
    comp = pd.DataFrame({
        "typology": grp["typology"].first().astype(str),
        "n_accounts": n_nodes,
        "n_tx": grp.size(),
        "duration_h": (grp["ts"].max() - grp["ts"].min()).dt.total_seconds() / 3600,
        "total_amount": grp["amount"].sum(),
        "first_split": grp["split"].first().astype(str),
        "n_splits": grp["split"].nunique(),
    }).reset_index()
    return comp


def typology_census(comp: pd.DataFrame) -> pd.DataFrame:
    agg = comp.groupby("typology").agg(
        n_components=("comp_id", "size"),
        n_tx=("n_tx", "sum"),
        accounts_median=("n_accounts", "median"),
        accounts_max=("n_accounts", "max"),
        tx_median=("n_tx", "median"),
        duration_h_median=("duration_h", "median"),
        duration_h_max=("duration_h", "max"),
        amount_median=("total_amount", "median"),
        spans_splits=("n_splits", lambda s: int((s > 1).sum())),
    )
    agg = agg.reindex([t for t in TYPOLOGIES if t in agg.index])
    total = pd.DataFrame([{
        "n_components": len(comp), "n_tx": comp["n_tx"].sum(),
        "accounts_median": comp["n_accounts"].median(), "accounts_max": comp["n_accounts"].max(),
        "tx_median": comp["n_tx"].median(), "duration_h_median": comp["duration_h"].median(),
        "duration_h_max": comp["duration_h"].max(), "amount_median": comp["total_amount"].median(),
        "spans_splits": int((comp["n_splits"] > 1).sum()),
    }], index=["all"])
    out = pd.concat([agg, total])
    out.index.name = "typology"
    return out.reset_index()


def size_census(comp: pd.DataFrame) -> pd.DataFrame:
    bins = pd.cut(comp["n_accounts"], [0, 1, 2, 3, 4, 10, 50, np.inf],
                  labels=["1", "2", "3", "4", "5-10", "11-50", ">50"])
    out = comp.groupby(bins, observed=False).agg(n_components=("comp_id", "size"), n_tx=("n_tx", "sum"))
    out.index.name = "n_accounts"
    return out.reset_index()


# --------------------------------------------------------------------------- EDA


def tx_class(tx: pd.DataFrame) -> pd.Series:
    """backbone / companion / laundering (for EDA only)."""
    cls = np.where(tx["y"] == 1, "laundering", np.where(tx["injected"], "companion", "backbone"))
    return pd.Series(pd.Categorical(cls, categories=["backbone", "companion", "laundering"]), index=tx.index)


def eda_tables(tx: pd.DataFrame, acc: pd.DataFrame) -> dict[str, pd.DataFrame]:
    cls = tx_class(tx)
    out: dict[str, pd.DataFrame] = {}

    month = tx["ts"].dt.to_period("M").astype(str)
    out["by_month"] = (pd.DataFrame({"month": month, "y": tx["y"], "inj": tx["injected"]})
                       .groupby("month").agg(n_tx=("y", "size"), n_laundering=("y", "sum"), n_injected=("inj", "sum"))
                       .assign(laundering_rate=lambda d: d.n_laundering / d.n_tx).reset_index())

    merch = acc["is_merchant"].to_numpy()
    st = np.where(merch[tx["src"].to_numpy()], "merchant", "person")
    dt_ = np.where(merch[tx["dst"].to_numpy()], "merchant", "person")
    out["by_party_type"] = (pd.DataFrame({"src_type": st, "dst_type": dt_, "cls": cls})
                            .groupby(["src_type", "dst_type", "cls"], observed=False).size()
                            .unstack("cls").assign(total=lambda d: d.sum(axis=1),
                                                   laundering_rate=lambda d: d.laundering / d.total)
                            .reset_index())

    q = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
    out["amount_quantiles"] = (pd.DataFrame({"cls": cls, "amount": tx["amount"]})
                               .groupby("cls", observed=False)["amount"].quantile(q).unstack().reset_index())

    hour = tx["ts"].dt.hour
    h = pd.crosstab(hour, cls, normalize="columns")
    h.index.name = "hour"
    out["hour_by_class"] = h.reset_index()

    out["format_by_class"] = pd.crosstab(tx["fmt"], cls).reset_index()
    out["currency_by_class"] = pd.crosstab(tx["pay_cur"].astype(str) + "->" + tx["recv_cur"].astype(str),
                                           cls).reset_index().rename(columns={"row_0": "pay->recv"})

    n_acc = len(acc)
    deg = pd.DataFrame({
        "out_deg": np.bincount(tx["src"], minlength=n_acc),
        "in_deg": np.bincount(tx["dst"], minlength=n_acc),
        "is_merchant": merch,
    })
    out["degree_quantiles"] = (deg.groupby("is_merchant")[["out_deg", "in_deg"]]
                               .quantile([0.0, 0.1, 0.5, 0.9, 0.99, 1.0]).reset_index()
                               .rename(columns={"level_1": "quantile"}))
    out["_degrees"] = deg
    return out


def dataset_facts(tx: pd.DataFrame, acc: pd.DataFrame) -> pd.DataFrame:
    y = tx["y"].to_numpy() == 1
    split = tx["split"].astype(str).to_numpy()
    merch = acc["is_merchant"].to_numpy()

    def launder_accounts(s: str) -> set[int]:
        m = y & (split == s)
        return set(tx["src"].to_numpy()[m]) | set(tx["dst"].to_numpy()[m])

    tr, va, te = (launder_accounts(s) for s in SPLITS)
    src_merch = merch[tx["src"].to_numpy()]
    inj = tx["injected"].to_numpy()
    bb = ~inj
    big = tx["amount_raw"].to_numpy() > 10
    facts = {
        "n_banks": int(pd.concat([tx["src_bank"], tx["dst_bank"]]).nunique()),
        "test_laundering_accounts": len(te),
        "test_laundering_accounts_also_laundering_in_train": len(te & tr),
        "val_laundering_accounts_also_laundering_in_train": len(va & tr),
        "merchant_sender_tx": int(src_merch.sum()),
        "merchant_sender_laundering_share": float(y[src_merch].mean()),
        "laundering_all_cny_to_cny": bool(((tx["pay_cur"] == "CNY") & (tx["recv_cur"] == "CNY"))[y].all()),
        "backbone_zero_fee_share_amount_gt10": float(tx["zero_fee"].to_numpy()[bb & big].mean()),
        "injected_zero_fee_share": float(tx["zero_fee"].to_numpy()[inj].mean()),
        "injected_twin_share": float(tx.duplicated(["ts", "pair_id"], keep=False).to_numpy()[inj].mean()),
        "backbone_twin_share": float(tx[bb].duplicated(["ts", "pair_id"], keep=False).mean()),
        "self_loop_tx": int((tx["src"] == tx["dst"]).sum()),
        "self_loop_laundering_tx": int(((tx["src"] == tx["dst"]).to_numpy() & y).sum()),
        "amount_rounding_collisions_injected": int((tx["amount"].to_numpy()[inj] == 0).sum()),
    }
    return pd.DataFrame({"fact": list(facts), "value": list(facts.values())})


def eda_figures(tx: pd.DataFrame, eda: dict[str, pd.DataFrame], fig_dir: Path) -> list[Path]:
    """Figures 4.1 to 4.4 (amount, month, hour of day, degree), in the thesis figure style."""
    from amlgnn import figstyle as fs

    fs.apply()
    fig_dir.mkdir(parents=True, exist_ok=True)
    cls = tx_class(tx)
    files = []

    # Figure 4.1: amount by class
    fig, ax = plt.subplots(figsize=(fs.WIDTH, 3.0))
    bins = np.linspace(-2, 7, 91)
    for c in ("backbone", "companion", "laundering"):
        lab, col = fs.CLASS_STYLE[c]
        a = tx["amount"].to_numpy()[(cls == c).to_numpy()]
        ax.hist(np.log10(np.clip(a, 1e-2, None)), bins=bins, density=True, histtype="step", lw=1.4, label=lab, color=col)
    ticks = np.arange(-2, 8, 1)
    ax.set_xticks(ticks, [f"$10^{{{k}}}$" for k in ticks])
    ax.set_xlabel("Amount (yuan, log scale)")
    ax.set_ylabel("Density")
    ax.legend(loc="upper right")
    files.append(fs.save(fig, fig_dir / "audit_amount_by_class.png"))

    # Figure 4.2: transactions and laundering rate by month
    bm = eda["by_month"]
    months = pd.PeriodIndex(bm["month"], freq="M")
    labels = [m.strftime("%b") for m in months]
    x = np.arange(len(bm))
    fig, axes = plt.subplots(2, 1, figsize=(fs.WIDTH, 4.0), sharex=True)
    axes[0].bar(x, bm["n_tx"] / 1000, color=fs.GREY, width=0.7)
    axes[0].set_ylabel("Transactions\n(thousands)")
    axes[1].bar(x, bm["laundering_rate"] * 100, color=fs.VERMILION, width=0.7)
    axes[1].set_ylabel("Laundering share\nof transactions (%)")
    axes[1].set_xticks(x, labels)
    axes[1].set_xlabel(f"Month ({months[0].year})" if months[0].year == months[-1].year else "Month")
    for a, letter in zip(axes, "ab"):
        a.grid(axis="x", visible=False)
        fs.panel_label(a, letter)
    fig.align_ylabels(axes)
    files.append(fs.save(fig, fig_dir / "audit_class_by_month.png"))

    # Figure 4.3: hour of day by class
    hb = eda["hour_by_class"].set_index("hour")
    fig, ax = plt.subplots(figsize=(fs.WIDTH, 2.9))
    for c, marker in zip(("backbone", "companion", "laundering"), ("o", "s", "^")):
        lab, col = fs.CLASS_STYLE[c]
        ax.plot(hb.index, hb[c] * 100, marker=marker, ms=3.5, label=lab, color=col)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlim(-0.5, 23.5)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Share of class (%)")
    ax.legend(loc="upper left")
    files.append(fs.save(fig, fig_dir / "audit_hour_by_class.png"))

    # Figure 4.4: degree distribution by account type
    deg = eda["_degrees"]
    fig, ax = plt.subplots(figsize=(fs.WIDTH, 3.5))
    for merchant, col, who in ((False, fs.BLUE, "Persons"), (True, fs.ORANGE, "Merchants")):
        sub = deg[deg["is_merchant"] == merchant]
        for column, ls, what in (("out_deg", "-", "outgoing"), ("in_deg", "--", "incoming")):
            d = np.sort(sub[column].to_numpy())
            d = d[d > 0]
            if len(d) == 0:
                continue
            ccdf = 1 - np.arange(len(d)) / len(d)
            ax.step(d, ccdf, where="post", color=col, ls=ls, lw=1.4, label=f"{who}, {what}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Transactions per account (log scale)")
    ax.set_ylabel("Share of accounts with at\nleast this many (log scale)")
    ax.legend(loc="lower left")
    files.append(fs.save(fig, fig_dir / "audit_degree_ccdf.png"))
    return files


def typology_figure(comp: pd.DataFrame, fig_dir: Path) -> Path:
    """Figure 4.5: laundering cases by typology and by size."""
    from amlgnn import figstyle as fs

    fs.apply()
    fig, axes = plt.subplots(1, 2, figsize=(fs.WIDTH, 3.0))
    counts = comp["typology"].value_counts()  # descending, the order of Table 4.3
    order = list(counts.index)
    x = np.arange(len(order))
    axes[0].bar(x, counts.values, color=fs.BLUE, width=0.7)
    for xi, v in zip(x, counts.values):
        axes[0].text(xi, v * 1.12, f"{v:,}", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_xticks(x, [fs.TYPOLOGY_LABEL.get(t, t) for t in order], rotation=40, ha="right", rotation_mode="anchor")
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.7, counts.max() * 4)
    axes[0].set_ylabel("Cases (log scale)")
    axes[0].set_xlabel("Typology")
    axes[0].grid(axis="x", visible=False)
    # Log-spaced bins snapped to whole account counts. Each edge sits at the
    # geometric midpoint sqrt(k(k-1)) below a count k, so the bars are contiguous
    # and the single-count bars at 1, 2, 3 are centred on their value on a log axis.
    n_max = int(comp["n_accounts"].max())
    starts = np.unique(np.round(np.logspace(0, np.log10(n_max + 1), 30)).astype(int))
    starts = np.append(starts[starts <= n_max], n_max + 1)
    edges = np.sqrt(starts * np.maximum(starts - 1, 0.5))
    axes[1].hist(comp["n_accounts"], bins=edges, color=fs.BLUE, edgecolor="white", linewidth=0.4)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlim(edges[0], edges[-1])
    axes[1].set_xlabel("Accounts per case (log scale)")
    axes[1].set_ylabel("Cases (log scale)")
    axes[1].grid(axis="x", visible=False)
    for a, letter in zip(axes, "ab"):
        fs.panel_label(a, letter)
    fig.tight_layout(w_pad=2.0)
    return fs.save(fig, fig_dir / "audit_typology.png")


# --------------------------------------------------------------------------- leakage probe


def probe_frame(tx: pd.DataFrame, acc: pd.DataFrame) -> pd.DataFrame:
    """Transaction-level fields for the leakage probe (SANITISED and RAW variants)."""
    merch = acc["is_merchant"].to_numpy()
    minute = tx["ts_min"].to_numpy()
    t0 = tx["ts"].iloc[0].floor("D")
    day = minute // (24 * 60)
    return pd.DataFrame({
        # SANITISED fields: from amount and ts_min only
        "log1p_amount": np.log1p(tx["amount"].to_numpy()),
        "fmt": tx["fmt"],
        "hour": (minute // 60) % 24,
        "weekday": ((t0.dayofweek + day) % 7).astype(np.int8),
        "same_bank": (tx["src_bank"] == tx["dst_bank"]).to_numpy().astype(np.int8),
        "src_is_merchant": merch[tx["src"].to_numpy()].astype(np.int8),
        "dst_is_merchant": merch[tx["dst"].to_numpy()].astype(np.int8),
        # RAW-only fields
        "raw_log1p_amount": np.log1p(tx["amount_raw"].to_numpy()),
        "raw_hour": tx["ts"].dt.hour.to_numpy(),
        "raw_fee_ratio": 1.0 - tx["amount_recv_raw"].to_numpy() / tx["amount_raw"].to_numpy(),
        "raw_decimals_gt2": (decimal_places(tx["amount_raw"].map(repr)) > 2).astype(np.int8),
    })


PROBE_VARIANTS: dict[str, list[str]] = {
    "SANITISED": ["log1p_amount", "fmt", "hour", "weekday", "same_bank", "src_is_merchant", "dst_is_merchant"],
    "SANITISED_no_type": ["log1p_amount", "fmt", "hour", "weekday", "same_bank"],
    "RAW_fee_only": ["raw_log1p_amount", "fmt", "raw_hour", "weekday", "same_bank", "src_is_merchant",
                     "dst_is_merchant", "raw_fee_ratio"],
    "RAW": ["raw_log1p_amount", "fmt", "raw_hour", "weekday", "same_bank", "src_is_merchant",
            "dst_is_merchant", "raw_fee_ratio", "raw_decimals_gt2"],
}


def leakage_probe(tx: pd.DataFrame, acc: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """LightGBM predicting ``injected`` from transaction fields; train on train split."""
    import lightgbm as lgb

    from amlgnn.sanitize import assert_clean

    X_all = probe_frame(tx, acc)
    target = tx["injected"].to_numpy().astype(np.int8)
    split = tx["split"].astype(str).to_numpy()
    rows = []
    for name, cols in PROBE_VARIANTS.items():
        if name.startswith("SANITISED"):
            assert_clean(cols)
        X = X_all[cols]
        clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63,
                                 random_state=seed, n_jobs=-1, verbose=-1)
        tr = split == "train"
        clf.fit(X[tr], target[tr])
        row = {"variant": name, "features": " ".join(cols), "target": "injected"}
        for s in ("val", "test"):
            m = split == s
            p = clf.predict_proba(X[m])[:, 1]
            row[f"{s}_auc"] = float(roc_auc_score(target[m], p))
            row[f"{s}_ap"] = float(average_precision_score(target[m], p))
            row[f"{s}_base_rate"] = float(target[m].mean())
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- driver


def run(dataset: str = "transxion", tables: Path = TABLES, figures: Path = FIGURES, probe: bool = True) -> dict:
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    tx, acc = load_tx(dataset), load_accounts(dataset)
    written: dict[str, Path] = {}

    def save(name: str, df: pd.DataFrame) -> None:
        p = tables / f"audit_{name}.csv"
        df.to_csv(p, index=False, float_format="%.6g")
        written[name] = p

    art = artifact_table(tx)
    save("artifacts", art)
    # audit_published_vs_rule.csv is written by scripts/wp2_rules.py (scored through amlgnn.evaluate).
    summ, joint = injected_structure(tx)
    save("injected_structure", summ)
    save("injected_pair_joint", joint)
    comp = component_table(tx)
    save("components", comp)
    save("typology_census", typology_census(comp))
    save("component_sizes", size_census(comp))
    eda = eda_tables(tx, acc)
    for k, v in eda.items():
        if not k.startswith("_"):
            save(f"eda_{k}", v)
    save("facts", dataset_facts(tx, acc))
    figs = eda_figures(tx, eda, figures) + [typology_figure(comp, figures)]
    if probe:
        save("leakage_probe", leakage_probe(tx, acc))
    return {"tables": written, "figures": figs}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Artefact audit, typology census, exploratory analysis and leakage probe.")
    ap.add_argument("--dataset", default="transxion")
    ap.add_argument("--no-probe", action="store_true")
    args = ap.parse_args(argv)
    out = run(args.dataset, probe=not args.no_probe)
    for k, p in out["tables"].items():
        print(f"table  {k:24s} {p.relative_to(REPO_ROOT)}")
    for p in out["figures"]:
        print(f"figure {p.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
