"""Explanations (SHAP for the tree models, edge-mask explainer and gate analysis for ED-MSGNN, case studies).

Everything here is post hoc. Labels (``y``) are used only to pick which test rows to explain (TP/FP/FN at the validation
threshold) and to colour figures; ``injected`` is reached only through ``amlgnn.evaluate.stage_groups``. Nothing in this
module feeds a model input or a headline metric.

* SHAP: exact TreeSHAP (LightGBM ``pred_contrib`` / XGBoost ``pred_contribs``, the algorithm behind
  ``shap.TreeExplainer``) on the first ``best_iteration`` trees, in log-odds. Tabular runs do not store models, so each
  model is refitted with the stored hyper-parameters and seed and checked against the saved test predictions.
* Edge-mask explainer: GNNExplainer-style optimisation of one mask per seed over its sampled computation subgraph.
  PyG's ``Explainer`` cannot wrap the dict batch of ``EDMSGNN`` (seed-specific subgraphs, several streams), so the loop is
  implemented directly. The mask scales each edge's attention weight (message) in both flow layers,
  as in PyG's message-passing explainer; it does not multiply the attention logits, because softmax is invariant to a
  uniform logit scale and an edge that is a node's only neighbour could then never be masked.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from amlgnn import evaluate as ev
from amlgnn.config import REPO_ROOT, set_seed
from amlgnn.data import artifacts_dir

OUT_FIG = REPO_ROOT / "results" / "figures" / "wp12"
OUT_TAB = REPO_ROOT / "results" / "tables"
REFIT_DIR = REPO_ROOT / "results" / "wp12" / "refit"
GROUP_NAMES = {"T": "transaction", "P": "profile", "B": "behaviour", "R": "pair history", "G": "graph", "X": "same-minute burst"}
GROUP_COLORS = {"T": "#4c78a8", "P": "#f58518", "B": "#54a24b", "R": "#b279a2", "G": "#e45756", "X": "#9d755d"}
STREAM_NAMES = ("flow", "pair", "beh", "sem")
CASE_TYPOLOGIES = ("pair", "fan_out", "chain", "cycle")
CASE_FALLBACK = ("fan_in", "mixed")


# =========================================================================== SHAP for the tree models


@dataclass(frozen=True)
class TreeSpec:
    key: str          # short name used in file names
    model: str        # tabular model name (run-id prefix wp5)
    kind: str         # xgb | lgbm
    view: str
    groups: str
    best: str         # file stem in artifacts/<dataset>/wp5_best
    run_id: str       # saved seed-0 run


TREE_SPECS = {
    "xgb_profile_raw": TreeSpec("xgb_profile_raw", "xgb_profile", "xgb", "RAW", "TP", "xgb_profile_raw_default", "wp5_xgb_profile_raw_default_s0"),
    "xgb_profile_sanitised": TreeSpec("xgb_profile_sanitised", "xgb_profile", "xgb", "SANITISED", "TP", "xgb_profile_sanitised_default",
                                      "wp5_xgb_profile_sanitised_default_s0"),
    "lgbm_all_sanitised": TreeSpec("lgbm_all_sanitised", "lgbm_all", "lgbm", "SANITISED", "TPBRG", "lgbm_all_sanitised_default",
                                   "wp5_lgbm_all_sanitised_default_s0"),
}


def feature_group(name: str) -> str:
    return name.split("_", 1)[0]


def numeric_view(X: pd.DataFrame) -> pd.DataFrame:
    """Plot-ready copy of ``X``: categorical columns become float codes (-1 -> NaN)."""
    out = {}
    for c in X.columns:
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            codes = X[c].cat.codes.to_numpy(np.float32)
            out[c] = np.where(codes < 0, np.nan, codes)
        else:
            out[c] = X[c].to_numpy(np.float32)
    return pd.DataFrame(out, index=X.index)


def shap_row_set(test_rows: np.ndarray, y: np.ndarray, n_sample: int, seed: int) -> np.ndarray:
    """Global SHAP rows: ``n_sample`` uniformly sampled test rows plus every test positive (sorted, unique)."""
    rng = np.random.default_rng(seed)
    n = min(n_sample, len(test_rows))
    sample = rng.choice(test_rows, n, replace=False)
    pos = test_rows[y[test_rows] == 1]
    return np.unique(np.concatenate([sample, pos]))


def tree_contribs(kind: str, model, X: pd.DataFrame, n_rounds: int) -> tuple[np.ndarray, float]:
    """Exact TreeSHAP values (n, F) in log-odds on the first ``n_rounds`` trees, and the base value."""
    if kind == "xgb":
        import xgboost as xgb

        c = model.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True, iteration_range=(0, n_rounds))
    elif kind == "lgbm":
        c = model.booster_.predict(X, pred_contrib=True, num_iteration=n_rounds)
    else:
        raise ValueError(kind)
    c = np.asarray(c, dtype=np.float64)
    return c[:, :-1], float(c[0, -1])


def raw_margin(kind: str, model, X: pd.DataFrame, n_rounds: int) -> np.ndarray:
    if kind == "xgb":
        return model.predict(X, output_margin=True, iteration_range=(0, n_rounds)).astype(np.float64)
    return model.predict(X, raw_score=True, num_iteration=n_rounds).astype(np.float64)


def refit_tree(spec: TreeSpec, F: pd.DataFrame, y: np.ndarray, split: np.ndarray, seed: int = 0):
    """Refit ``spec`` with its stored hyper-parameters (fit_info.json of the saved run). Returns (FitResult, columns)."""
    from amlgnn import sanitize
    from amlgnn.models import tabular as tb

    info = json.loads((REPO_ROOT / "results" / "runs" / spec.run_id / "fit_info.json").read_text())
    cols = info["columns"]
    if spec.view == "SANITISED":
        sanitize.assert_clean(cols)
    assert cols == tb.select_columns(F.columns, spec.groups), f"{spec.key}: stored columns differ from the feature frame"
    best = json.loads((artifacts_dir("transxion") / "wp5_best" / f"{spec.best}.json").read_text())
    params = {k: best[k] for k in ("depth", "lr", "min_child", "scale_pos_weight")}
    return tb.fit_tree(spec.kind, F[cols], y, split, params, seed), cols


def refit_check(spec: TreeSpec, res, test_rows: np.ndarray, row_id: np.ndarray, tx: pd.DataFrame, acc: pd.DataFrame,
                tol: float = 1e-4) -> dict:
    """Score the refit predictions through ``amlgnn.evaluate`` and compare to the saved run (AP and raw scores)."""
    saved_dir = REPO_ROOT / "results" / "runs" / spec.run_id
    d = REFIT_DIR / spec.run_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text((saved_dir / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    val_rows = np.flatnonzero(tx["split"].astype(str).to_numpy() == "val")
    for name, rows, s in (("val", val_rows, res.val_score), ("test", test_rows, res.test_score)):
        pd.DataFrame({"row_id": row_id[rows], "score": s.astype(np.float32)}).to_parquet(d / f"preds_{name}.parquet", index=False)
    new = ev.score_run(d, tx=tx, accounts=acc, n_boot=0, write=False)
    old = json.loads((saved_dir / "metrics.json").read_text())
    saved = pd.read_parquet(saved_dir / "preds_test.parquet").set_index("row_id")["score"].reindex(row_id[test_rows]).to_numpy()
    diff = float(np.max(np.abs(saved - res.test_score)))
    return {"key": spec.key, "saved_ap": old["ap"], "refit_ap": new["ap"], "abs_ap_diff": abs(old["ap"] - new["ap"]),
            "max_abs_score_diff": diff, "n_rounds": res.n_rounds, "ok": bool(abs(old["ap"] - new["ap"]) <= tol)}


def mean_abs_table(phi: np.ndarray, cols: list[str]) -> pd.DataFrame:
    t = pd.DataFrame({"feature": cols, "group": [feature_group(c) for c in cols], "mean_abs_shap": np.abs(phi).mean(0)})
    t = t.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    t["share"] = t["mean_abs_shap"] / t["mean_abs_shap"].sum()
    t["rank"] = np.arange(1, len(t) + 1)
    return t


def group_table(feat_table: pd.DataFrame) -> pd.DataFrame:
    g = feat_table.groupby("group").agg(n_features=("feature", "size"), mean_abs_shap=("mean_abs_shap", "sum")).reset_index()
    g["share"] = g["mean_abs_shap"] / g["mean_abs_shap"].sum()
    g["group_name"] = g["group"].map(GROUP_NAMES)
    return g.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def injected_shap_table(phi_by_group: dict[str, np.ndarray], cols: list[str]) -> pd.DataFrame:
    """Mean |SHAP| per feature on injected test rows, one column per evaluation group (laundering / companion)."""
    t = pd.DataFrame({"feature": cols, "group": [feature_group(c) for c in cols]})
    for name, phi in phi_by_group.items():
        t[f"mean_abs_{name}"] = np.abs(phi).mean(0)
        t[f"n_{name}"] = len(phi)
    t["diff_laundering_minus_companion"] = t["mean_abs_laundering"] - t["mean_abs_companion"]
    return t.sort_values("mean_abs_laundering", ascending=False).reset_index(drop=True)


def pick_waterfall_rows(score: np.ndarray, y: np.ndarray, tau: float) -> dict[str, int]:
    """Positions (into ``score``) of the TP closest to the median TP score, the highest-scoring FP and the highest-scoring FN."""
    pred = score >= tau
    out: dict[str, int] = {}
    tp = np.flatnonzero(pred & (y == 1))
    fp = np.flatnonzero(pred & (y == 0))
    fn = np.flatnonzero(~pred & (y == 1))
    if len(tp):
        out["tp"] = int(tp[np.argmin(np.abs(score[tp] - np.median(score[tp])))])
    if len(fp):
        out["fp"] = int(fp[np.argmax(score[fp])])
    if len(fn):
        out["fn"] = int(fn[np.argmax(score[fn])])
    return out


# ---- plots


def _plt():
    from amlgnn import figstyle as fs

    fs.apply()
    import matplotlib.pyplot as plt

    return plt


def _shap_bars(ax, tab: pd.DataFrame, top: int) -> set[str]:
    from amlgnn import figstyle as fs

    t = tab.head(top).iloc[::-1]
    y = np.arange(len(t))
    ax.barh(y, t["mean_abs_shap"], color=[fs.GROUP_STYLE.get(g, ("", fs.GREY))[1] for g in t["group"]], height=0.7)
    ax.set_yticks(y, [fs.feature_label(f) for f in t["feature"]])
    ax.set_ylim(-0.6, len(t) - 0.4)
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.grid(axis="y", visible=False)
    return set(t["group"])


def _group_legend(fig_or_ax, groups: set[str], **kw) -> None:
    import matplotlib.patches as mpatches

    from amlgnn import figstyle as fs

    handles = [mpatches.Patch(color=fs.GROUP_STYLE[g][1], label=fs.GROUP_STYLE[g][0]) for g in fs.GROUP_STYLE if g in groups]
    fig_or_ax.legend(handles=handles, **kw)


def plot_bar(tab: pd.DataFrame, path: Path, top: int = 20) -> None:
    """Mean absolute SHAP value of the top features of one model, coloured by feature group."""
    from amlgnn import figstyle as fs

    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.0, 0.27 * min(top, len(tab)) + 1.0))
    groups = _shap_bars(ax, tab, top)
    _group_legend(ax, groups, loc="lower right")
    fs.save(fig, path)


def plot_shap_views(tabs: dict[str, pd.DataFrame], path: Path, top: int = 15) -> Path:
    """Figure 5.3: mean absolute SHAP value by feature for one model in two views, side by side."""
    from amlgnn import figstyle as fs

    plt = _plt()
    fig, axes = plt.subplots(len(tabs), 1, figsize=(fs.WIDTH, len(tabs) * (0.2 * top + 0.75) + 0.3))
    groups: set[str] = set()
    for ax, (name, tab), letter in zip(np.atleast_1d(axes), tabs.items(), "abcd"):
        groups |= _shap_bars(ax, tab, top)
        ax.set_title(name)
        fs.panel_label(ax, letter)
    fig.tight_layout(h_pad=1.2)
    _group_legend(fig, groups, loc="upper center", ncol=len(groups), bbox_to_anchor=(0.5, 0.0))
    return fs.save(fig, path)


def plot_beeswarm(phi: np.ndarray, Xn: pd.DataFrame, path: Path, max_display: int = 20) -> Path:
    """Figure 5.4: SHAP summary (one dot per transaction and feature, coloured by the feature value)."""
    import shap

    from amlgnn import figstyle as fs

    from matplotlib.colors import LinearSegmentedColormap

    plt = _plt()
    plt.figure()
    # Muted low-to-high scale from the thesis palette instead of SHAP's saturated default.
    cmap = LinearSegmentedColormap.from_list("thesis_shap", [fs.BLUE, "#d4d4d4", fs.VERMILION])
    shap.summary_plot(phi, Xn.to_numpy(), feature_names=[fs.feature_label(c) for c in Xn.columns], max_display=max_display,
                      show=False, plot_size=(7.0, 0.32 * max_display + 1.2), color_bar_label="Feature value", cmap=cmap,
                      alpha=0.8)
    fig = plt.gcf()
    ax = fig.axes[0]
    ax.set_xlabel("SHAP value (log-odds)", fontsize=10)
    ax.tick_params(axis="y", labelsize=9)
    ax.tick_params(axis="x", labelsize=9)
    for a in fig.axes[1:]:
        a.tick_params(labelsize=9)
        a.yaxis.label.set_size(10)
    return fs.save(fig, path)


def plot_dependence(phi: np.ndarray, Xn: pd.DataFrame, feats: list[str], title: str, path: Path, seed: int = 0) -> None:
    plt = _plt()
    rng = np.random.default_rng(seed)
    n = len(Xn)
    idx = rng.choice(n, min(6000, n), replace=False)
    fig, axs = plt.subplots(1, len(feats), figsize=(3.2 * len(feats), 3.2), squeeze=False)
    cols = list(Xn.columns)
    for ax, f in zip(axs[0], feats):
        j = cols.index(f)
        x = Xn[f].to_numpy(np.float64)[idx]
        ax.scatter(x, phi[idx, j], s=3, alpha=0.3, color=GROUP_COLORS.get(feature_group(f), "grey"), rasterized=True)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel(f, fontsize=8)
        ax.tick_params(labelsize=7)
    axs[0][0].set_ylabel("SHAP (log-odds)")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_waterfall(phi_row: np.ndarray, base: float, X_row: pd.DataFrame, title: str, path: Path, max_display: int = 12) -> None:
    import shap

    plt = _plt()
    data = numeric_view(X_row).iloc[0].to_numpy(np.float64)
    plt.figure()
    shap.plots.waterfall(shap.Explanation(values=phi_row, base_values=base, data=data, feature_names=list(X_row.columns)),
                         max_display=max_display, show=False)
    plt.title(title, fontsize=9)
    plt.gcf().set_size_inches(8, 5)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close("all")


def plot_injected_bars(tab: pd.DataFrame, path: Path, top: int = 15) -> None:
    plt = _plt()
    t = tab.assign(m=tab[["mean_abs_laundering", "mean_abs_companion"]].max(1)).sort_values("m", ascending=False).head(top).iloc[::-1]
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(7.5, 0.4 * len(t) + 1.4))
    ax.barh(y + 0.2, t["mean_abs_laundering"], height=0.4, label="laundering", color="#e45756")
    ax.barh(y - 0.2, t["mean_abs_companion"], height=0.4, label="injected, not laundering", color="#4c78a8")
    ax.set_yticks(y, t["feature"], fontsize=8)
    ax.set_xlabel("mean |SHAP| (log-odds), injected test rows")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_shap(*, run_dir_cache: dict | None = None, n_sample: int = 20_000, seed: int = 0, tol: float = 1e-4,
             allow_mismatch: bool = False, out_fig: Path = OUT_FIG, out_tab: Path = OUT_TAB) -> dict:
    """Refit the three tree models, check them against the saved runs and write all SHAP tables and figures."""
    from amlgnn.data import load_accounts, load_tx

    out_fig.mkdir(parents=True, exist_ok=True)
    out_tab.mkdir(parents=True, exist_ok=True)
    tx = load_tx("transxion", columns=["row_id", "split", "y", "injected", "src", "comp_id", "typology"])
    acc = load_accounts("transxion")
    y = tx["y"].to_numpy(np.int8)
    split = tx["split"].astype(str).to_numpy()
    row_id = tx["row_id"].to_numpy()
    test_rows = np.flatnonzero(split == "test")
    frames: dict[str, pd.DataFrame] = {}
    checks, summaries, extra = [], [], {}
    for key, spec in TREE_SPECS.items():
        if spec.view not in frames:
            frames[spec.view] = pd.read_parquet(artifacts_dir("transxion") / f"feat_{spec.view}.parquet")
            assert (frames[spec.view]["row_id"].to_numpy() == row_id).all()
        F = frames[spec.view]
        print(f"== SHAP {key}: refit", flush=True)
        res, cols = refit_tree(spec, F, y, split, seed)
        chk = refit_check(spec, res, test_rows, row_id, tx, acc, tol)
        checks.append(chk)
        print(f"   refit AP {chk['refit_ap']:.6f} vs saved {chk['saved_ap']:.6f}, max |score diff| {chk['max_abs_score_diff']:.2e}, ok={chk['ok']}", flush=True)
        if not chk["ok"] and not allow_mismatch:
            pd.DataFrame(checks).to_csv(out_tab / "wp12_refit_check.csv", index=False)
            raise RuntimeError(f"{key}: refit does not reproduce the saved run (AP diff {chk['abs_ap_diff']:.2e} > {tol})")
        X = F[cols]
        sg = ev.stage_groups(REPO_ROOT / "results" / "runs" / spec.run_id, tx=tx, accounts=acc).set_index("row_id")
        tau = float(sg["tau"].iloc[0])
        test_score = res.test_score
        y_test = y[test_rows]
        wf = pick_waterfall_rows(test_score, y_test, tau)
        g_rows = shap_row_set(test_rows, y, n_sample, seed)
        wf_rows = {k: int(test_rows[v]) for k, v in wf.items()}
        need = [g_rows, np.array(list(wf_rows.values()), dtype=np.int64)]
        inj_rows = None
        if spec.model == "lgbm_all":
            grp = sg["group"].reindex(row_id[test_rows]).to_numpy()
            inj_rows = {n: test_rows[grp == n] for n in ("laundering", "companion")}
            need += list(inj_rows.values())
        all_rows = np.unique(np.concatenate(need))
        phi_all, base = tree_contribs(spec.kind, res.model, X.iloc[all_rows], res.n_rounds)
        margin = raw_margin(spec.kind, res.model, X.iloc[all_rows], res.n_rounds)
        add_err = float(np.max(np.abs(phi_all.sum(1) + base - margin)))
        pos = {int(r): i for i, r in enumerate(all_rows)}
        gi = np.array([pos[int(r)] for r in g_rows])
        phi_g, Xn = phi_all[gi], numeric_view(X.iloc[g_rows])
        tab = mean_abs_table(phi_g, cols)
        tab.to_csv(out_tab / f"wp12_shap_global_{key}.csv", index=False)
        group_table(tab).to_csv(out_tab / f"wp12_shap_groups_{key}.csv", index=False)
        title = f"{spec.model} {spec.view}: {len(g_rows)} test rows ({int((y[g_rows] == 1).sum())} positives)"
        plot_bar(tab, out_fig / f"shap_bar_{key}.png")
        plot_beeswarm(phi_g, Xn, out_fig / f"shap_beeswarm_{key}.png")
        plot_dependence(phi_g, Xn, tab["feature"].head(5).tolist(), f"{spec.model} {spec.view}: top-5 dependence", out_fig / f"shap_dependence_{key}.png", seed)
        for k, r in wf_rows.items():
            i = pos[r]
            plot_waterfall(phi_all[i], base, X.iloc[[r]], f"{spec.model} {spec.view}: {k.upper()} (row_id {row_id[r]}, score {test_score[wf[k]]:.3f}, tau {tau:.3f})",
                           out_fig / f"shap_waterfall_{key}_{k}.png")
        if inj_rows is not None:
            t = injected_shap_table({n: phi_all[[pos[int(r)] for r in rr]] for n, rr in inj_rows.items()}, cols)
            t.to_csv(out_tab / f"wp12_shap_injected_{key}.csv", index=False)
            plot_injected_bars(t, out_fig / f"shap_injected_{key}.png")
            gt = pd.concat({n: group_table(mean_abs_table(phi_all[[pos[int(r)] for r in rr]], cols)).set_index("group")["mean_abs_shap"]
                            for n, rr in inj_rows.items()}, axis=1).fillna(0.0).reset_index()
            gt.to_csv(out_tab / f"wp12_shap_injected_groups_{key}.csv", index=False)
        top = tab.head(3)
        summaries.append({"key": key, "n_shap_rows": len(g_rows), "n_positives": int((y[g_rows] == 1).sum()), "additivity_max_err": add_err,
                          "top1": top["feature"].iloc[0], "top2": top["feature"].iloc[1], "top3": top["feature"].iloc[2],
                          "has_decimals_feature": any("decimal" in c for c in cols), "has_fee_ratio": "T_fee_ratio" in cols,
                          "waterfall_rows": json.dumps({k: int(row_id[r]) for k, r in wf_rows.items()})})
        extra[key] = {"model": res.model, "cols": cols, "X": X, "kind": spec.kind, "n_rounds": res.n_rounds, "base": base}
        print(f"   top features: {', '.join(top['feature'])}; additivity err {add_err:.1e}", flush=True)
    pd.DataFrame(checks).to_csv(out_tab / "wp12_refit_check.csv", index=False)
    pd.DataFrame(summaries).to_csv(out_tab / "wp12_shap_summary.csv", index=False)
    return {"tree": extra, "tx": tx, "acc": acc, "checks": checks}


# =========================================================================== ED-MSGNN explainer


@dataclass
class ExplainCoef:
    steps: int = 200
    lr: float = 0.05
    edge_size: float = 0.005     # PyG GNNExplainer defaults
    edge_ent: float = 1.0
    feat_size: float = 1.0
    feat_ent: float = 0.1


def _entropy(m: torch.Tensor) -> torch.Tensor:
    return -m * torch.log(m + 1e-15) - (1 - m) * torch.log(1 - m + 1e-15)


def load_edmsgnn(run_dir: Path, ctx=None):
    """(model, make_batch, ctx, spec) for a saved ED-MSGNN run, on CPU in eval mode with frozen weights."""
    from amlgnn.edmsgnn_runs import RunSpec, build_ed
    from amlgnn.neural_runs import Context

    cfg = yaml.safe_load((Path(run_dir) / "config.yaml").read_text(encoding="utf-8"))
    sp = {k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg["params"]["spec"].items()}
    spec = RunSpec(**sp)
    ctx = ctx or Context.load(cfg["dataset"], cfg["view"])
    built = build_ed(spec, ctx)
    built.model.load_state_dict(torch.load(Path(run_dir) / "model.pt", map_location="cpu", weights_only=False))
    built.model.eval()
    for p in built.model.parameters():
        p.requires_grad_(False)
    return built.model, built.make_batch, ctx, spec


def keep_edges(b: dict, keep: np.ndarray | torch.Tensor) -> dict:
    """Batch with only the edges where ``keep`` is True (nodes and seed tensors unchanged)."""
    k = torch.as_tensor(keep, dtype=torch.bool)
    out = dict(b)
    out["edge_index"] = b["edge_index"][:, k]
    for name in ("edge_x", "edge_dt", "edge_surp"):
        if name in b:
            out[name] = b[name][k]
    out.pop("edge_mask", None)
    return out


@torch.no_grad()
def prob(model, b: dict) -> float:
    return float(torch.sigmoid(model(b).float())[0])


def explain_seed(model, b: dict, coef: ExplainCoef = ExplainCoef(), seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Edge mask (E,) and edge-feature mask (F_t,) for the one seed in ``b``; both in [0, 1].

    Loss: ``BCE(logit(masked), p_orig)`` + size and entropy regularisers on both masks (``coef.steps`` Adam steps).
    """
    E, Ft = b["edge_index"].shape[1], b["edge_x"].shape[1]
    if E == 0:
        return np.zeros(0, np.float32), np.ones(Ft, np.float32)
    g = torch.Generator().manual_seed(seed)
    n_nodes = int(b["node_p"].shape[0])
    std = nn.init.calculate_gain("relu") * math.sqrt(2.0 / (2 * max(n_nodes, 1)))
    em = nn.Parameter(torch.randn(E, generator=g) * std)
    fm = nn.Parameter(torch.randn(Ft, generator=g) * 0.1)
    with torch.no_grad():
        p0 = torch.sigmoid(model(b).float())
    opt = torch.optim.Adam([em, fm], lr=coef.lr)
    for _ in range(coef.steps):
        m, f = torch.sigmoid(em), torch.sigmoid(fm)
        z = model({**b, "edge_mask": m, "edge_x": b["edge_x"] * f}).float()
        loss = (nn.functional.binary_cross_entropy_with_logits(z, p0) + coef.edge_size * m.sum() + coef.edge_ent * _entropy(m).mean()
                + coef.feat_size * f.mean() + coef.feat_ent * _entropy(f).mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return torch.sigmoid(em).detach().numpy().astype(np.float32), torch.sigmoid(fm).detach().numpy().astype(np.float32)


def fidelity(model, b: dict, mask: np.ndarray, k: int, orient: float, rng: np.random.Generator, n_random: int = 20) -> dict:
    """Fidelity+/- of the top-``k`` mask edges against equally sized random edge sets.

    ``orient`` = +1 for a seed predicted positive, -1 otherwise, so both numbers are changes in the probability of
    the originally predicted class. fid+ : p(orig) - p(top-k removed), higher is better. fid- : p(orig) - p(top-k kept
    alone), lower is better.
    """
    E = len(mask)
    k = min(k, E)
    p0 = prob(model, keep_edges(b, np.ones(E, bool)))
    sel = np.zeros(E, bool)
    sel[np.argsort(-mask, kind="stable")[:k]] = True
    fp = orient * (p0 - prob(model, keep_edges(b, ~sel)))
    fm = orient * (p0 - prob(model, keep_edges(b, sel)))
    rp, rm = [], []
    for _ in range(n_random):
        r = np.zeros(E, bool)
        r[rng.choice(E, k, replace=False)] = True
        rp.append(orient * (p0 - prob(model, keep_edges(b, ~r))))
        rm.append(orient * (p0 - prob(model, keep_edges(b, r))))
    p_none = prob(model, keep_edges(b, np.zeros(E, bool)))  # ceiling of fid+: every sampled edge removed
    return {"p_orig": p0, "p_no_edges": p_none, "fid_plus_all_edges": orient * (p0 - p_none), "k": k, "fid_plus": fp, "fid_minus": fm, "rand_fid_plus": float(np.mean(rp)), "rand_fid_minus": float(np.mean(rm)),
            "sparsity_topk": 1.0 - k / E if E else float("nan"), "mask_sparsity": float((mask < 0.5).mean()) if E else float("nan")}


def pick_seeds(frame: pd.DataFrame, n_each: int, seed: int) -> pd.DataFrame:
    """``n_each`` seeded random test rows from each of TP, FP, FN at the run's validation threshold."""
    rng = np.random.default_rng(seed)
    pred = frame["score"].to_numpy() >= frame["tau"].to_numpy()
    yy = frame["y"].to_numpy() == 1
    cats = {"TP": pred & yy, "FP": pred & ~yy, "FN": ~pred & yy}
    parts = []
    for name, m in cats.items():
        idx = np.flatnonzero(m)
        take = np.sort(rng.choice(idx, min(n_each, len(idx)), replace=False))
        d = frame.iloc[take].copy()
        d["category"] = name
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def pick_case_rows(frame: pd.DataFrame, typologies: tuple[str, ...] = CASE_TYPOLOGIES, fallback: tuple[str, ...] = CASE_FALLBACK) -> dict[str, int]:
    """Per typology, the TP whose score is closest to the median TP score of that typology (row_id); falls back to other typologies."""
    pred = frame["score"].to_numpy() >= frame["tau"].to_numpy()
    tp = frame[pred & (frame["y"].to_numpy() == 1)]
    out: dict[str, int] = {}
    avail = [t for t in typologies if (tp["typology"].astype(str) == t).any()]
    for t in list(fallback):
        if len(avail) >= len(typologies):
            break
        if (tp["typology"].astype(str) == t).any() and t not in avail:
            avail.append(t)
    for t in avail:
        d = tp[tp["typology"].astype(str) == t]
        out[t] = int(d.iloc[np.argmin(np.abs(d["score"].to_numpy() - d["score"].median()))]["row_id"])
    return out


def run_gnn_explainer(model, make_batch, ctx, frame: pd.DataFrame, seeds_df: pd.DataFrame, case_rows: dict[str, int], *, k: int = 10,
                      seed: int = 0, coef: ExplainCoef = ExplainCoef()) -> dict:
    """Explain every seed in ``seeds_df`` plus the case-study rows. Returns tables and the per-seed batches of the case rows."""
    set_seed(seed)
    tx = ctx.tx
    row_ids = tx["row_id"].to_numpy()
    pos_of = pd.Series(np.arange(len(tx)), index=row_ids)
    todo = seeds_df[["row_id", "category"]].copy()
    extra = pd.DataFrame({"row_id": [r for r in case_rows.values() if r not in set(todo["row_id"])]})
    extra["category"] = "case"
    todo = pd.concat([todo, extra], ignore_index=True)
    fr = frame.set_index("row_id")
    seed_rows, edge_rows, feat_rows, cases = [], [], [], {}
    names = _edge_feature_names(ctx)
    for i, (rid, cat) in enumerate(zip(todo["row_id"], todo["category"])):
        r = int(pos_of[rid])
        b = make_batch(np.array([r]))
        score = float(fr.loc[rid, "score"])
        orient = 1.0 if score >= float(fr.loc[rid, "tau"]) else -1.0
        E = int(b["edge_index"].shape[1])
        mask, fmask = explain_seed(model, b, coef, seed=seed * 1000 + i)
        rng = np.random.default_rng(seed * 1000 + i)
        fid = fidelity(model, b, mask, k, orient, rng) if E else {"p_orig": prob(model, b), "p_no_edges": prob(model, b), "fid_plus_all_edges": 0.0, "k": 0, "fid_plus": 0.0, "fid_minus": 0.0,
                                                               "rand_fid_plus": 0.0, "rand_fid_minus": 0.0, "sparsity_topk": float("nan"), "mask_sparsity": float("nan")}
        logit = float(model(b).float()[0])
        seed_rows.append({"row_id": int(rid), "category": cat, "typology": str(fr.loc[rid, "typology"]), "score_saved": score, "logit_recomputed": logit,
                          "tau": float(fr.loc[rid, "tau"]), "n_edges": E, "n_nodes": int(b["node_p"].shape[0]), **fid})
        er = ctx.sampler().sample(np.array([r]))  # same deterministic subgraph as in the batch (edge order is the same)
        order = np.argsort(-mask, kind="stable") if E else np.array([], int)
        rank = np.empty(E, int)
        rank[order] = np.arange(E)
        for j in range(E):
            row = int(er.edge_row[j])
            edge_rows.append({"seed_row_id": int(rid), "category": cat, "edge_row_id": int(row_ids[row]), "src": int(tx["src"].iat[row]), "dst": int(tx["dst"].iat[row]),
                              "dt_s": int(er.edge_dt[j]), "amount": float(tx["amount"].iat[row]), "mask": float(mask[j]), "rank": int(rank[j]),
                              "edge_is_laundering": int(tx["y"].iat[row])})
        for name, v in zip(names, fmask):
            feat_rows.append({"seed_row_id": int(rid), "category": cat, "feature": name, "mask": float(v)})
        if rid in set(case_rows.values()):
            cases[int(rid)] = {"batch": er, "mask": mask, "fmask": fmask, "row": r}
    return {"seeds": pd.DataFrame(seed_rows), "edges": pd.DataFrame(edge_rows), "features": pd.DataFrame(feat_rows), "cases": cases}


def _edge_feature_names(ctx) -> list[str]:
    from amlgnn.edmsgnn_runs import feature_names

    return feature_names(ctx, "T")


def summarise_fidelity(seeds: pd.DataFrame) -> pd.DataFrame:
    """Mean fidelity+/-, sparsity and random baselines per category and overall (seeds with at least one edge)."""
    s = seeds[(seeds["n_edges"] > 0) & (seeds["category"] != "case")].copy()
    s["abs_all"] = s["fid_plus_all_edges"].abs()
    s["win_plus"] = (s["fid_plus"] > s["rand_fid_plus"]).astype(float)
    s["win_minus"] = (s["fid_minus"] < s["rand_fid_minus"]).astype(float)
    agg = {"n_seeds": ("row_id", "size"), "mean_edges": ("n_edges", "mean"), "fid_plus": ("fid_plus", "mean"), "fid_plus_all_edges": ("fid_plus_all_edges", "mean"), "mean_abs_fid_plus_all_edges": ("abs_all", "mean"), "rand_fid_plus": ("rand_fid_plus", "mean"),
           "fid_minus": ("fid_minus", "mean"), "rand_fid_minus": ("rand_fid_minus", "mean"), "sparsity_topk": ("sparsity_topk", "mean"),
           "mask_sparsity": ("mask_sparsity", "mean"), "share_seeds_fid_plus_beats_random": ("win_plus", "mean"),
           "share_seeds_fid_minus_beats_random": ("win_minus", "mean")}
    by = s.groupby("category").agg(**agg).reset_index()
    allr = s.assign(category="all").groupby("category").agg(**agg).reset_index()
    return pd.concat([by, allr], ignore_index=True)


def top_edge_laundering_share(edges: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """Share of laundering transactions among each seed's top-k mask edges vs among all its edges (evaluation of plausibility)."""
    e = edges[edges["category"] != "case"]
    top = e[e["rank"] < k]
    return pd.DataFrame({"share_laundering_top_k": [top["edge_is_laundering"].mean()], "share_laundering_all_edges": [e["edge_is_laundering"].mean()],
                         "n_top_edges": [len(top)], "n_edges": [len(e)]})


# =========================================================================== gate analysis


def gate_tables(gates: pd.DataFrame, frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Distribution of the fusion weights beta by evaluation group (label / stage membership) and by typology (laundering rows)."""
    bcols = [c for c in gates.columns if c.startswith("beta_")]
    d = frame[["row_id", "group", "typology", "y", "score", "tau"]].merge(gates, on="row_id", validate="one_to_one")
    d["pred_positive"] = d["score"] >= d["tau"]

    def stats(g: pd.core.groupby.DataFrameGroupBy) -> pd.DataFrame:
        parts = []
        for c in bcols:
            q = g[c].quantile([0.25, 0.5, 0.75]).unstack()
            q.columns = ["q25", "median", "q75"]
            parts.append(pd.concat({c: pd.concat([g[c].mean().rename("mean"), g[c].std().rename("std"), q, g[c].size().rename("n")], axis=1)}, names=["stream"]))
        return pd.concat(parts).reset_index()

    by_group = stats(d.groupby("group"))
    by_label = stats(d.assign(label=np.where(d["y"] == 1, "positive", "negative")).groupby("label"))
    lau = d[d["group"] == "laundering"]
    by_typ = stats(lau.groupby("typology", observed=True))
    by_pred = stats(d.assign(cell=np.where(d["pred_positive"], "flagged", "not flagged") + np.where(d["y"] == 1, " / positive", " / negative")).groupby("cell"))
    return {"by_group": by_group, "by_label": by_label, "by_typology": by_typ, "by_prediction": by_pred, "joined": d}


def plot_gates(d: pd.DataFrame, path: Path, seed: int = 0) -> Path:
    """Figure 5.5: fusion gate weights (a) by evaluation group and (b) for laundering rows by typology."""
    import matplotlib.patches as mpatches

    from amlgnn import figstyle as fs

    plt = _plt()
    bcols = [c for c in d.columns if c.startswith("beta_")]
    streams = [c.replace("beta_", "") for c in bcols]
    rng = np.random.default_rng(seed)
    # subsample backbone rows for the plot only; all injected rows are kept
    big = d[d["group"] == "backbone"]
    dd = pd.concat([big.iloc[rng.choice(len(big), min(20000, len(big)), replace=False)], d[d["group"] != "backbone"]])
    lau = dd[dd["group"] == "laundering"]
    typ_order = [t for t in fs.TYPOLOGY_LABEL if t in set(lau["typology"].astype(str))]
    fig, axs = plt.subplots(2, 1, figsize=(fs.WIDTH, 5.4), gridspec_kw={"height_ratios": [1, 1]})
    width = 0.8 / len(bcols)

    def boxes(ax, groups: list[np.ndarray], i: int, color: str) -> None:
        bp = ax.boxplot(groups, positions=np.arange(len(groups)) + i * width - 0.4 + width / 2, widths=width * 0.85,
                        showfliers=False, patch_artist=True, medianprops={"color": "black", "lw": 1.0},
                        whiskerprops={"lw": 0.8}, capprops={"lw": 0.8}, boxprops={"lw": 0.8})
        for p in bp["boxes"]:
            p.set_facecolor(color)

    order = ["backbone", "companion", "laundering"]
    for i, (c, s) in enumerate(zip(bcols, streams)):
        boxes(axs[0], [dd.loc[dd["group"] == g, c].to_numpy() for g in order], i, fs.STREAM_STYLE[s][1])
        boxes(axs[1], [lau.loc[lau["typology"].astype(str) == t, c].to_numpy() for t in typ_order], i, fs.STREAM_STYLE[s][1])
    axs[0].set_xticks(range(3), [fs.CLASS_STYLE[g][0] for g in order])
    axs[0].set_xlim(-0.6, 2.6)
    axs[1].set_ylabel("Fusion gate weight")
    axs[0].set_ylabel("Fusion gate weight")
    axs[0].set_xlabel("Test transactions")
    axs[1].set_xticks(range(len(typ_order)),
                      [f"{fs.TYPOLOGY_LABEL[t]}\n(n = {int((lau['typology'].astype(str) == t).sum())})" for t in typ_order])
    axs[1].set_xlabel("Laundering test transactions by typology")
    for ax, letter in zip(axs, "ab"):
        ax.set_ylim(0, 1.05)  # headroom so the top tick label clears the panel letter
        ax.grid(axis="x", visible=False)
        fs.panel_label(ax, letter)
    handles = [mpatches.Patch(facecolor=fs.STREAM_STYLE[s][1], edgecolor="black", lw=0.8, label=fs.STREAM_STYLE[s][0])
               for s in streams]
    fig.tight_layout(h_pad=1.5)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 0.0))
    return fs.save(fig, path)


# =========================================================================== case studies


def plot_case_grid(path: Path, cases: list[dict], top_k: int = 10) -> Path:
    """Figure 5.6: one row per case study.

    Each case is a dict with ``typology``, ``src`` and ``dst`` (seed accounts), ``edges`` (the explained computation
    subgraph: ``src, dst, mask, rank, edge_is_laundering``), ``beta`` (gate weights by stream) and ``shap`` (top
    LightGBM SHAP values of the same transaction: ``feature, shap``)."""
    import math

    import matplotlib.lines as mlines
    import networkx as nx

    from amlgnn import figstyle as fs

    plt = _plt()
    n = len(cases)
    fig = plt.figure(figsize=(fs.WIDTH, 1.85 * n + 0.9), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.06, wspace=0.04, hspace=0.06)
    gs = fig.add_gridspec(n, 3, width_ratios=[1.45, 0.75, 1.15])
    gate_axes, shap_axes = [], []
    for i, case in enumerate(cases):
        e = case["edges"]
        G = nx.DiGraph()
        G.add_edges_from(zip(e["src"], e["dst"]))
        G.add_edge(case["src"], case["dst"])
        pos = nx.spring_layout(G.to_undirected(), seed=0, k=1.4 / math.sqrt(max(len(G), 1)), iterations=200)
        ax = fig.add_subplot(gs[i, 0])
        ax.axis("off")
        top = e["rank"] < top_k
        lau = e["edge_is_laundering"] == 1
        for sel, color, width, z in ((~top & ~lau, "#c8c8c8", 0.5, 1), (top & ~lau, fs.BLUE, 1.8, 3), (lau, fs.VERMILION, 1.4, 4)):
            sub = e[sel]
            if len(sub):
                nx.draw_networkx_edges(G, pos, edgelist=list(zip(sub["src"], sub["dst"])), ax=ax, edge_color=color,
                                       width=np.where(sub["rank"] < top_k, 1.4, width).tolist(), arrows=True, arrowsize=4,
                                       node_size=6, alpha=0.95)
        others = [v for v in G.nodes if v not in (case["src"], case["dst"])]
        nx.draw_networkx_nodes(G, pos, nodelist=others, ax=ax, node_size=4, node_color="#9a9a9a", linewidths=0)
        nx.draw_networkx_nodes(G, pos, nodelist=[case["src"]], ax=ax, node_size=40, node_color=fs.INK, node_shape="s")
        nx.draw_networkx_nodes(G, pos, nodelist=[case["dst"]], ax=ax, node_size=40, node_color="white", edgecolors=fs.INK,
                               linewidths=1.1, node_shape="o")
        ax.annotate("", xy=pos[case["dst"]], xytext=pos[case["src"]],
                    arrowprops=dict(arrowstyle="-|>", color=fs.INK, ls="--", lw=1.2, shrinkA=5, shrinkB=5))
        ax.text(-0.02, 1.02, f"({'abcdefgh'[i]}) {fs.TYPOLOGY_LABEL.get(case['typology'], case['typology'])}",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=10, fontweight="bold")

        ax2 = fig.add_subplot(gs[i, 1], sharex=gate_axes[0] if gate_axes else None)
        names = [c.replace("beta_", "") for c in case["beta"].index][::-1]
        ax2.barh(range(len(names)), case["beta"].to_numpy()[::-1], color=[fs.STREAM_STYLE[s][1] for s in names], height=0.7)
        ax2.set_yticks(range(len(names)), [fs.STREAM_STYLE[s][0] for s in names])
        ax2.set_xlim(0, 1)
        ax2.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax2.grid(axis="y", visible=False)
        gate_axes.append(ax2)

        ax3 = fig.add_subplot(gs[i, 2], sharex=shap_axes[0] if shap_axes else None)
        t = case["shap"].iloc[::-1]
        # Neutral greys: vermilion is reserved for laundering edges in the subgraph panel.
        ax3.barh(range(len(t)), t["shap"], color=["#6e6e6e" if v > 0 else "#b5b5b5" for v in t["shap"]], height=0.65)
        ax3.xaxis.set_major_locator(plt.MultipleLocator(1))
        ax3.set_yticks(range(len(t)), [fs.feature_label(f) for f in t["feature"]], fontsize=8.5)
        ax3.axvline(0, color=fs.INK, lw=0.8)
        ax3.grid(axis="y", visible=False)
        shap_axes.append(ax3)
    for a in gate_axes[:-1] + shap_axes[:-1]:
        a.tick_params(labelbottom=False)
    gate_axes[-1].set_xlabel("Gate weight")
    shap_axes[-1].set_xlabel("SHAP value (log-odds)")
    handles = [
        mlines.Line2D([], [], color=fs.INK, ls="--", lw=1.2, label="Seed transaction"),
        mlines.Line2D([], [], color=fs.INK, marker="s", ls="none", ms=6, label="Seed sender"),
        mlines.Line2D([], [], color=fs.INK, marker="o", mfc="white", ls="none", ms=6, label="Seed receiver"),
        mlines.Line2D([], [], color=fs.BLUE, lw=1.8, label=f"Explainer top {top_k} edges"),
        mlines.Line2D([], [], color=fs.VERMILION, lw=1.4, label="Laundering transaction"),
        mlines.Line2D([], [], color="#c8c8c8", lw=1.0, label="Other sampled transaction"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=8.5)
    return fs.save(fig, path)


# =========================================================================== LLM rationale checks (need language-model cascade output)

_NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?%?")


_LIST_MARK = re.compile(r"(?m)^\s*\d+[.)]\s+")  # "1. ", "2) " at the start of a line: list numbering, not a quoted fact


def _numbers(text: str) -> set[str]:
    return {m.group(0).replace(",", "").rstrip("%").rstrip(".") for m in _NUM.finditer(_LIST_MARK.sub("", str(text)))}


def _amount_strs(a: float) -> set[str]:
    return {f"{a:.2f}", f"{a:g}"}


def rationale_checks(rationales: pd.DataFrame, top_edges: pd.DataFrame | None = None, k: int = 10) -> pd.DataFrame:
    """Automatic checks on LLM rationales, one row per rationale.

    ``rationales``: ``row_id``, ``prompt``, ``rationale`` (any of ``output`` / ``raw_output`` is accepted for the latter).
    (i) ``numeric_supported`` = share of numbers in the rationale that also appear in the prompt (NaN if it quotes none).
    (ii) ``edge_overlap``: when ``top_edges`` (``seed_row_id, edge_row_id, src, dst, rank``) has this seed, the share of its
    top-``k`` edges that the rationale names, by account id, transaction id or (prompts carry no ids) the edge's amount;
    NaN if the seed has no explanation. List numbering ("1. ", "2) ") is not counted as a quoted number.
    """
    r = rationales.rename(columns={c: "rationale" for c in ("output", "raw_output") if c in rationales.columns and "rationale" not in rationales.columns})
    rows = []
    te = None if top_edges is None else top_edges[top_edges["rank"] < k].groupby("seed_row_id")
    for rid, prompt, text in zip(r["row_id"], r["prompt"], r["rationale"]):
        nums, pn = _numbers(text), _numbers(prompt)
        sup = float(np.mean([n in pn for n in nums])) if nums else float("nan")
        ov, has = float("nan"), False
        if te is not None and rid in te.groups:
            e = te.get_group(rid)
            mentioned = nums
            amts = e["amount"] if "amount" in e.columns else [None] * len(e)
            hit = [str(s) in mentioned or str(d) in mentioned or str(t) in mentioned or (a is not None and bool(_amount_strs(float(a)) & mentioned))
                   for s, d, t, a in zip(e["src"], e["dst"], e["edge_row_id"], amts)]
            ov, has = float(np.mean(hit)), True
        rows.append({"row_id": int(rid), "n_numbers": len(nums), "numeric_supported": sup, "has_explanation": has, "edge_overlap": ov})
    return pd.DataFrame(rows)


def review_sheet(rationales: pd.DataFrame, n: int = 30, seed: int = 0) -> pd.DataFrame:
    """30-item sheet for manual marking (``supported``, ``relevant``, ``comment`` left empty)."""
    s = rationales.sample(min(n, len(rationales)), random_state=seed).sort_values("row_id")
    return pd.DataFrame({"row_id": s["row_id"].to_numpy(), "prompt": s["prompt"].to_numpy(), "rationale": s["rationale"].to_numpy(),
                         "supported": "", "relevant": "", "comment": ""})


# =========================================================================== driver


def run_all(edmsgnn_run: Path, *, skip_shap: bool = False, skip_gnn: bool = False, n_shap: int = 20_000, n_seeds: int = 10, seed: int = 0,
            allow_mismatch: bool = False, llm_run: Path | None = None) -> None:
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    edmsgnn_run = Path(edmsgnn_run)
    frame = ev.stage_groups(edmsgnn_run)
    frame["typology"] = frame["typology"].astype(str)
    print(f"ED-MSGNN run {edmsgnn_run.name}: {len(frame)} test rows, tau {frame['tau'].iloc[0]:.4f}", flush=True)

    # ---- gate analysis (cheap, first)
    gates = pd.read_parquet(edmsgnn_run / "gates_test.parquet")
    gt = gate_tables(gates, frame)
    for k, v in gt.items():
        if k != "joined":
            v.to_csv(OUT_TAB / f"wp12_gates_{k}.csv", index=False)
    plot_gates(gt["joined"], OUT_FIG / "gates_by_group_typology.png", seed)
    print("gate tables written", flush=True)

    shap_out = None if skip_shap else run_shap(n_sample=n_shap, seed=seed, allow_mismatch=allow_mismatch)
    if skip_gnn:
        return
    model, make_batch, ctx, _ = load_edmsgnn(edmsgnn_run)
    seeds_df = pick_seeds(frame, n_seeds, seed)
    case_rows = pick_case_rows(frame)
    print(f"explaining {len(seeds_df)} seeds + {len(case_rows)} case rows: {case_rows}", flush=True)
    out = run_gnn_explainer(model, make_batch, ctx, frame, seeds_df, case_rows, seed=seed)
    sd = out["seeds"]
    print(f"max |recomputed logit - saved score| over explained seeds: {np.abs(sd['logit_recomputed'] - sd['score_saved']).max():.3f} (saved scores come from fp16 GPU inference)", flush=True)
    sd.to_csv(OUT_TAB / "wp12_gnnexplainer_seeds.csv", index=False)
    out["edges"].to_csv(OUT_TAB / "wp12_gnnexplainer_edges.csv", index=False)
    fm = out["features"][out["features"]["category"] != "case"].groupby("feature")["mask"].mean().sort_values(ascending=False).reset_index()
    fm.to_csv(OUT_TAB / "wp12_gnnexplainer_feature_mask.csv", index=False)
    summ = summarise_fidelity(sd)
    summ.to_csv(OUT_TAB / "wp12_gnnexplainer_summary.csv", index=False)
    top_edge_laundering_share(out["edges"]).to_csv(OUT_TAB / "wp12_gnnexplainer_top_edges_laundering.csv", index=False)
    print(summ.round(3).to_string(index=False), flush=True)

    # ---- case studies
    if shap_out is not None:
        t = shap_out["tree"]["lgbm_all_sanitised"]
        fr = frame.set_index("row_id")
        rationale = {}
        if llm_run is not None and (Path(llm_run) / "llm_outputs.parquet").exists():
            lo = pd.read_parquet(Path(llm_run) / "llm_outputs.parquet")
            col = "rationale" if "rationale" in lo.columns else "output"
            rationale = dict(zip(lo["row_id"], lo[col]))
        gi = gates.set_index("row_id")
        rows = {typ: int(rid) for typ, rid in case_rows.items()}
        pos = [int(ctx.tx.index[ctx.tx["row_id"] == rid][0]) for rid in rows.values()]
        phi, _ = tree_contribs(t["kind"], t["model"], t["X"].iloc[pos], t["n_rounds"])
        case_tab = []
        for (typ, rid), ph, p in zip(rows.items(), phi, pos):
            top = pd.DataFrame({"feature": t["cols"], "shap": ph}).reindex(pd.Series(np.abs(ph)).sort_values(ascending=False).index).head(6)
            case_tab.append(top.assign(typology=typ, row_id=rid))
        pd.concat(case_tab).to_csv(OUT_TAB / "wp12_case_studies.csv", index=False)
        e_all = out["edges"]
        cases = [{"typology": typ, "src": int(ctx.tx["src"].iat[p]), "dst": int(ctx.tx["dst"].iat[p]),
                  "edges": e_all[(e_all["seed_row_id"] == rid) & (e_all["category"] == "case")],
                  "beta": gi.loc[rid, [c for c in gi.columns if c.startswith("beta_")]], "shap": ct[["feature", "shap"]]}
                 for (typ, rid), p, ct in zip(rows.items(), pos, case_tab)]
        plot_case_grid(OUT_FIG / "case_studies.png", cases)
        print(f"case figure: {', '.join(rows)}", flush=True)

    # ---- LLM rationale checks: only when language-model cascade output exists
    if llm_run is not None and (Path(llm_run) / "llm_outputs.parquet").exists():
        lo = pd.read_parquet(Path(llm_run) / "llm_outputs.parquet")
        lo = lo.rename(columns={c: "rationale" for c in ("output", "raw_output") if c in lo.columns and "rationale" not in lo.columns})
        rationale_checks(lo, out["edges"]).to_csv(OUT_TAB / "wp12_rationale_checks.csv", index=False)
        review_sheet(lo).to_csv(OUT_TAB / "rationale_review.csv", index=False)
        print("rationale checks written", flush=True)
    else:
        print("no llm_outputs.parquet: rationale checks skipped (pass --llm-run once the language-model cascade has produced it)", flush=True)
    (OUT_TAB / "wp12_meta.json").write_text(json.dumps({"edmsgnn_run": edmsgnn_run.name, "seed": seed, "n_shap_sample": n_shap,
                                                          "n_explained_seeds": int(len(sd)), "case_rows": case_rows}, indent=2))


def run_rationales(llm_runs: list[Path], edges_csv: Path = OUT_TAB / "wp12_gnnexplainer_edges.csv") -> pd.DataFrame:
    """LLM rationale checks for finished language-model cascade runs, reusing the saved explainer edges (no refit, no SHAP).

    Writes ``wp12_rationale_checks.csv`` (one row per rationale, column ``llm_run``), ``wp12_rationale_summary.csv`` and,
    for the first run, the 30-item ``rationale_review.csv`` (an existing sheet is kept so manual marks are never overwritten).
    """
    edges = pd.read_csv(edges_csv) if Path(edges_csv).exists() else None
    checks = []
    for i, run in enumerate(map(Path, llm_runs)):
        lo = pd.read_parquet(run / "llm_outputs.parquet")
        lo = lo.rename(columns={c: "rationale" for c in ("output", "raw_output") if c in lo.columns and "rationale" not in lo.columns})
        ck = rationale_checks(lo, edges).assign(llm_run=run.name)
        if "truncated" in lo.columns:
            ck["truncated"] = lo["truncated"].to_numpy()
        checks.append(ck)
        sheet = OUT_TAB / "rationale_review.csv"
        if i == 0 and not sheet.exists():
            review_sheet(lo).assign(llm_run=run.name).to_csv(sheet, index=False)
    c = pd.concat(checks, ignore_index=True)
    c.to_csv(OUT_TAB / "wp12_rationale_checks.csv", index=False)
    summ = c.groupby("llm_run").agg(n=("row_id", "size"), quotes_numbers=("n_numbers", lambda s: float((s > 0).mean())),
                                    mean_numbers=("n_numbers", "mean"), numeric_supported=("numeric_supported", "mean"),
                                    all_supported=("numeric_supported", lambda s: float((s.dropna() == 1).mean()) if s.notna().any() else float("nan")),
                                    n_with_explanation=("has_explanation", "sum"), edge_overlap=("edge_overlap", "mean"),
                                    **({"truncated": ("truncated", "mean")} if "truncated" in c.columns else {})).reset_index()
    summ.to_csv(OUT_TAB / "wp12_rationale_summary.csv", index=False)
    return summ
