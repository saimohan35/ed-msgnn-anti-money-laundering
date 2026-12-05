"""Evasion stress test: edited test tables, rebuilt artefacts, re-scoring of the trained models, summary tables.

Pipeline for one edited table (tag ``b{budget}_s{seed}`` for mixed operators, ``{op}_b{budget}_s{seed}`` for one):

1. :func:`edits.apply_edits` on the canonical table (test-split laundering components only) and
   :func:`check_invariants` (no edits outside test, label counts, amounts <= 2 decimals, no new merchant sender).
2. Derived artefacts in ``artifacts/transxion_edit/<tag>/`` (never in ``artifacts/transxion/``), always with the
   **existing fitted objects** (train-split cohorts, feature standardisation statistics, behaviour-model bin edges,
   the pretrained behaviour transformer, its cache standardisation):
   features (rebuilt for every row; train/val rows are compared with the originals), account events, behaviour cache
   (train/val rows are copied: they only depend on earlier, unedited transactions; test events are re-inferred),
   pair ids (inside ``finalize``), profile / text / validation-subset files (unchanged, copied).
3. Test re-scoring with the trained models of seed 0 (no retraining). Validation is unchanged: the saved
   ``preds_val.parquet`` of each model is reused, so the threshold and everything else taken from validation is
   identical to the original run. Predictions are written in the common format and scored only by
   :mod:`amlgnn.evaluate` (``n_boot = 0``: point estimates).

Labels and ``injected`` are never model inputs here; they enter only through ``evaluate``.
"""

from __future__ import annotations

import json
import shutil
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from amlgnn import edits, features
from amlgnn import evaluate as ev_mod
from amlgnn.config import REPO_ROOT, Config, make_run_dir, set_seed
from amlgnn.data import artifacts_dir, load_accounts, load_tx

BASE = "transxion"
EDIT_ROOT = REPO_ROOT / "artifacts" / "transxion_edit"
OUT = REPO_ROOT / "results" / "wp11"
RUNS = REPO_ROOT / "results" / "runs"
TABLES = REPO_ROOT / "results" / "tables"
FIGURES = REPO_ROOT / "results" / "figures" / "wp11"

BUDGETS = (0, 1, 2, 4)
MODELS = ("lgbm_all", "multi_pna", "seq_pretrained", "edmsgnn", "edmsgnn_no_beh", "edmsgnn_surp_none")
SOURCE_RUNS: dict[str, tuple[str, ...]] = {
    "lgbm_all": ("wp5_lgbm_all_sanitised_default_s0",),
    "multi_pna": ("wp7_multi_pna_sanitised_default_s0",),
    "seq_pretrained": ("wp7_seq_pretrained_sanitised_default_s0",),
    # the headline run; the lambda_rank-0.05 selection run is the same specification trained with the same seed
    "edmsgnn": ("wp9_edmsgnn_sanitised_default_s0", "wp9_edmsgnn_lam005_sanitised_default_s0"),
    "edmsgnn_no_beh": ("wp9_edmsgnn_no_beh_sanitised_default_s0",),
    "edmsgnn_surp_none": ("wp9_edmsgnn_surp_none_sanitised_default_s0",),
}
BEH_RUN = "wp6_beh_sanitised_default_s0"
LGBM_BEST = "lgbm_all_sanitised_default"
# files of artifacts/transxion that an edited table copies unchanged (static or fitted on train rows)
COPY_FILES = ("accounts.parquet", "profile.npy", "profile_meta.json", "text_emb.npy", "wp7_valsub.npy", "beh_meta.json",
              "wp7_featstats_SANITISED_T.json", "wp7_featstats_SANITISED_TBRG.json")
BEH_FILES = ("beh_state_src", "beh_state_dst", "beh_surp_src", "beh_surp_dst", "beh_hist")
METRICS = ("ap", "auc", "recall@0.5%", "case_recall@0.5%")


# --------------------------------------------------------------------------- tags


def tag_for(op: str, budget: int, seed: int) -> str:
    """Directory tag of an edited table; budget 0 is one table shared by every operator."""
    if budget == 0:
        return "b0_s0"
    return f"b{budget}_s{seed}" if op == "mixed" else f"{op}_b{budget}_s{seed}"


def variant_for(tag: str) -> str:
    return tag.replace("_s", "e")  # run ids end in _s<model seed>; keep the edit seed out of that pattern


def dataset_id(tag: str) -> str:
    return f"transxion_edit/{tag}"


def table_plan(budgets=BUDGETS, seeds=(0, 1, 2), ops=("mixed",), op_seeds=(0,)) -> list[tuple[str, int, int]]:
    """(op, budget, edit seed) in the order they should run: the full seed-0 mixed curve first, then per-operator
    curves, then the remaining seeds, so that a stopped job still has the main figure."""
    plan: list[tuple[str, int, int]] = []
    seen: set[str] = set()

    def add(op: str, b: int, s: int) -> None:
        t = tag_for(op, b, s)
        if t not in seen:
            seen.add(t)
            plan.append((op, b, s))

    pos = [b for b in budgets if b > 0]
    if 0 in budgets:
        add("mixed", 0, 0)
    for s in seeds[:1]:
        for b in pos:
            add("mixed", b, s)
    for op in ops:
        if op == "mixed":
            continue
        for s in op_seeds:
            for b in pos:
                add(op, b, s)
    for s in seeds[1:]:
        for b in pos:
            add("mixed", b, s)
    return plan


# --------------------------------------------------------------------------- base data


@dataclass
class Base:
    """The original (unedited) table and the fitted objects every edited table reuses."""

    tx: pd.DataFrame
    acc: pd.DataFrame
    is_merchant: np.ndarray
    n0: int  # number of train + val rows (the unedited prefix)
    cohorts: features.Cohorts
    orig_dir: Path = field(default_factory=lambda: artifacts_dir(BASE))

    @classmethod
    def load(cls) -> Base:
        tx = load_tx(BASE)
        acc = load_accounts(BASE)
        is_m = np.zeros(int(acc["acc"].max()) + 1, dtype=bool)
        is_m[acc["acc"].to_numpy()] = acc["is_merchant"].to_numpy(bool)
        split = tx["split"].astype(str).to_numpy()
        n0 = int((split != "test").sum())
        if not ((split[:n0] != "test").all() and (split[n0:] == "test").all()):
            raise ValueError("split must be train | val | test in time order")
        # fitted on train rows only (labels not used); train rows are never edited, so this is the original object
        return cls(tx, acc, is_m, n0, features.fit_cohorts(tx, acc, "SANITISED"))


def source_run(model: str) -> Path | None:
    """Directory of the trained seed-0 run of ``model`` (needs predictions, metrics and, for neural models, weights)."""
    for name in SOURCE_RUNS[model]:
        d = RUNS / name
        if (d / "metrics.json").exists() and (d / "preds_val.parquet").exists() and (model == "lgbm_all" or (d / "model.pt").exists()):
            return d
    return None


# --------------------------------------------------------------------------- invariants and table statistics


def _ids(log: pd.DataFrame, col: str) -> np.ndarray:
    vals = [int(r) for rows in log[col] for r in rows] if len(log) else []
    return np.asarray(vals, dtype=np.int64)


def _dec_ok(x: np.ndarray) -> bool:
    return bool((np.round(x, 2) == x).all())


def check_invariants(orig: pd.DataFrame, new: pd.DataFrame, log: pd.DataFrame, is_merchant: np.ndarray,
                     ctx: edits.EditContext | None = None) -> dict[str, bool]:
    """Invariant checks on one edited table; every value must be ``True``."""
    n0 = int((orig["split"].astype(str) != "test").sum())
    changed, added, dropped = (_ids(log, c) for c in ("raw_rows_changed", "raw_rows_added", "raw_rows_dropped"))
    inv: dict[str, bool] = {}
    cols = [c for c in orig.columns if c != "pair_id"]  # pair ids are relabelled by np.unique
    inv["train_val_prefix_identical"] = all(orig[c].iloc[:n0].reset_index(drop=True).equals(new[c].iloc[:n0].reset_index(drop=True))
                                           for c in cols)
    inv["test_rows_are_a_suffix"] = bool((new["split"].astype(str).iloc[:n0] != "test").all()
                                         and (new["split"].astype(str).iloc[n0:] == "test").all())
    o = orig.iloc[n0:].set_index("raw_row")
    n = new.iloc[n0:].set_index("raw_row")
    dropped_set = set(dropped.tolist())
    added_eff = np.asarray([r for r in added.tolist() if r not in dropped_set], dtype=np.int64)  # a later merge may drop a new row
    dropped_orig = np.asarray([r for r in dropped.tolist() if r in o.index], dtype=np.int64)
    touched = np.asarray(sorted((set(changed.tolist()) | set(added.tolist())) - dropped_set), dtype=np.int64)
    inv["raw_row_unique"] = bool(new["raw_row"].is_unique)
    inv["row_id_is_position"] = bool((new["row_id"].to_numpy() == np.arange(len(new))).all())
    inv["sorted_by_time"] = bool((np.diff(new["ts"].to_numpy().astype("datetime64[s]").astype(np.int64)) >= 0).all())
    untouched = o.index.difference(pd.Index(np.concatenate([changed, dropped])))
    same_cols = ["ts", "src", "dst", "amount", "amount_raw", "amount_recv_raw", "y", "injected", "fmt", "pay_cur", "recv_cur", "comp_id"]
    inv["untouched_test_rows_identical"] = bool(n.loc[untouched, same_cols].equals(o.loc[untouched, same_cols]))
    inv["dropped_rows_gone"] = bool(not n.index.isin(dropped).any())
    inv["added_rows_new"] = bool(len(added_eff) == 0 or (n.index.isin(added_eff).sum() == len(added_eff) and not o.index.isin(added_eff).any()))
    inv["row_count"] = bool(len(n) == len(o) + len(added_eff) - len(dropped_orig))
    inv["added_rows_laundering"] = bool(len(added_eff) == 0 or (n.loc[added_eff, "y"] == 1).all())
    inv["label_count"] = bool(int(n["y"].sum()) == int(o["y"].sum()) + len(added_eff) - len(dropped_orig)
                              and int(new["y"].sum() - n["y"].sum()) == int(orig["y"].sum() - o["y"].sum()))
    nt = n.loc[touched] if len(touched) else n.iloc[:0]
    inv["edited_rows_injected"] = bool(nt["injected"].all())
    inv["edited_rows_in_test_split"] = bool((nt["split"].astype(str) == "test").all())
    # rows whose amount an operator set (every inject_intermediary / adjust row; split / merge only relabel accounts and
    # keep the original amount, which for laundering rows has more than 2 decimals by construction of `injected`)
    amt_rows = set()
    for _, e in log.iterrows():
        if e["op"] in ("inject_intermediary", "adjust"):
            amt_rows |= set(int(r) for r in list(e["raw_rows_changed"]) + list(e["raw_rows_added"]))
    amt_rows = np.asarray(sorted(amt_rows - dropped_set), dtype=np.int64)
    ra = n.loc[amt_rows] if len(amt_rows) else n.iloc[:0]
    inv["operator_amounts_two_decimals"] = bool(all(_dec_ok(ra[c].to_numpy(np.float64)) for c in ("amount", "amount_raw", "amount_recv_raw")))
    ms_new = n.index[is_merchant[n["src"].to_numpy()]]
    ms_old = o.index[is_merchant[o["src"].to_numpy()]]
    inv["no_new_merchant_sender"] = bool(ms_new.isin(ms_old).all())
    if ctx is not None and len(n):
        inv["times_inside_test_range"] = bool(pd.Timestamp(n["ts"].min()) >= ctx.t_lo and pd.Timestamp(n["ts"].max()) <= ctx.t_hi)
    ok = True
    for _, e in log.iterrows():
        if e["op"] == "inject_intermediary":
            d = e["details"]
            ok &= bool(0.98 * d["amount"] - 0.01 <= d["amount_second"] <= d["amount"] + 1e-9)  # flow conserved up to the 2% fee
    inv["inject_flow_conserved"] = bool(ok)
    return inv


def table_stats(tx: pd.DataFrame, is_merchant: np.ndarray) -> dict[str, int]:
    """Residual-artefact counts of the test split (so a metric change can be told apart from an artefact change)."""
    t = tx[tx["split"].astype(str) == "test"]
    twin = t.duplicated(["ts_min", "src", "dst"], keep=False).to_numpy()  # `rule_twin_minute`: same ordered pair, same minute
    twin_u = t.duplicated(["ts_min", "pair_id"], keep=False).to_numpy()  # same unordered pair, same minute
    ms = is_merchant[t["src"].to_numpy()]
    y = t["y"].to_numpy() == 1
    return {"n_test": int(len(t)), "n_test_laundering": int(y.sum()), "n_test_injected": int(t["injected"].sum()),
            "merchant_sent_edges": int(ms.sum()), "merchant_sent_laundering": int((ms & y).sum()),
            "twin_rows_minute": int(twin.sum()), "twin_rows_minute_laundering": int((twin & y).sum()),
            "twin_rows_minute_unordered": int(twin_u.sum()), "twin_rows_minute_unordered_laundering": int((twin_u & y).sum())}


# --------------------------------------------------------------------------- artefacts of one edited table


def _check_prefix(new: pd.DataFrame, path: Path, n0: int, tol: float = 1e-4) -> float:
    """Largest |difference| between the rebuilt train/val feature rows and the saved originals (must be ~0)."""
    old = pd.read_parquet(path)
    worst = 0.0
    for c in old.columns:
        if not pd.api.types.is_numeric_dtype(old[c]):  # categorical profile columns
            if not old[c].iloc[:n0].astype(str).reset_index(drop=True).equals(new[c].iloc[:n0].astype(str).reset_index(drop=True)):
                raise AssertionError(f"feature {c}: train/val rows changed")
            continue
        a = old[c].to_numpy()[:n0].astype(np.float64)
        b = new[c].to_numpy()[:n0].astype(np.float64)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            raise AssertionError(f"feature {c}: NaN pattern of train/val rows changed")
        m = ~np.isnan(a)
        d = float(np.abs(a[m] - b[m]).max()) if m.any() else 0.0
        scale = 1.0 + (float(np.abs(a[m]).max()) if m.any() else 0.0)
        worst = max(worst, d / scale)
    if worst > tol:
        raise AssertionError(f"train/val feature rows differ from the originals (relative max {worst:.2e}); causality violated")
    return worst


def build_features(base: Base, tx: pd.DataFrame, dst: Path) -> dict:
    t0 = time.time()
    f = features.compute(tx, base.acc, "SANITISED", features.DEFAULT_GROUPS, cohorts=base.cohorts)
    worst = _check_prefix(f, base.orig_dir / "feat_SANITISED.parquet", base.n0)
    f.to_parquet(dst / "feat_SANITISED.parquet", index=False)
    return {"features_prefix_max_rel_diff": worst, "features_seconds": time.time() - t0}


def standardise_slice(arr: np.ndarray, stats: dict, lo: int) -> None:
    """In place: rows ``lo:`` of ``arr`` standardised with the stored train-row mean / std (never refitted)."""
    mu, sd = np.asarray(stats["mean"], np.float64), np.asarray(stats["std"], np.float64)
    arr[lo:] = ((np.asarray(arr[lo:], np.float64) - mu) / sd).astype(np.float32)


def build_behaviour(base: Base, tx: pd.DataFrame, dst: Path, device: str, batch: int = 8192) -> dict:
    """Behaviour cache for the edited table: train/val rows copied, test events re-inferred with the pretrained model."""
    import torch

    from amlgnn.models import behaviour as bh
    from amlgnn.sequences import AccountEvents

    t0 = time.time()
    n, n0 = len(tx), base.n0
    meta = json.loads((base.orig_dir / "beh_meta.json").read_text())
    ck = torch.load(RUNS / BEH_RUN / "model.pt", map_location="cpu")
    profile = np.load(base.orig_dir / "profile.npy")
    model = bh.make_model(profile, True, len(tx["fmt"].cat.categories))
    model.load_state_dict(ck["state"])
    ev = AccountEvents.build(tx, "SANITISED")
    ev.save(dst / "acc_events.npz")
    tok = bh.tokenise(tx, ev, base.is_merchant[: int(base.acc["acc"].max()) + 1], edges=bh.Edges.from_json(meta["edges"]))
    d = meta["d"]
    shapes = {"beh_state_src": (np.float16, d), "beh_state_dst": (np.float16, d), "beh_surp_src": (np.float32, len(meta["heads"])),
              "beh_surp_dst": (np.float32, len(meta["heads"])), "beh_hist": (np.int16, 2)}
    arrs = {k: np.lib.format.open_memmap(dst / f"{k}.npy", "w+", dt, (n, w)) for k, (dt, w) in shapes.items()}
    for k, a in arrs.items():
        a[:n0] = np.load(base.orig_dir / f"{k}.npy", mmap_mode="r")[:n0]
    out = {"state_src": arrs["beh_state_src"], "state_dst": arrs["beh_state_dst"], "nll_src": arrs["beh_surp_src"],
           "nll_dst": arrs["beh_surp_dst"], "hist": arrs["beh_hist"]}
    bh.infer(model, ev, tok, n, device, batch=batch, out=out, positions=np.flatnonzero(ev.row_id >= n0))
    for k, name in (("beh_surp_src", "surp_src"), ("beh_surp_dst", "surp_dst")):
        standardise_slice(arrs[k], meta["standardisation"][name], n0)
    for a in arrs.values():
        a.flush()
    return {"behaviour_seconds": time.time() - t0, "test_events": int((ev.row_id >= n0).sum())}


def build_table(base: Base, tx: pd.DataFrame, tag: str, device: str) -> dict:
    """Write every derived file the loaders need into ``artifacts/transxion_edit/<tag>/``."""
    dst = EDIT_ROOT / tag
    dst.mkdir(parents=True, exist_ok=True)
    for f in COPY_FILES:
        if not (base.orig_dir / f).exists():
            raise FileNotFoundError(f"{base.orig_dir / f}: fitted object missing; an edited table never refits it")
        shutil.copy(base.orig_dir / f, dst / f)
    tx.to_parquet(dst / "tx.parquet", index=False)
    info = build_features(base, tx, dst)
    info |= build_behaviour(base, tx, dst, device)
    return info


def clean_table(tag: str) -> None:
    shutil.rmtree(EDIT_ROOT / tag, ignore_errors=True)


# --------------------------------------------------------------------------- the models


def lgbm_booster(base: Base, check: bool = True):
    """Refit ``lgbm_all`` seed 0 with the selected hyper-parameters on the original features (tabular runs save no
    model), check that it reproduces the saved test predictions, cache the booster. Returns ``(booster, columns, info)``."""
    import lightgbm as lgb
    from sklearn.metrics import average_precision_score

    from amlgnn.models import tabular as tb

    cache = EDIT_ROOT / "_models"
    cache.mkdir(parents=True, exist_ok=True)
    mp, ip = cache / "lgbm_all_s0.txt", cache / "lgbm_all_s0.json"
    if mp.exists() and ip.exists():
        info = json.loads(ip.read_text())
        return lgb.Booster(model_file=str(mp)), info["columns"], info
    src = source_run("lgbm_all")
    if src is None:
        raise FileNotFoundError("results/runs/wp5_lgbm_all_sanitised_default_s0 (metrics.json, preds_val.parquet) is missing")
    F = pd.read_parquet(base.orig_dir / "feat_SANITISED.parquet")
    cols = tb.select_columns(F.columns, "TPBRG")
    X = F[cols]
    y = base.tx["y"].to_numpy(np.int8)
    split = base.tx["split"].astype(str).to_numpy()
    params = json.loads((base.orig_dir / "wp5_best" / f"{LGBM_BEST}.json").read_text())
    rows = {s: np.flatnonzero(split == s) for s in ("train", "val", "test")}
    tr = tb.sample_train_index(y, split, 0, tb.NEG_PER_FIT)
    m = lgb.LGBMClassifier(n_estimators=tb.MAX_ROUNDS, learning_rate=params["lr"], num_leaves=params["depth"],
                           min_child_samples=params["min_child"], subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           scale_pos_weight=params.get("scale_pos_weight", 1.0), random_state=0, n_jobs=-1, verbose=-1)
    m.fit(X.iloc[tr], y[tr], eval_X=X.iloc[rows["val"]], eval_y=y[rows["val"]], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(tb.EARLY_STOP, verbose=False)])
    n_rounds = int(m.best_iteration_)
    test = m.predict_proba(X.iloc[rows["test"]], num_iteration=n_rounds)[:, 1]
    saved = pd.read_parquet(src / "preds_test.parquet").set_index("row_id")["score"].reindex(rows["test"]).to_numpy()
    yt = y[rows["test"]]
    info = {"columns": cols, "n_rounds": n_rounds, "ap_refit": float(average_precision_score(yt, test)),
            "ap_saved_preds": float(average_precision_score(yt, saved)), "max_abs_score_diff": float(np.abs(test - saved).max()),
            "saved_metrics_ap": json.loads((src / "metrics.json").read_text())["ap"]}
    if check and abs(info["ap_refit"] - info["ap_saved_preds"]) > 1e-4:
        raise AssertionError(f"lgbm_all refit does not reproduce the saved test AP to 1e-4: {info}")
    m.booster_.save_model(str(mp))
    ip.write_text(json.dumps(info, indent=2))
    return m.booster_, cols, info


def score_lgbm(booster, cols: list[str], rows: np.ndarray, dst: Path, n_rounds: int) -> np.ndarray:
    F = pd.read_parquet(dst / "feat_SANITISED.parquet")
    return booster.predict(F[cols].iloc[rows], num_iteration=n_rounds).astype(np.float32)


def score_neural(model: str, ctx, src: Path, device: str, eval_batch: int) -> np.ndarray:
    """Test logits of a trained neural model on the edited ``ctx``; weights come from the original run."""
    import torch

    from amlgnn import edmsgnn_runs as er
    from amlgnn import neural_runs as nr
    from amlgnn.train import FitConfig, predict

    fc = FitConfig(eval_batch=eval_batch)
    set_seed(0)
    state = torch.load(src / "model.pt", map_location="cpu")
    if model in ("multi_pna", "seq_pretrained"):
        built = nr.build(model, ctx)
        built.model.load_state_dict(state)
        built.model.to(device)
        s = predict(built.model, built.make_batch, ctx.rows["test"], device, fc.eval_batch, fc.prefetch, fc.amp)
    else:
        built = er.build_ed(er.RUNS[model], ctx)
        built.model.load_state_dict(state)
        built.model.to(device)
        s, _ = er.predict_with_gates(built.model, built.make_batch, ctx.rows["test"], device, fc.eval_batch, fc.prefetch, fc.amp)
    if not np.isfinite(s).all():
        raise FloatingPointError(f"non-finite scores from {model}")
    del built
    return s


def write_run(model: str, op: str, budget: int, eseed: int, tx: pd.DataFrame, acc: pd.DataFrame, src: Path,
              test_scores: np.ndarray, extra: dict | None = None) -> dict:
    """Common-format predictions for the edited table, scored by ``evaluate`` (point estimates)."""
    tag = tag_for(op, budget, eseed)
    cfg = Config(dataset=BASE, wp="wp11", model=model, view="SANITISED", variant=variant_for(tag), seed=0,
                 params={"tag": tag, "op": op, "budget": budget, "edit_seed": eseed, "source_run": src.name, **(extra or {})})
    rd = make_run_dir(cfg, force=True)
    val_ids = tx["row_id"].to_numpy()[(tx["split"].astype(str) == "val").to_numpy()]
    pv = pd.read_parquet(src / "preds_val.parquet")
    if not np.array_equal(np.sort(pv["row_id"].to_numpy()), val_ids):
        raise ValueError("validation rows changed; edits must not touch them")
    pv.to_parquet(rd.path / "preds_val.parquet", index=False)
    test_ids = tx["row_id"].to_numpy()[(tx["split"].astype(str) == "test").to_numpy()]
    pd.DataFrame({"row_id": test_ids.astype(np.int32), "score": np.asarray(test_scores, np.float32)}).to_parquet(
        rd.path / "preds_test.parquet", index=False)
    return ev_mod.score_run(rd.path, tx=tx, accounts=acc, n_boot=0)


def run_done(model: str, op: str, budget: int, eseed: int) -> bool:
    return (RUNS / f"wp11_{model}_sanitised_{variant_for(tag_for(op, budget, eseed))}_s0" / "metrics.json").exists()


# --------------------------------------------------------------------------- one cell


def run_table(base: Base, op: str, budget: int, eseed: int, models=MODELS, device: str = "cuda", eval_batch: int = 512,
              keep: bool = False, log=print, after_cell=None) -> list[str]:
    """Build the edited table (if any model is still missing on it), score every missing model, return the models run."""
    todo = [m for m in models if not run_done(m, op, budget, eseed)]
    runnable = [m for m in todo if source_run(m) is not None]
    for m in set(todo) - set(runnable):
        log(f"   {m}: trained run not available, skipped")
    if not runnable:
        return []
    from amlgnn import neural_runs as nr

    tag = tag_for(op, budget, eseed)
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    ops = edits.OPERATOR_NAMES if op == "mixed" else (op,)
    t0 = time.time()
    new, elog = edits.apply_edits(base.tx, base.acc, budget, eseed, ops=ops)
    ctx_e = edits.make_context(base.tx, base.acc)
    inv = check_invariants(base.tx, new, elog, base.is_merchant, ctx_e)
    bad = [k for k, v in inv.items() if not v]
    if bad:
        raise AssertionError(f"{tag}: invariants violated: {bad}")
    stats = table_stats(new, base.is_merchant)
    applied = elog["op"].value_counts().to_dict() if len(elog) else {}
    (out / "edit_log.json").write_text(json.dumps(elog.to_dict("records"), default=int))
    (out / "stats.json").write_text(json.dumps({"tag": tag, "op": op, "budget": budget, "edit_seed": eseed, **stats,
                                                "edits_applied": applied, "invariants": inv}, indent=2))
    log(f"== {tag}: {len(elog)} edits {applied}; test rows {stats['n_test']}, merchant-sent {stats['merchant_sent_edges']}, "
        f"twin rows {stats['twin_rows_minute']} ({time.time() - t0:.0f}s)")
    info = build_table(base, new, tag, device)
    log(f"   artefacts built: features {info['features_seconds']:.0f}s (train/val rows max rel diff "
        f"{info['features_prefix_max_rel_diff']:.1e}), behaviour {info['behaviour_seconds']:.0f}s")
    (out / "build_info.json").write_text(json.dumps(info, indent=2))
    rows_test = np.flatnonzero((new["split"].astype(str) == "test").to_numpy())
    ctx = None
    for m in runnable:
        t1 = time.time()
        src = source_run(m)
        if m == "lgbm_all":
            booster, cols, linfo = lgbm_booster(base)
            scores = score_lgbm(booster, cols, rows_test, EDIT_ROOT / tag, linfo["n_rounds"])
        else:
            if ctx is None:
                ctx = nr.Context.load(dataset_id(tag), "SANITISED")
            scores = score_neural(m, ctx, src, device, eval_batch)
        met = write_run(m, op, budget, eseed, new, base.acc, src, scores)
        log(f"   {m}: AP {met['ap']:.4f} recall@0.5% {met['recall@0.5%']:.4f} case recall@0.5% "
            f"{met['case_level']['recall@0.5%']:.4f} ({time.time() - t1:.0f}s)")
        if after_cell is not None:
            after_cell()
    if not keep:
        import gc

        ctx = None
        gc.collect()  # release memory maps (Windows cannot delete mapped files)
        clean_table(tag)
    return runnable


# --------------------------------------------------------------------------- summaries


def collect(runs_dir: Path = RUNS) -> pd.DataFrame:
    """One row per stress-test run (run-id prefix wp11): model, op, budget, edit seed and the headline metrics."""
    import yaml

    rows = []
    for d in sorted(Path(runs_dir).glob("wp11_*")):
        mp, cp = d / "metrics.json", d / "config.yaml"
        if not (mp.exists() and cp.exists()):
            continue
        cfg = yaml.safe_load(cp.read_text(encoding="utf-8"))
        m = json.loads(mp.read_text(encoding="utf-8"))
        p = cfg["params"]
        rows.append({"model": cfg["model"], "op": p["op"], "budget": int(p["budget"]), "edit_seed": int(p["edit_seed"]),
                     "ap": m["ap"], "auc": m["auc"], "recall@0.5%": m["recall@0.5%"],
                     "case_recall@0.5%": m["case_level"]["recall@0.5%"], "n_test": m["n_test"], "n_pos_test": m["n_pos_test"],
                     "n_cases": m["case_level"]["n_cases"]})
    return pd.DataFrame(rows)


def expand_budget0(scores: pd.DataFrame) -> pd.DataFrame:
    """Budget 0 is one table; repeat it as the first point of every operator's curve (and of the mixed curve)."""
    ops = sorted(set(scores["op"]) - {"mixed"}) + ["mixed"]
    b0 = scores[scores["budget"] == 0]
    rest = scores[scores["budget"] > 0]
    rep = [b0.assign(op=o) for o in ops]
    return pd.concat([rest, *rep], ignore_index=True)


def curve_summary(scores: pd.DataFrame, metrics=METRICS) -> pd.DataFrame:
    """Mean, std, min and max over edit seeds per (model, op, budget)."""
    s = expand_budget0(scores)
    g = s.groupby(["model", "op", "budget"])
    out = g.size().rename("n_seeds").to_frame()
    for m in metrics:
        out[f"{m}_mean"], out[f"{m}_std"] = g[m].mean(), g[m].std(ddof=0)
        out[f"{m}_min"], out[f"{m}_max"] = g[m].min(), g[m].max()
    return out.reset_index()


def area_under_budget(summary: pd.DataFrame, metrics=METRICS) -> pd.DataFrame:
    """Trapezoid area of the seed-mean metric over budgets, ``area / (b_max - 0)`` and the retained share at b_max."""
    rows = []
    for (model, op), g in summary.groupby(["model", "op"]):
        g = g.sort_values("budget")
        b = g["budget"].to_numpy(np.float64)
        if len(b) < 2 or b[0] != 0:
            continue
        for m in metrics:
            v = g[f"{m}_mean"].to_numpy(np.float64)
            area = float(np.sum((v[1:] + v[:-1]) / 2 * np.diff(b)))
            rows.append({"model": model, "op": op, "metric": m, "budgets": "-".join(str(int(x)) for x in b), "area": area,
                         "area_normalised": area / float(b[-1] - b[0]), "value_b0": float(v[0]), "value_bmax": float(v[-1]),
                         "retained_at_bmax": float(v[-1] / v[0]) if v[0] > 0 else float("nan")})
    return pd.DataFrame(rows)


def collect_table_stats(out_dir: Path = OUT) -> pd.DataFrame:
    rows = []
    for p in sorted(Path(out_dir).glob("*/stats.json")):
        d = json.loads(p.read_text())
        d["edits_applied"] = json.dumps(d.pop("edits_applied", {}))
        d["invariants_ok"] = all(d.pop("invariants", {}).values())
        rows.append(d)
    return pd.DataFrame(rows)


def b0_check(runs_dir: Path = RUNS, models=MODELS) -> pd.DataFrame:
    """Budget 0 through the full rebuild versus each model's original test metrics (and scores)."""
    rows = []
    for m in models:
        d = Path(runs_dir) / f"wp11_{m}_sanitised_{variant_for('b0_s0')}_s0"
        src = source_run(m)
        if src is None or not (d / "metrics.json").exists():
            continue
        new, old = (json.loads((p / "metrics.json").read_text()) for p in (d, src))
        row = {"model": m, "source_run": src.name}
        for k in ("ap", "auc", "f1", "recall@0.1%", "recall@0.5%", "recall@1%", "precision@0.1%"):
            row[f"{k}_orig"], row[f"{k}_b0"] = old.get(k, float("nan")), new.get(k, float("nan"))
        row["case_recall@0.5%_orig"], row["case_recall@0.5%_b0"] = old["case_level"]["recall@0.5%"], new["case_level"]["recall@0.5%"]
        if (d / "preds_test.parquet").exists() and (src / "preds_test.parquet").exists():
            a = pd.read_parquet(d / "preds_test.parquet").set_index("row_id")["score"]
            b = pd.read_parquet(src / "preds_test.parquet").set_index("row_id")["score"].reindex(a.index)
            row["max_abs_score_diff"] = float(np.abs(a.to_numpy(np.float64) - b.to_numpy(np.float64)).max())
        else:  # predictions are not in the packed results
            row["max_abs_score_diff"] = float("nan")
        row["max_abs_metric_diff"] = float(np.nanmax([abs(row[f"{k}_b0"] - row[f"{k}_orig"]) for k in
                                                      ("ap", "auc", "f1", "recall@0.1%", "recall@0.5%", "recall@1%", "case_recall@0.5%")]))
        rows.append(row)
    return pd.DataFrame(rows)


LABEL = {"ap": "Average precision", "recall@0.5%": "Recall at 0.5% of alerts",
         "case_recall@0.5%": "Case-level recall at 0.5% of alerts", "auc": "ROC AUC"}


def plot_curves(summary: pd.DataFrame, out_dir: Path = FIGURES) -> list[Path]:
    """Figure 5.1: three metrics against the budget (mixed operations; band = range over edit seeds).
    Figure 5.2: case-level recall at 0.5% of alerts against the budget, one panel per operation."""
    from amlgnn import figstyle as fs

    fs.apply()
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    paths = []
    mixed = summary[summary["op"] == "mixed"]
    models = [m for m in MODELS if m in set(mixed["model"])]
    metrics = ("ap", "recall@0.5%", "case_recall@0.5%")
    if len(mixed):
        fig, grid = plt.subplots(2, 2, figsize=(fs.WIDTH, 5.0))
        axes, slot = [grid[0, 0], grid[0, 1], grid[1, 0]], grid[1, 1]
        for ax, met, letter in zip(axes, metrics, "abc"):
            for m in models:
                g = mixed[mixed["model"] == m].sort_values("budget")
                st = fs.model_line(m)
                ax.plot(g["budget"], g[f"{met}_mean"], **st)
                ax.fill_between(g["budget"], g[f"{met}_min"], g[f"{met}_max"], color=st["color"], alpha=0.12, lw=0)
            ax.set_xlabel("Edits per laundering case")
            ax.set_ylabel(LABEL[met].replace(" at 0.5%", "\nat 0.5%") if met.startswith("case") else LABEL[met])
            ax.set_xticks(sorted(set(mixed["budget"])))
            ax.set_ylim(0, 1.0 if met != "ap" else 0.45)
            fs.panel_label(ax, letter)
        handles, labels = axes[0].get_legend_handles_labels()
        slot.axis("off")  # the fourth cell holds the legend
        slot.legend(handles, labels, loc="center", fontsize=9)
        fig.tight_layout(w_pad=1.5, h_pad=1.5)
        paths.append(fs.save(fig, out_dir / "wp11_budget_curves.png"))
    ops = [o for o in edits.OPERATOR_NAMES if o in set(summary["op"])]
    if ops:
        ncol = 2 if len(ops) > 1 else 1
        nrow = -(-len(ops) // ncol)
        fig, grid = plt.subplots(nrow, ncol, figsize=(fs.WIDTH, 2.35 * nrow + 0.5), sharex=True, sharey=True,
                                 squeeze=False)
        axes = grid.ravel()
        for ax, o, letter in zip(axes, ops, "abcdefgh"):
            g0 = summary[summary["op"] == o]
            for m in models:
                g = g0[g0["model"] == m].sort_values("budget")
                ax.plot(g["budget"], g["case_recall@0.5%_mean"], **fs.model_line(m))
            ax.set_title(fs.OPERATION_LABEL.get(o, o))
            ax.set_xticks(sorted(set(g0["budget"])))
            ax.set_ylim(0, 1.0)
            fs.panel_label(ax, letter)
        for ax in grid[:, 0]:
            ax.set_ylabel("Case-level recall at\n0.5% of alerts")
        for ax in grid[-1]:
            ax.set_xlabel("Edits per laundering case")
        for ax in axes[len(ops):]:
            ax.axis("off")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.tight_layout(h_pad=1.5)
        fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0))
        paths.append(fs.save(fig, out_dir / "wp11_per_operator_case_recall.png"))
    return paths


def summarise(runs_dir: Path = RUNS, out_dir: Path = OUT, tables: Path = TABLES, figures: Path = FIGURES) -> dict[str, Path]:
    """Write ``results/tables/wp11_*.csv`` and the figures from the finished runs."""
    tables.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    scores = collect(runs_dir)
    if len(scores):
        paths["scores"] = tables / "wp11_scores.csv"
        scores.sort_values(["model", "op", "budget", "edit_seed"]).to_csv(paths["scores"], index=False)
        summ = curve_summary(scores)
        paths["summary"] = tables / "wp11_summary.csv"
        summ.to_csv(paths["summary"], index=False)
        paths["area"] = tables / "wp11_area_under_budget.csv"
        area_under_budget(summ).to_csv(paths["area"], index=False)
        for i, p in enumerate(plot_curves(summ, figures)):
            paths[f"figure{i}"] = p
    ts = collect_table_stats(out_dir)
    if len(ts):
        paths["table_stats"] = tables / "wp11_table_stats.csv"
        ts.to_csv(paths["table_stats"], index=False)
    b0 = b0_check(runs_dir)
    if len(b0):
        paths["b0_check"] = tables / "wp11_b0_check.csv"
        b0.to_csv(paths["b0_check"], index=False)
    return paths


# --------------------------------------------------------------------------- packing


def pack(out_zip: str | Path, with_preds: bool = False) -> int:
    """Zip what is finished (metrics, configs, edit logs, statistics; predictions only with ``with_preds``)."""
    keep: list[Path] = []
    for d in sorted(RUNS.glob("wp11_*")):
        for f in d.iterdir():
            if f.is_file() and f.suffix != ".pt" and (with_preds or not f.name.startswith("preds_")):
                keep.append(f)
    keep += [p for p in OUT.glob("**/*") if p.is_file()]
    keep += [p for p in (EDIT_ROOT / "_models").glob("*") if p.is_file()]
    keep += [p for p in TABLES.glob("wp11_*.csv")]
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for p in keep:
            z.write(p, p.relative_to(REPO_ROOT).as_posix())
    return len(keep)


def upload_files(models=MODELS) -> list[Path]:
    """Everything an empty checkout needs to run the stress test (what the user uploads to the GPU machine)."""
    o = artifacts_dir(BASE)
    files = [o / "tx.parquet", o / "feat_SANITISED.parquet", *(o / f"{k}.npy" for k in BEH_FILES), o / "wp5_best" / f"{LGBM_BEST}.json"]
    files += [o / f for f in COPY_FILES]
    files += [RUNS / BEH_RUN / "model.pt"]
    for m in models:
        d = source_run(m)
        if d is None:
            continue
        files += [d / n for n in ("metrics.json", "preds_val.parquet", "preds_test.parquet", "model.pt", "config.yaml") if (d / n).exists()]
    return [f for f in dict.fromkeys(files) if f.exists()]


def make_upload(out_zip: str | Path, models=MODELS) -> list[Path]:
    files = upload_files(models)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_STORED) as z:  # parquet / npy / pt do not compress; store for speed
        for p in files:
            z.write(p, p.relative_to(REPO_ROOT).as_posix())
    return files
