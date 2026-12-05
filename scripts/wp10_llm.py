"""Language-model cascade driver.

  # local machine (CPU): prompts for the top-3,000 val / test candidates of a finished ED-MSGNN run, plus the upload zip
  uv run python scripts/wp10_llm.py build --stage2-run results/runs/wp9_edmsgnn_sanitised_default_s0 --make-upload artifacts/wp10_upload.zip
  # AMLWorld circularity control (no profile sentences, tail-removed test, no in-context sample)
  uv run python scripts/wp10_llm.py build --dataset amlworld --stage2-run results/runs/wp13_edmsgnn_nosem_sanitised_default_s0 \
      --no-profile --exclude-tail --no-icl --tag amlworld --make-upload artifacts/wp10_amlworld_upload.zip

  # GPU (Colab L4): next-token Yes/No scores (+ rationales), resumable, zip after every (model, mode)
  python scripts/wp10_llm.py score --workdir artifacts/wp10/transxion --models phi4mini olmo3 --modes zero_shot few_shot \
      --rationales --pack-after wp10_out.zip

  # local machine: combination, controls, preds_*.parquet, evaluate.py scoring, tables
  uv run python scripts/wp10_llm.py combine --stage2-run results/runs/wp9_edmsgnn_sanitised_default_s0 --scores wp10_out.zip
"""

from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from amlgnn import evaluate as ev  # noqa: E402
from amlgnn.models import llm  # noqa: E402

N_RATIONALE = 200
TABLES = REPO / "results" / "tables"


def workdir_for(dataset: str, tag: str | None) -> Path:
    return REPO / "artifacts" / "wp10" / (tag or dataset)


# =========================================================================== build


def read_stage2(run: Path, universe: np.ndarray | None) -> dict[str, pd.DataFrame]:
    out = {}
    for sp in ("val", "test"):
        p = pd.read_parquet(run / f"preds_{sp}.parquet")
        if universe is not None:
            p = p[p["row_id"].isin(universe)]
        out[sp] = p.reset_index(drop=True)
    return out


def universe_rows(dataset: str, exclude_tail: bool) -> np.ndarray | None:
    """Row ids kept for evaluation: all rows, or (AMLWorld) the rows before the time tail."""
    if not exclude_tail:
        return None
    from amlgnn.audit_amlworld import MIN_DAY_TX, tail_mask, tail_start
    from amlgnn.data import load_tx

    tx = load_tx(dataset, columns=["row_id", "ts"])
    keep = ~tail_mask(tx, tail_start(tx["ts"], MIN_DAY_TX))
    return tx["row_id"].to_numpy()[keep]


def cmd_build(a: argparse.Namespace) -> None:
    from amlgnn.data import load_tx

    t0 = time.time()
    wd = workdir_for(a.dataset, a.tag)
    wd.mkdir(parents=True, exist_ok=True)
    run = Path(a.stage2_run)
    universe = universe_rows(a.dataset, a.exclude_tail)
    s2 = read_stage2(run, universe)
    ctx = llm.load_context(a.dataset, profile=not a.no_profile)
    yfull = load_tx(a.dataset, columns=["row_id", "y"])["y"].to_numpy()  # labels: few-shot, ICL sample, combiner fit only
    cand = {sp: llm.top_candidates(s2[sp]["row_id"].to_numpy(), s2[sp]["score"].to_numpy(), a.n_cand) for sp in ("val", "test")}
    icl = np.empty(0, np.int64) if a.no_icl else llm.icl_sample(s2["test"]["row_id"].to_numpy(), yfull, a.n_icl)
    shots = llm.select_fewshot(ctx, yfull)
    prompts = llm.prompt_table(ctx, yfull, cand, icl, shots)
    bad = {int(r): llm.forbidden_in_prompt(u) for r, u in zip(prompts["row_id"], prompts["user"]) if llm.forbidden_in_prompt(u)}
    if bad:
        raise SystemExit(f"forbidden fields in {len(bad)} prompts, e.g. {list(bad.items())[:3]}")
    prompts.to_parquet(wd / "prompts.parquet", index=False)
    rows = []
    for sp in ("val", "test"):
        d = s2[sp][s2[sp]["row_id"].isin(cand[sp])].copy()
        d = d.rename(columns={"score": "stage2"})
        d["split"] = sp
        d["y"] = np.where(sp == "val", yfull[d["row_id"].to_numpy()], np.nan)
        rows.append(d[["row_id", "split", "stage2", "y"]])
    pd.concat(rows, ignore_index=True).to_parquet(wd / "cand.parquet", index=False)
    meta = {"dataset": a.dataset, "stage2_run": run.name, "n_cand": a.n_cand, "n_prompts": int(len(prompts)),
            "n_val_cand": int(prompts["val_cand"].sum()), "n_test_cand": int(prompts["test_cand"].sum()),
            "n_icl": int(prompts["icl"].sum()), "profile": not a.no_profile, "exclude_tail": a.exclude_tail,
            "fewshot_row_ids": shots["row_id"].tolist(), "fewshot_answers": shots["answer"].tolist(),
            "mean_chars": float(prompts["user"].str.len().mean())}
    llm.json_dump(wd / "build_meta.json", meta)
    print(f"wrote {wd} in {time.time() - t0:.0f}s: {meta}")
    if a.make_upload:
        make_upload(Path(a.make_upload), wd)


def make_upload(out: Path, wd: Path) -> None:
    """Small zip for the GPU machine: the prompts, the candidate table and the code it needs (no data)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("prompts.parquet", "cand.parquet", "build_meta.json"):
            z.write(wd / f, f"{wd.relative_to(REPO).as_posix()}/{f}")
        for p in sorted((REPO / "src" / "amlgnn").rglob("*.py")):
            z.write(p, p.relative_to(REPO).as_posix())
        for f in ("wp10_llm.py", "wp10_chain.sh"):
            z.write(REPO / "scripts" / f, f"scripts/{f}")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


# =========================================================================== score (GPU)


def pack_outputs(zip_path: Path, wd: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for pat in ("scores_*.parquet", "rationale_*.parquet", "llm_meta_*.json", "determinism_*.json"):
            for p in sorted(wd.glob(pat)):
                z.write(p, f"{wd.relative_to(REPO).as_posix()}/{p.name}")
    print(f"packed {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)", flush=True)


def eval_prompts(prompts: pd.DataFrame) -> pd.DataFrame:
    return prompts[(prompts["val_cand"] | prompts["test_cand"] | prompts["icl"]) & ~prompts["fewshot"]].reset_index(drop=True)


def cmd_score(a: argparse.Namespace) -> None:
    import torch

    wd = Path(a.workdir)
    wd = wd if wd.is_absolute() else REPO / wd
    prompts = pd.read_parquet(wd / "prompts.parquet")
    cand = pd.read_parquet(wd / "cand.parquet")
    ev_prompts = eval_prompts(prompts)
    shots = llm.fewshot_pairs(prompts)
    for key in a.models:
        spec = llm.MODELS[key]
        info = llm.model_info(spec)
        print(f"{key}: {info}", flush=True)
        tok, model = llm.load_model(spec, info["revision"], quant4=a.quant4)
        yes, no = llm.answer_token_ids(tok)
        meta = {**info, "yes_ids": yes, "no_ids": no, "yes_tokens": [tok.decode([i]) for i in yes], "no_tokens": [tok.decode([i]) for i in no],
                "dtype": "4bit-nf4" if a.quant4 else str(llm.compute_dtype()).replace("torch.", ""), "torch": torch.__version__,
                "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
        import transformers
        meta["transformers"] = transformers.__version__
        llm.json_dump(wd / f"llm_meta_{key}.json", meta)
        for mode in a.modes:
            fs = shots if mode == "few_shot" else []
            cache = wd / f"scores_{key}_{mode}.parquet"
            t0 = time.time()
            if a.rationales_only:
                if not cache.exists():
                    print(f"{key} {mode}: no scores, rationales skipped", flush=True)
                    continue
                make_rationales(tok, model, spec, wd, mode, cand, prompts, pd.read_parquet(cache), a.max_new_tokens)
                if a.pack_after:
                    pack_outputs(Path(a.pack_after), wd)
                continue
            if a.determinism and not (wd / f"determinism_{key}_{mode}.json").exists():
                head = ev_prompts.head(a.determinism)
                r = []
                for k in range(2):
                    p = wd / f"_det_{key}_{mode}_{k}.parquet"
                    p.unlink(missing_ok=True)
                    r.append(llm.score_prompts(tok, model, spec, head, fs, p, use_prefix=not a.no_prefix_cache).set_index("row_id")["llm_logit"])
                    p.unlink(missing_ok=True)
                diff = float((r[0] - r[1].reindex(r[0].index)).abs().max())
                llm.json_dump(wd / f"determinism_{key}_{mode}.json", {"n": int(len(head)), "max_abs_logit_diff_rerun": diff,
                                                                   "identical": diff == 0.0})
                print(f"determinism {key} {mode}: max |dlogit| over {len(head)} prompts = {diff}", flush=True)
            if mode == "few_shot" and not a.no_prefix_cache and not (wd / f"determinism_{key}_{mode}_prefixcheck.json").exists():
                # the shared-prefix cache must agree with scoring whole prompts
                head = ev_prompts.head(6)
                s_pre = llm.score_prompts(tok, model, spec, head, fs, wd / f"_chk_a_{key}.parquet", use_prefix=True).set_index("row_id")["llm_logit"]
                s_full = llm.score_prompts(tok, model, spec, head, fs, wd / f"_chk_b_{key}.parquet", use_prefix=False).set_index("row_id")["llm_logit"]
                (wd / f"_chk_a_{key}.parquet").unlink(missing_ok=True)
                (wd / f"_chk_b_{key}.parquet").unlink(missing_ok=True)
                d = float((s_pre - s_full.reindex(s_pre.index)).abs().max())
                print(f"prefix-cache check {key}: max |dlogit| = {d:.4f}", flush=True)
                llm.json_dump(wd / f"determinism_{key}_{mode}_prefixcheck.json", {"max_abs_logit_diff_prefix_vs_full": d})
                if d > 0.5:
                    raise SystemExit("prefix cache disagrees with whole-prompt scoring; rerun with --no-prefix-cache")
            sc = llm.score_prompts(tok, model, spec, ev_prompts, fs, cache, limit=a.limit, use_prefix=not a.no_prefix_cache)
            print(f"{key} {mode}: {len(sc)} scores in {time.time() - t0:.0f}s", flush=True)
            if a.rationales:
                make_rationales(tok, model, spec, wd, mode, cand, prompts, sc, a.max_new_tokens)
            if a.pack_after:
                pack_outputs(Path(a.pack_after), wd)
        del model
        torch.cuda.empty_cache()


def top_after_rerank(cand: pd.DataFrame, scores: pd.DataFrame, n: int = N_RATIONALE) -> pd.DataFrame:
    """Top ``n`` test candidates after re-ranking with the combined score (combiner fitted on val candidates)."""
    s = scores.set_index("row_id")["llm_score"]
    _, comb = llm.cascade_scores(cand, s)
    t = cand[cand["split"] == "test"].reset_index(drop=True)
    t = t.assign(llm_score=s.reindex(t["row_id"]).to_numpy(), combined=comb["test"])
    order = ev.rank_order(t["combined"].to_numpy(), t["row_id"].to_numpy())
    return t.iloc[order[:n]].reset_index(drop=True).assign(final_rank=lambda d: np.arange(1, len(d) + 1))


def make_rationales(tok, model, spec, wd: Path, mode: str, cand: pd.DataFrame, prompts: pd.DataFrame, scores: pd.DataFrame,
                    max_new_tokens: int = llm.RATIONALE_TOKENS) -> None:
    out = wd / f"rationale_{spec.key}_{mode}.parquet"
    if out.exists():  # done, unless it was generated with another token limit (files from before the limit was stored count as 100)
        old = pd.read_parquet(out)
        old_limit = int(old["max_new_tokens"].iloc[0]) if "max_new_tokens" in old.columns else 100
        if old_limit == max_new_tokens:
            return
    top = top_after_rerank(cand, scores)
    users = prompts.set_index("row_id").loc[top["row_id"], "user"].tolist()
    t0 = time.time()
    trunc: list[bool] = []
    texts = llm.generate_rationales(tok, model, spec, users, max_new_tokens=max_new_tokens, truncated=trunc)
    top = top.assign(prompt=users, rationale=texts, truncated=trunc, max_new_tokens=max_new_tokens)
    top[["row_id", "prompt", "rationale", "llm_score", "stage2", "combined", "final_rank", "truncated", "max_new_tokens"]].to_parquet(out, index=False)
    print(f"rationales {spec.key} {mode}: {len(top)} in {time.time() - t0:.0f}s, {int(np.sum(trunc))} hit the {max_new_tokens}-token limit", flush=True)


# =========================================================================== combine (local machine)


def write_run(dataset: str, model: str, variant: str, params: dict, val: pd.DataFrame, test: pd.DataFrame, tx: pd.DataFrame,
              accounts: pd.DataFrame, n_boot: int, score: bool = True) -> Path:
    from amlgnn.config import Config, make_run_dir

    cfg = Config(dataset=dataset, view="SANITISED", seed=0, device="cpu", wp="wp10", model=model, variant=variant, params=params)
    rd = make_run_dir(cfg, force=True)
    val[["row_id", "score"]].to_parquet(rd.path / "preds_val.parquet", index=False)
    test[["row_id", "score"]].to_parquet(rd.path / "preds_test.parquet", index=False)
    if score:
        ev.score_run(rd.path, tx=tx, accounts=accounts, n_boot=n_boot)
    return rd.path


def cascade_preds(s2: dict[str, pd.DataFrame], cand: pd.DataFrame, comb: dict[str, np.ndarray]) -> dict[str, pd.DataFrame]:
    out = {}
    for sp in ("val", "test"):
        c = cand[cand["split"] == sp]
        sc = llm.final_scores(s2[sp]["row_id"].to_numpy(), s2[sp]["score"].to_numpy(), c["row_id"].to_numpy(), comb[sp])
        out[sp] = pd.DataFrame({"row_id": s2[sp]["row_id"].to_numpy(), "score": sc})
    return out


def read_scores(path: str | None, wd: Path) -> None:
    """Unpack the GPU outputs (a zip) into the working tree."""
    if path:
        with zipfile.ZipFile(path) as z:
            z.extractall(REPO)


def cmd_combine(a: argparse.Namespace) -> None:
    from amlgnn.data import load_accounts, load_tx

    wd = workdir_for(a.dataset, a.tag)
    read_scores(a.scores, wd)
    s2run = Path(a.stage2_run)
    meta_b = pd.read_json(wd / "build_meta.json", typ="series")
    universe = universe_rows(a.dataset, a.exclude_tail)
    s2 = read_stage2(s2run, universe)
    cand = pd.read_parquet(wd / "cand.parquet")
    prompts = pd.read_parquet(wd / "prompts.parquet")
    tx = load_tx(a.dataset, columns=ev.TX_COLUMNS)
    if universe is not None:
        tx = tx[tx["row_id"].isin(universe)]
    accounts = load_accounts(a.dataset)
    variant = "notail" if a.exclude_tail else "default"
    base = "edmsgnn_nosem" if a.dataset == "amlworld" else "edmsgnn"
    common = {"stage2_run": s2run.name, "n_cand": int(meta_b["n_cand"]), "combiner": "logistic regression on standardised [stage2_logit, llm_score], fitted on val candidates"}

    # reference: Stage 2 alone on the same rows
    if universe is not None:
        ref_path = write_run(a.dataset, f"{base}_stage2_ref", variant, {"stage2_run": s2run.name}, s2["val"], s2["test"], tx, accounts, a.n_boot)
    else:
        ref_path = s2run
    runs: dict[str, Path] = {"stage2": ref_path}
    stage_b: dict[str, dict] = {}
    test_c = cand[cand["split"] == "test"].reset_index(drop=True)

    def add(label: str, preds: dict[str, pd.DataFrame], model: str, params: dict) -> None:
        runs[label] = write_run(a.dataset, model, variant, {**common, **params}, preds["val"], preds["test"], tx, accounts, a.n_boot)
        print(f"  {label}: {runs[label].name}", flush=True)

    sb_cols: dict[str, np.ndarray] = {}
    for key in a.models:
        for mode in llm.MODES:
            sp = wd / f"scores_{key}_{mode}.parquet"
            if not sp.exists():
                print(f"no scores for {key} {mode}, skipped")
                continue
            sc = pd.read_parquet(sp)
            s = sc.set_index("row_id")["llm_score"]
            need = pd.concat([cand["row_id"]]).drop_duplicates()
            if not need.isin(s.index).all():
                print(f"{key} {mode}: scores missing for {int((~need.isin(s.index)).sum())} candidates, skipped")
                continue
            info = (wd / f"llm_meta_{key}.json")
            mi = pd.read_json(info, typ="series").to_dict() if info.exists() else {}
            lp = {"llm": llm.MODELS[key].hf_id, "mode": mode, "llm_revision": mi.get("revision"), "llm_license": mi.get("license")}
            comb_obj, comb = llm.cascade_scores(cand, s)
            name = f"{base}_llm_{key}_{mode}"
            add(f"{key}/{mode}/combined", cascade_preds(s2, cand, comb), name, {**lp, "coef_stage2_llm": comb_obj.coef.tolist()})
            # control: LLM score alone inside the candidates
            only = {sp_: cand[cand["split"] == sp_]["row_id"].map(s).to_numpy() for sp_ in ("val", "test")}
            add(f"{key}/{mode}/llm_only", cascade_preds(s2, cand, only), f"{base}_llmonly_{key}_{mode}", lp)
            sb_cols[f"{key}/{mode}: llm"] = test_c["row_id"].map(s).to_numpy()
            sb_cols[f"{key}/{mode}: combined"] = comb["test"]
            # rationales -> run dir
            rp = wd / f"rationale_{key}_{mode}.parquet"
            if rp.exists():
                r = pd.read_parquet(rp)
                top = top_after_rerank(cand, sc)
                if set(top["row_id"]) != set(r["row_id"]):
                    print(f"  WARNING {key} {mode}: GPU and local top-{N_RATIONALE} sets differ ({len(set(top['row_id']) ^ set(r['row_id']))} rows)")
                r.to_parquet(runs[f"{key}/{mode}/combined"] / "llm_outputs.parquet", index=False)
            # in-context baseline on the stratified sample (not a full-split prediction)
            if prompts["icl"].any() and s.reindex(prompts.loc[prompts["icl"], "row_id"]).notna().all():
                add_icl(a, key, mode, s, cand, prompts, tx, accounts, lp, runs)

    # structured-information control
    if a.lgbm_same_info and a.dataset == "transxion":
        s_l = lgbm_scores(a, wd, cand)
        comb_obj, comb = llm.cascade_scores(cand, s_l)
        add("lgbm_same_info/alone", cascade_preds(s2, cand, {sp_: cand[cand["split"] == sp_]["row_id"].map(s_l).to_numpy() for sp_ in ("val", "test")}),
            f"{base}_lgbmsame_alone", {"note": "LightGBM on the prompt's structured fields, candidates ordered by it alone"})
        add("lgbm_same_info/combined", cascade_preds(s2, cand, comb), f"{base}_lgbmsame", {"coef_stage2_lgbm": comb_obj.coef.tolist()})
        sb_cols["lgbm_same_info: alone"] = test_c["row_id"].map(s_l).to_numpy()
        sb_cols["lgbm_same_info: combined"] = comb["test"]

    results_table(a, runs, tx, accounts, test_c, sb_cols)


def add_icl(a, key, mode, s, cand, prompts, tx, accounts, lp, runs) -> None:
    """Score the in-context baseline: LLM score alone on the stratified test sample, flagged as not a full split."""
    icl_ids = prompts.loc[prompts["icl"], "row_id"].to_numpy()
    vids = cand.loc[cand["split"] == "val", "row_id"].to_numpy()
    val = pd.DataFrame({"row_id": vids, "score": s.reindex(vids).to_numpy()})
    test = pd.DataFrame({"row_id": icl_ids, "score": s.reindex(icl_ids).to_numpy()})
    keep = set(vids) | set(icl_ids)
    tx_sub = tx[tx["row_id"].isin(keep) & ((tx["split"].astype(str) == "val") | (tx["split"].astype(str) == "test"))]
    tx_sub = tx_sub[~((tx_sub["split"].astype(str) == "val") & ~tx_sub["row_id"].isin(vids)) & ~((tx_sub["split"].astype(str) == "test") & ~tx_sub["row_id"].isin(icl_ids))]
    runs[f"icl/{key}/{mode}"] = write_run(a.dataset, f"icl_llm_{key}_{mode}", "icl_sample", {**lp, "not_full_split": True, "sample": "all test positives + random negatives, 5000 rows",
                                                                                                 "val_side": "val candidates only (threshold-based metrics are not meaningful)"},
                                          val, test, tx_sub, accounts, a.n_boot)


def lgbm_scores(a, wd: Path, cand: pd.DataFrame) -> pd.Series:
    p = wd / "lgbm_same_info_scores.parquet"
    if p.exists():
        return pd.read_parquet(p).set_index("row_id")["score"]
    from amlgnn.data import load_accounts, load_tx

    ctx = llm.load_context(a.dataset, profile=True)
    y = load_tx(a.dataset, columns=["row_id", "y"])["y"].to_numpy()
    tx_t = load_tx(a.dataset, columns=["split", "src", "dst", "amount", "fmt", "ts_min"])
    acc_f = llm.account_struct(load_accounts(a.dataset), tx_t)
    model, cols = llm.fit_lgbm_same_info(ctx, acc_f, y)
    rows = cand["row_id"].to_numpy()
    X = llm.structured_features(ctx, rows, acc_f)[cols]
    sc = model.predict(X, raw_score=True)
    pd.DataFrame({"row_id": rows, "score": sc}).to_parquet(p, index=False)
    return pd.Series(sc, index=rows)


def results_table(a, runs: dict[str, Path], tx, accounts, test_c: pd.DataFrame, sb_cols: dict[str, np.ndarray]) -> None:
    metrics = ("ap", "precision@0.1%", "recall@0.1%")
    ref = runs["stage2"]
    rows = []
    sb = ev.stage_b_auc_within(test_c["row_id"].to_numpy(), {"stage2": test_c["stage2"].to_numpy(), **sb_cols}, tx, n_boot=a.n_boot)
    for label, path in runs.items():
        m = pd.read_json(path / "metrics.json", typ="series") if False else __import__("json").loads((path / "metrics.json").read_text())
        row = {"run": label, "run_dir": path.name, "ap": m["ap"], "precision@0.1%": m["precision@0.1%"], "recall@0.1%": m["recall@0.1%"],
               "stage_b_auc_full": (m.get("stage_b") or {}).get("auc"), "n_test": m["n_test"], "n_pos_test": m["n_pos_test"],
               "full_split": not label.startswith("icl/")}
        if label != "stage2" and not label.startswith("icl/"):
            for met in metrics:
                d = ev.paired_bootstrap(path, ref, met, tx=tx, accounts=accounts, n_boot=a.n_boot)
                row[f"{met}_diff"], row[f"{met}_lo"], row[f"{met}_hi"] = d["diff"], d["lo"], d["hi"]
        rows.append(row)
    tab = pd.DataFrame(rows)
    # Stage B AUC inside the candidate set (injected rows of the 3,000 test candidates)
    sbrows = [{"score": k, **{kk: vv for kk, vv in v.items()}} for k, v in sb.items() if isinstance(v, dict)]
    sbt = pd.DataFrame(sbrows)
    sbt["n_injected"], sbt["n_pos"] = sb["n_injected"], sb["n_pos"]
    suffix = f"_{a.tag}" if a.tag else ""
    TABLES.mkdir(parents=True, exist_ok=True)
    tab.to_csv(TABLES / f"wp10_results{suffix}.csv", index=False)
    sbt.to_csv(TABLES / f"wp10_stage_b_candidates{suffix}.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(tab.round(4).to_string(index=False))
    print(sbt.round(4).to_string(index=False))


# =========================================================================== cli


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--dataset", default="transxion")
    b.add_argument("--stage2-run", required=True)
    b.add_argument("--tag", default=None, help="working directory name under artifacts/wp10 (default: the dataset)")
    b.add_argument("--n-cand", type=int, default=llm.N_CAND)
    b.add_argument("--n-icl", type=int, default=llm.N_ICL)
    b.add_argument("--no-profile", action="store_true")
    b.add_argument("--exclude-tail", action="store_true")
    b.add_argument("--no-icl", action="store_true")
    b.add_argument("--make-upload", default=None)

    s = sub.add_parser("score")
    s.add_argument("--workdir", required=True)
    s.add_argument("--models", nargs="+", default=["phi4mini", "olmo3"], choices=list(llm.MODELS))
    s.add_argument("--modes", nargs="+", default=list(llm.MODES), choices=list(llm.MODES))
    s.add_argument("--rationales", action="store_true")
    s.add_argument("--quant4", action="store_true")
    s.add_argument("--no-prefix-cache", action="store_true")
    s.add_argument("--limit", type=int, default=None, help="score at most this many new prompts (smoke test)")
    s.add_argument("--determinism", type=int, default=0, help="score this many prompts twice and compare")
    s.add_argument("--pack-after", default=None)
    s.add_argument("--rationales-only", action="store_true", help="regenerate rationales from existing scores (no scoring, no checks)")
    s.add_argument("--max-new-tokens", type=int, default=llm.RATIONALE_TOKENS, help="rationale length limit")

    c = sub.add_parser("combine")
    c.add_argument("--dataset", default="transxion")
    c.add_argument("--stage2-run", required=True)
    c.add_argument("--tag", default=None)
    c.add_argument("--scores", default=None, help="zip from the GPU machine")
    c.add_argument("--models", nargs="+", default=list(llm.MODELS))
    c.add_argument("--exclude-tail", action="store_true")
    c.add_argument("--lgbm-same-info", action="store_true")
    c.add_argument("--n-boot", type=int, default=ev.N_BOOT)

    a = ap.parse_args(argv)
    {"build": cmd_build, "score": cmd_score, "combine": cmd_combine}[a.cmd](a)


if __name__ == "__main__":
    main()
