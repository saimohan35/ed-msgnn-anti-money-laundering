"""Pretrain the behaviour transformer, write the inference cache, run the stand-alone surprise baselines.

Stages (each skipped when its output exists, unless --force):
  train   -> results/runs/wp6_beh_sanitised_<variant>_s<seed>/model.pt, train_log.csv, pretrain.json
  cache   -> artifacts/<dataset>/beh_{state,surp}_{src,dst}[_notype].npy, beh_hist[_notype].npy, beh_meta[_notype].json
  runs    -> results/runs/wp6_surprise_only*/preds_{val,test}.parquet + metrics.json (scored by amlgnn.evaluate)

Variants: ``default`` (profile token, cp_type) and ``notype`` (no cp_type, no profile token; cache suffix ``_notype``).
A dataset without profiles (AMLWorld) only has the ``notype`` model, whose files carry no suffix (they are the
default files of that dataset) and whose run directory is ``wp6_beh_sanitised_notype_<dataset>_s<seed>``; the
cohort-frequency baselines are skipped (no occupation / age / industry to define cohorts).

Run: ``uv run python scripts/wp6_behaviour.py [--variant default notype] [--epochs 5] [--force]``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from amlgnn import evaluate as ev_mod
from amlgnn import features
from amlgnn.config import REPO_ROOT, Config, make_run_dir, resolve_device, set_seed
from amlgnn.data import artifacts_dir, has_profiles, load_accounts, load_profile, load_tx
from amlgnn.models import behaviour as bh
from amlgnn.sequences import AccountEvents, acc_events_path

TX_COLS = ["row_id", "ts", "ts_min", "src", "dst", "amount", "fmt", "split", "pair_id"]


def suffix(variant: str, dataset: str = "transxion") -> str:
    return "_notype" if variant == "notype" and has_profiles(dataset) else ""


def cache_paths(dataset: str, variant: str) -> dict[str, Path]:
    d, s = artifacts_dir(dataset), suffix(variant, dataset)
    return {k: d / f"{k}{s}.npy" for k in ("beh_state_src", "beh_state_dst", "beh_surp_src", "beh_surp_dst", "beh_hist")} | {
        "meta": d / f"beh_meta{s}.json"}


def standardise(train_rows: np.ndarray, arrs: dict[str, np.ndarray], chunk: int = 500_000) -> dict:
    """Standardise each (N, H) array in place with train-row mean/std; return the statistics."""
    stats = {}
    for name, a in arrs.items():
        tr = np.asarray(a[train_rows], dtype=np.float64)
        mu, sd = tr.mean(0), np.maximum(tr.std(0), 1e-6)
        for i in range(0, len(a), chunk):
            a[i:i + chunk] = ((np.asarray(a[i:i + chunk], dtype=np.float64) - mu) / sd).astype(np.float32)
        stats[name] = {"mean": mu.tolist(), "std": sd.tolist()}
    return stats


def write_preds(rd: Path, tx: pd.DataFrame, score: np.ndarray) -> None:
    split = tx["split"].astype(str).to_numpy()
    for name in ("val", "test"):
        m = split == name
        pd.DataFrame({"row_id": tx["row_id"].to_numpy()[m], "score": score[m].astype(np.float32)}).to_parquet(
            rd / f"preds_{name}.parquet", index=False)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", nargs="*", default=["default", "notype"], choices=["default", "notype"])
    ap.add_argument("--dataset", default="transxion")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--samples-per-epoch", type=int, default=2_000_000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n-boot", type=int, default=ev_mod.N_BOOT)
    args = ap.parse_args(argv)

    device = resolve_device(args.device)
    profiled = has_profiles(args.dataset)
    if not profiled:
        args.variant = ["notype"]
    tx = load_tx(args.dataset, columns=TX_COLS)
    ev_cols = ["row_id", "split", "y", "injected", "src", "comp_id", "typology"]
    full = load_tx(args.dataset, columns=ev_cols)
    acc = load_accounts(args.dataset)
    n_tx, n_acc = len(tx), len(acc)
    events = AccountEvents.load(acc_events_path(args.dataset, "SANITISED"))
    assert events.n_groups == n_acc
    profile = load_profile(args.dataset, n_acc)
    is_m = acc["is_merchant"].to_numpy()
    tok = bh.tokenise(tx, events, is_m)
    n_fmt = len(tx["fmt"].cat.categories)
    print(f"tokenised {len(events.row_id):,} events; edges: amount {len(tok.edges.amount)}, dt {len(tok.edges.dt)}", flush=True)

    # cohort codes per event (cohorts are static account metadata; frequencies fitted on train events)
    if profiled:
        cid = features.cohort_ids(acc)
        names = sorted(cid.unique())
        cohort_of_acc = pd.Categorical(cid, categories=names).codes.astype(np.int64)
        ev_cohort = cohort_of_acc[tok.group]

    for variant in args.variant:
        with_type = variant == "default"
        heads = bh.HEADS if with_type else bh.HEADS_NOTYPE
        print(f"== variant {variant}", flush=True)
        cfg = Config(dataset=args.dataset, wp="wp6", model="beh", variant=variant if profiled else f"{variant}_{args.dataset}", seed=args.seed,
                     params={"epochs": args.epochs, "samples_per_epoch": args.samples_per_epoch, "L": bh.L_CONTEXT,
                             "d": 64, "heads": list(heads)})
        run_path = (REPO_ROOT / cfg.paths.results / cfg.run_id).resolve()
        need_train = args.force or not (run_path / "model.pt").exists()
        if need_train:
            make_run_dir(cfg, force=True)
        set_seed(args.seed)
        model = bh.make_model(profile, with_type, n_fmt)
        if need_train:
            log: list = []
            res = bh.train(model, events, tok, device=device, seed=args.seed, epochs=args.epochs,
                           samples_per_epoch=args.samples_per_epoch, log=log)
            torch.save({"state": model.state_dict(), "with_type": with_type, "edges": tok.edges.to_json()}, run_path / "model.pt")
            pd.DataFrame(log).to_csv(run_path / "train_log.csv", index=False)
            (run_path / "pretrain.json").write_text(json.dumps(res, indent=2))
        else:
            model.load_state_dict(torch.load(run_path / "model.pt", map_location="cpu")["state"])
            print("   model.pt exists, skipping training")

        paths = cache_paths(args.dataset, variant)
        if not paths["meta"].exists() or args.force or need_train:
            H, d = len(heads), model.d
            out = {
                "state_src": np.lib.format.open_memmap(paths["beh_state_src"], "w+", np.float16, (n_tx, d)),
                "state_dst": np.lib.format.open_memmap(paths["beh_state_dst"], "w+", np.float16, (n_tx, d)),
                "nll_src": np.lib.format.open_memmap(paths["beh_surp_src"], "w+", np.float32, (n_tx, H)),
                "nll_dst": np.lib.format.open_memmap(paths["beh_surp_dst"], "w+", np.float32, (n_tx, H)),
                "hist": np.lib.format.open_memmap(paths["beh_hist"], "w+", np.int16, (n_tx, 2)),
            }
            bh.infer(model, events, tok, n_tx, device, out=out)
            train_rows = np.flatnonzero((tx["split"].astype(str) == "train").to_numpy())
            raw_val = {k: np.asarray(out[k][np.flatnonzero((tx["split"].astype(str) == "val").to_numpy())]) for k in ("nll_src", "nll_dst")}
            raw_train = {k: np.asarray(out[k][train_rows]) for k in ("nll_src", "nll_dst")}
            raw_test = {k: np.asarray(out[k][np.flatnonzero((tx["split"].astype(str) == "test").to_numpy())]) for k in ("nll_src", "nll_dst")}
            stats = standardise(train_rows, {"surp_src": out["nll_src"], "surp_dst": out["nll_dst"]})
            for v in out.values():
                v.flush()
            loss = {s: {h: float(np.concatenate([r["nll_src"][:, j], r["nll_dst"][:, j]]).mean()) for j, h in enumerate(heads)}
                    for s, r in (("train", raw_train), ("val", raw_val), ("test", raw_test))}
            for s in loss:
                loss[s]["total"] = float(sum(loss[s][h] for h in heads))
            paths["meta"].write_text(json.dumps({
                "variant": variant, "heads": list(heads), "L": bh.L_CONTEXT, "d": model.d, "n_tx": n_tx,
                "standardisation": stats, "standardised_on": "train-split rows, per endpoint and head",
                "edges": tok.edges.to_json(), "next_event_loss_by_split": loss,
                "note": "surp_src / surp_dst hold standardised per-head NLL of the transaction's own fields from "
                        "that endpoint's view; hist = prior events per endpoint capped at 32.",
            }, indent=2))
            print(f"   cache written; next-event loss train {loss['train']['total']:.4f} val {loss['val']['total']:.4f} "
                  f"test {loss['test']['total']:.4f}", flush=True)
        else:
            print("   cache exists, skipping")
        meta = json.loads(paths["meta"].read_text())

        # frequency baselines (label-free, fitted on train events) and the loss comparison on val events
        nll_glob = bh.frequency_nll(tok, heads, None, 1)
        val_ev = tok.split == 1
        cmp = {"model": meta["next_event_loss_by_split"]["val"]["total"],
               "unconditional_frequency": float(nll_glob[val_ev].sum(1).mean())}
        if profiled:
            nll_coh = bh.frequency_nll(tok, heads, ev_cohort, len(names))
            cmp["cohort_frequency"] = float(nll_coh[val_ev].sum(1).mean())
        (artifacts_dir(args.dataset) / f"wp6_val_loss_comparison{suffix(variant, args.dataset)}.json").write_text(json.dumps(cmp, indent=2))
        print(f"   val next-event loss: {cmp}", flush=True)
        if variant != "default" or not profiled:
            continue

        # stand-alone surprise runs: no labels anywhere
        s_src = np.load(paths["beh_surp_src"], mmap_mode="r")
        s_dst = np.load(paths["beh_surp_dst"], mmap_mode="r")
        score_model = np.asarray(s_src, dtype=np.float64).sum(1) + np.asarray(s_dst, dtype=np.float64).sum(1)
        c_src, c_dst = bh.scatter_endpoints(events, nll_coh, n_tx)
        train_rows = np.flatnonzero((tx["split"].astype(str) == "train").to_numpy())
        cst = standardise(train_rows, {"c_src": c_src, "c_dst": c_dst})
        score_coh = c_src.astype(np.float64).sum(1) + c_dst.astype(np.float64).sum(1)
        (artifacts_dir(args.dataset) / "wp6_cohort_surprise_stats.json").write_text(json.dumps(cst))
        # standardised cohort-frequency surprise, same layout as beh_surp_*; input of the `edmsgnn_surp_cohort` ablation
        np.save(artifacts_dir(args.dataset) / "beh_surp_src_cohort.npy", c_src.astype(np.float32))
        np.save(artifacts_dir(args.dataset) / "beh_surp_dst_cohort.npy", c_dst.astype(np.float32))
        for model_name, score in (("surprise_only", score_model), ("surprise_only_cohort", score_coh)):
            rcfg = Config(dataset=args.dataset, wp="wp6", model=model_name, variant="default", seed=args.seed,
                          params={"score": "sum of 12 standardised surprise values (6 heads x 2 endpoints)", "labels_used": False})
            r = make_run_dir(rcfg, force=args.force)
            if r.skip:
                print(f"   skip {rcfg.run_id}")
                continue
            write_preds(r.path, full, score)
            met = ev_mod.score_run(r.path, tx=full, accounts=acc, n_boot=args.n_boot)
            print(f"   {rcfg.run_id}: ap={met['ap']:.4f} auc={met['auc']:.4f} stage_a_auc={met['stage_a']['auc']:.4f} "
                  f"stage_b_auc={met['stage_b']['auc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
