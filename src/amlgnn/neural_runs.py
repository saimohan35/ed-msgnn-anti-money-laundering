"""Run machinery for the neural baselines: data context, model/batch factories, tuning, seeds, scoring.

Tuning: the learning-rate grid {3e-4, 1e-3} is run with seed 0 per model and view; the winner on
``val_sub_ap`` is frozen for seeds 0-4. The seed-0 trial of the winning lr is the seed-0 run (its checkpoint is
reused, so no training is repeated). Search space, trials and winner go to ``results/tables/hparams.csv``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from amlgnn import evaluate as ev_mod
from amlgnn import inputs
from amlgnn.config import REPO_ROOT, Config, make_run_dir, resolve_device, set_seed
from amlgnn import wp13
from amlgnn.data import artifacts_dir, load_accounts, load_profile, load_tx
from amlgnn.models import behaviour as bh
from amlgnn.models import gnn_baselines as gnn
from amlgnn.models import seqclf
from amlgnn.sampler import Lookups, TemporalNeighbourSampler, collate
from amlgnn.sequences import AccountEvents, acc_events_path
from amlgnn.train import FitConfig, fit, predict, write_predictions

LR_GRID = (3e-4, 1e-3)
TX_COLS = ["row_id", "split", "ts", "ts_min", "src", "dst", "pair_id", "amount", "fmt", "y", "injected", "comp_id", "typology"]

# model -> (family, seed feature groups, priority)
MODEL_SPECS: dict[str, tuple[str, str, str]] = {
    "sage": ("gnn", "T", "main"),
    "gat_edge": ("gnn", "T", "main"),
    "multi_gin": ("gnn", "T", "main"),
    "multi_pna": ("gnn", "T", "main"),
    "multi_pna_tab": ("gnn", "TBRG", "main"),
    "seq_scratch": ("seq_scratch", "T", "main"),
    "seq_pretrained": ("seq_pretrained", "T", "main"),
    "graph_tf": ("gnn", "T", "extra"),
    "tgat": ("gnn", "T", "extra"),
}


@dataclass
class Context:
    """Everything a neural run needs for one dataset and view; built once and shared by all models."""

    dataset: str
    view: str
    tx: pd.DataFrame
    acc: pd.DataFrame
    y: np.ndarray
    split: np.ndarray
    events: AccountEvents
    profile: np.ndarray
    plan: inputs.TrainPlan
    val_sub: np.ndarray
    rows: dict[str, np.ndarray]
    _feat: dict
    _tok: object = None
    _sampler: object = None

    @classmethod
    def load(cls, dataset: str = "transxion", view: str = "SANITISED") -> Context:
        tx = load_tx(dataset, columns=TX_COLS)
        acc = load_accounts(dataset)
        y = tx["y"].to_numpy(np.int8)
        split = tx["split"].astype(str).to_numpy()
        path = acc_events_path(dataset, view)
        if path.exists():
            events = AccountEvents.load(path)
        else:
            events = AccountEvents.build(tx, view)
            events.save(path)
        plan = inputs.TrainPlan.build(y, split, tx["pair_id"].to_numpy(), tx["ts_min"].to_numpy(np.int64))
        vs = inputs.validation_subset(dataset, y, split, tx["pair_id"].to_numpy(), tx["ts_min"].to_numpy(np.int64))
        return cls(dataset, view, tx, acc, y, split, events, load_profile(dataset, len(acc)), plan, vs,
                   {s: np.flatnonzero(split == s) for s in ("train", "val", "test")}, {})

    def features(self, groups: str) -> np.ndarray:
        if groups not in self._feat:
            self._feat[groups], _ = inputs.load_feature_matrix(self.dataset, self.view, groups, self.split == "train")
        return self._feat[groups]

    def sampler(self) -> TemporalNeighbourSampler:
        if self._sampler is None:
            self._sampler = TemporalNeighbourSampler(self.tx, self.events, view=self.view)
        return self._sampler

    def tokens(self) -> bh.Tokens:
        if self._tok is None:
            self._tok = bh.tokenise(self.tx, self.events, self.acc["is_merchant"].to_numpy())
        return self._tok


@dataclass
class Built:
    model: torch.nn.Module
    make_batch: callable
    n_params: int
    info: dict


def _t(a: np.ndarray, dtype=None) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(a))
    return t.to(dtype) if dtype is not None else t


def build(name: str, ctx: Context, *, time_enc: bool = True, seed_groups: str | None = None) -> Built:
    """Model and batch builder for baseline ``name``; ``seed_groups`` overrides the default seed feature groups."""
    family, groups, _ = MODEL_SPECS[name]
    groups = seed_groups or groups
    seed_x = ctx.features(groups)
    p_dim = ctx.profile.shape[1]
    n_fmt = len(ctx.tx["fmt"].cat.categories)
    info = {"seed_groups": groups, "seed_dim": seed_x.shape[1]}

    if family == "gnn":
        edge_x = ctx.features("T")
        sampler = ctx.sampler()
        lookups = Lookups(edge_feat=edge_x, profile=ctx.profile)
        keep = ("node_p", "edge_x", "edge_dt", "edge_index", "edge_seed", "seed_x", "seed_src", "seed_dst")

        def make_batch(rows: np.ndarray) -> dict:
            b = collate(sampler.sample(rows), lookups)
            out = {k: b.tensors[k] for k in keep if k in b.tensors}
            out["seed_x"] = _t(seed_x[rows])
            return out

        kw = dict(p_dim=p_dim, edge_dim=edge_x.shape[1], seed_dim=seed_x.shape[1], time=time_enc)
        if name in ("multi_pna", "multi_pna_tab"):
            rng = np.random.default_rng(0)
            n_deg = min(2000, len(ctx.rows["train"]))
            samp_rows = np.sort(rng.choice(ctx.rows["train"], n_deg, replace=False))
            hi, ho = gnn.degree_histograms([make_batch(samp_rows[i:i + 500]) for i in range(0, n_deg, 500)])
            kw.update(deg_in=hi, deg_out=ho)
            info["deg_hist_train_rows"] = n_deg
        model = gnn.MODELS[name](**kw)
    elif family == "seq_scratch":
        tok = ctx.tokens()
        batcher = seqclf.SeqBatcher(ctx.events, tok, len(ctx.tx))

        def make_batch(rows: np.ndarray) -> dict:
            h = batcher.history(rows)
            return {"ctx": _t(h["ctx"]), "valid": _t(h["valid"]), "tgt": _t(h["tgt"]),
                    "prof": _t(ctx.profile[h["group"]]), "seed_x": _t(seed_x[rows])}

        model = seqclf.SeqScratch(p_dim, seed_x.shape[1], n_fmt)
    elif family == "seq_pretrained":
        d = artifacts_dir(ctx.dataset)
        c = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ("beh_state_src", "beh_state_dst", "beh_surp_src", "beh_surp_dst", "beh_hist")}
        n_heads = c["beh_surp_src"].shape[1]

        def make_batch(rows: np.ndarray) -> dict:
            return {"state_src": _t(np.asarray(c["beh_state_src"][rows], np.float32)),
                    "state_dst": _t(np.asarray(c["beh_state_dst"][rows], np.float32)),
                    "surp_src": _t(np.asarray(c["beh_surp_src"][rows], np.float32)),
                    "surp_dst": _t(np.asarray(c["beh_surp_dst"][rows], np.float32)),
                    "hist": _t(np.asarray(c["beh_hist"][rows], np.float32) / bh.L_CONTEXT),
                    "seed_x": _t(seed_x[rows])}

        model = seqclf.SeqPretrained(c["beh_state_src"].shape[1], n_heads, seed_x.shape[1])
    else:
        raise ValueError(name)
    return Built(model, make_batch, sum(p.numel() for p in model.parameters()), info)


# --------------------------------------------------------------------------- tuning and runs


def tune_dir(dataset: str) -> Path:
    p = artifacts_dir(dataset) / "wp7_tune"
    p.mkdir(exist_ok=True)
    return p


def trial_path(dataset: str, name: str, view: str, lr: float, variant: str = "default", batch_size: int = 0) -> Path:
    return tune_dir(dataset) / f"{name}_{view.lower()}_{variant}_bs{batch_size}_lr{lr:g}.pt"


def train_record(name: str, ctx: Context, lr: float, device: str, cfg: FitConfig, seed: int, **build_kw) -> dict:
    """Train one model with ``lr`` and ``seed``; return its state, log and ``val_sub_ap``."""
    set_seed(seed)
    built = build(name, ctx, **build_kw)
    fc = FitConfig(**{**cfg.__dict__, "lr": lr})
    t0 = time.time()
    res = fit(built.model, built.make_batch, ctx.plan, ctx.val_sub, ctx.y, device=device, seed=seed, cfg=fc)
    return {"state": {k: v.cpu() for k, v in built.model.state_dict().items()}, "lr": lr, "val_sub_ap": res.best_val_sub_ap,
            "best_epoch": res.best_epoch, "epochs_run": res.epochs_run, "stopped": res.stopped, "log": res.log,
            "train_seconds": time.time() - t0, "n_params": built.n_params, "info": built.info, "seed": seed}


def run_trial(name: str, ctx: Context, lr: float, device: str, cfg: FitConfig, variant: str = "default",
              force: bool = False, **build_kw) -> dict:
    """Seed-0 tuning trial; the record is cached so an interrupted tuning resumes."""
    path = trial_path(ctx.dataset, name, ctx.view, lr, variant, cfg.batch_size)
    if path.exists() and not force:
        return torch.load(path, map_location="cpu", weights_only=False)
    rec = train_record(name, ctx, lr, device, cfg, 0, **build_kw)
    torch.save(rec, path)
    return rec


def update_hparams(rows: list[dict], path: Path | None = None) -> None:
    path = path or REPO_ROOT / "results" / "tables" / "hparams.csv"
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        key = ["wp", "model", "view", "variant"]
        old = old.merge(new[key].drop_duplicates(), on=key, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        new = pd.concat([old, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)


def run_model(name: str, ctx: Context, seeds: list[int], device: str, cfg: FitConfig, *, variant: str = "default",
              force: bool = False, n_boot: int = ev_mod.N_BOOT, wp: str = "wp7", **build_kw) -> None:
    """Tune lr on seed 0, then train/score ``seeds``; each seed writes a run directory scored by ``evaluate``."""
    trials = [run_trial(name, ctx, lr, device, cfg, variant, force=False, **build_kw) for lr in LR_GRID]
    best = max(trials, key=lambda r: r["val_sub_ap"])
    update_hparams([{"wp": wp, "model": name, "view": ctx.view, "variant": variant,
                     "search_space": "lr in {3e-4, 1e-3}; hidden 64, 2 layers, dropout 0.1, focal gamma 2 alpha 0.75",
                     "batch_size": cfg.batch_size, "n_trials": len(LR_GRID), "lr": r["lr"], "val_sub_ap": r["val_sub_ap"], "winner": r["lr"] == best["lr"],
                     "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"], "stopped": r["stopped"]} for r in trials])
    print(f"== {name} [{ctx.view}] lr trials: " + ", ".join(f"{r['lr']:g}: {r['val_sub_ap']:.4f}" for r in trials)
          + f" -> {best['lr']:g}", flush=True)
    for seed in seeds:
        rcfg = Config(dataset=ctx.dataset, view=ctx.view, wp=wp, model=name, variant=variant, seed=seed, device=device,
                      params={"lr": best["lr"], "max_epochs": cfg.max_epochs, "patience": cfg.patience,
                              "batch_size": cfg.batch_size, "loss": cfg.loss, "n_neg": cfg.n_neg, "amp": cfg.amp,
                              "seed_groups": build_kw.get("seed_groups") or MODEL_SPECS[name][1]})
        rd = make_run_dir(rcfg, force=force)
        if rd.skip:
            print(f"   skip {rcfg.run_id}")
            if wp13.is_amlworld(ctx.dataset):
                wp13.score_notail(rd.path, ctx.tx, ctx.acc, n_boot)
            continue
        rec = best if seed == 0 else train_record(name, ctx, best["lr"], device, cfg, seed, **build_kw)
        set_seed(seed)
        built = build(name, ctx, **build_kw)
        built.model.load_state_dict(rec["state"])
        built.model.to(device)
        t0 = time.time()
        scores = {s: predict(built.model, built.make_batch, ctx.rows[s], device, cfg.eval_batch, cfg.prefetch, cfg.amp)
                  for s in ("val", "test")}
        for s, v in scores.items():
            if not np.isfinite(v).all():
                raise FloatingPointError(f"non-finite {s} scores in {rcfg.run_id}")
        write_predictions(rd.path, ctx.tx["row_id"].to_numpy(), ctx.split, ctx.rows, scores)
        pd.DataFrame(rec["log"]).to_csv(rd.path / "train_log.csv", index=False)
        torch.save(rec["state"], rd.path / "model.pt")
        (rd.path / "fit_info.json").write_text(json.dumps(
            {k: rec[k] for k in ("lr", "val_sub_ap", "best_epoch", "epochs_run", "stopped", "train_seconds", "n_params", "info", "seed")}
            | {"inference_seconds": time.time() - t0}, indent=2))
        met = ev_mod.score_run(rd.path, tx=ctx.tx, accounts=ctx.acc, n_boot=n_boot)
        print(f"   {rcfg.run_id}: val_sub_ap={rec['val_sub_ap']:.4f} test {wp13.fmt_metrics(met)} (epochs {rec['epochs_run']}, "
              f"train {rec['train_seconds']:.0f}s, infer {time.time() - t0:.0f}s)", flush=True)
        if wp13.is_amlworld(ctx.dataset):
            nt = wp13.score_notail(rd.path, ctx.tx, ctx.acc, n_boot)
            print(f"   {rcfg.run_id} notail: {wp13.fmt_metrics(nt)}", flush=True)
