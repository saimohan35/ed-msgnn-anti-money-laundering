"""Run machinery for ED-MSGNN and its ablations.

``RUNS`` maps each run name of the ED-MSGNN results and ablation table to a ``RunSpec``; ``build_ed`` turns a spec and a
``neural_runs.Context`` into ``(model, make_batch)``; ``run_ed`` tunes the learning rate on seed 0 (same grid and
trial cache as the neural baselines), trains the seeds, writes ``preds_*.parquet`` and ``gates_{val,test}.parquet``
and scores the run with ``amlgnn.evaluate``. Labels are used only for the training loss, the rank loss and
``val_sub_ap``; ``make_batch`` never reads ``y`` or ``injected``.

Not implemented (optional extensions): ``edmsgnn_retro`` and ``edmsgnn_beh_finetune``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from amlgnn import evaluate as ev_mod
from amlgnn import wp13
from amlgnn.config import Config, make_run_dir, set_seed
from amlgnn.data import artifacts_dir
from amlgnn.features import time_key
from amlgnn.models import behaviour as bh
from amlgnn.models import seqclf
from amlgnn.models.edmsgnn import PAIR_K, EDConfig, EDDims, EDMSGNN, make_aux_loss
from amlgnn.neural_runs import LR_GRID, Context, _t, trial_path, update_hparams
from amlgnn.sampler import Lookups, collate
from amlgnn.sequences import BIG, PairEvents
from amlgnn.train import FitConfig, fit, prefetch, to_device, write_predictions

BEH_FILES = ("beh_state_src", "beh_state_dst", "beh_surp_src", "beh_surp_dst", "beh_hist")


# --------------------------------------------------------------------------- run table


@dataclass(frozen=True)
class RunSpec:
    streams: tuple[str, ...] = ("flow", "pair", "beh", "sem")
    surprise: str = "gated"            # flow-stream attention variant
    fusion: str = "gate"
    groups: str = "TBRG"               # seed feature groups x_e (neighbour edges always use T)
    view: str = "SANITISED"
    time: bool = True
    beh_kind: str = "cache"            # cache | scratch
    surp_source: str = "learned"       # learned | cohort
    text: str = "text_emb"             # text_emb | text_emb_profile
    no_type: bool = False
    lam_rank: float = 0.05             # selected over {0, 0.05, 0.5} on seed-0 val_sub_ap
    loss: str = "focal"                # focal | bce | wbce
    flow_layers: int = 2               # 0: flow stream = MLP([h_u^0 || h_v^0 || x_e]) (edmsgnn_no_flow)
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    priority: str = "main"


_FULL = ("flow", "pair", "beh", "sem")
_AB = (0, 1, 2)


def _without(s: str) -> tuple[str, ...]:
    return tuple(x for x in _FULL if x != s)


RUNS: dict[str, RunSpec] = {
    "edmsgnn": RunSpec(),
    "edmsgnn_raw": RunSpec(view="RAW", seeds=_AB, priority="extra"),
    "edmsgnn_no_flow": RunSpec(flow_layers=0, seeds=_AB),
    "edmsgnn_no_pair": RunSpec(streams=_without("pair"), seeds=_AB),
    "edmsgnn_no_beh": RunSpec(streams=_without("beh"), seeds=_AB),
    "edmsgnn_nosem": RunSpec(streams=_without("sem"), seeds=_AB),
    "edmsgnn_only_flow": RunSpec(streams=("flow",), seeds=_AB, priority="extra"),
    "edmsgnn_only_pair": RunSpec(streams=("pair",), seeds=_AB, priority="extra"),
    "edmsgnn_only_beh": RunSpec(streams=("beh",), seeds=_AB, priority="extra"),
    "edmsgnn_surp_feature": RunSpec(surprise="feature", seeds=_AB),
    "edmsgnn_surp_none": RunSpec(surprise="none", seeds=_AB),
    "edmsgnn_nosem_surp_none": RunSpec(streams=_without("sem"), surprise="none", seeds=_AB, priority="extra"),  # AMLWorld
    "edmsgnn_surp_cohort": RunSpec(surp_source="cohort", seeds=_AB, priority="extra"),
    "edmsgnn_beh_scratch": RunSpec(beh_kind="scratch", surprise="none", seeds=_AB),
    "edmsgnn_no_time": RunSpec(time=False, seeds=_AB),
    "edmsgnn_no_rank": RunSpec(lam_rank=0.0, seeds=_AB),
    "edmsgnn_lam005": RunSpec(lam_rank=0.05, seeds=(0,), priority="extra"),  # selection run for lambda_rank (seed 0 only)
    "edmsgnn_lam05": RunSpec(lam_rank=0.5, priority="extra"),               # larger lambda_rank, seeds 0-4
    "edmsgnn_bce": RunSpec(loss="bce", seeds=_AB),
    "edmsgnn_wbce": RunSpec(loss="wbce", seeds=_AB),
    "edmsgnn_concat": RunSpec(fusion="concat", seeds=_AB),
    "edmsgnn_burst": RunSpec(groups="TBRGX", seeds=_AB),
    "edmsgnn_no_tab": RunSpec(groups="T", seeds=_AB),
    "edmsgnn_sem_profile": RunSpec(text="text_emb_profile", seeds=_AB, priority="extra"),
    "edmsgnn_no_type": RunSpec(streams=_without("sem"), no_type=True, seeds=_AB),
}


# --------------------------------------------------------------------------- pair history


class PairHistory:
    """Last ``k`` transactions of the seed's pair strictly before the seed's time key.

    Per item: ``log1p(amount)`` (standardised with train rows), same direction as the seed, ``fmt`` code, age in
    seconds; plus ``log1p`` of the number of earlier pair transactions. Reads only features of earlier rows.
    """

    def __init__(self, tx: pd.DataFrame, view: str, train_mask: np.ndarray, k: int = PAIR_K):
        self.k = k
        self.ev = PairEvents.build(tx, view)
        self.tk, self.unit = time_key(tx, view)
        self.pair = tx["pair_id"].to_numpy(np.int64)
        la = np.log1p(tx["amount"].to_numpy(np.float64))
        self.mu, self.sd = float(la[train_mask].mean()), float(max(la[train_mask].std(), 1e-6))
        self.amt = ((la - self.mu) / self.sd).astype(np.float32)
        self.fmt = tx["fmt"].cat.codes.to_numpy(np.int64)
        self.role = (tx["src"].to_numpy() > tx["dst"].to_numpy()).astype(np.int8)

    def __call__(self, rows: np.ndarray) -> dict[str, torch.Tensor]:
        pair, tk = self.pair[rows], self.tk[rows]
        pos, _ = self.ev.last_k(pair, tk, self.k)
        valid = pos >= 0
        p = np.where(valid, pos, 0)
        r = self.ev.row_id[p].astype(np.int64)
        end = np.searchsorted(self.ev.keys, pair * BIG + np.maximum(tk, 0), side="left")
        cnt = np.log1p(end - self.ev.indptr[pair]).astype(np.float32)
        dt = np.where(valid, (tk[:, None] - self.ev.time_key[p]) * self.unit, 0).astype(np.float32)
        return {"pair_amt": _t(np.where(valid, self.amt[r], 0.0).astype(np.float32)),
                "pair_same": _t((self.ev.role[p] == self.role[rows][:, None]) & valid),
                "pair_fmt": _t(np.where(valid, self.fmt[r], 0)), "pair_dt": _t(dt),
                "pair_valid": _t(valid), "pair_cnt": _t(cnt)}


# --------------------------------------------------------------------------- builder


def feature_names(ctx: Context, groups: str) -> list[str]:
    """Column names of ``ctx.features(groups)`` (``ctx.feat_names`` if set, else the fitted-statistics file)."""
    given = getattr(ctx, "feat_names", {})
    if groups in given:
        return given[groups]
    st = json.loads((artifacts_dir(ctx.dataset) / f"wp7_featstats_{ctx.view}_{groups}.json").read_text())
    return st["columns"] + [f"{c}_isna" for c in st["flag"]]


def _neutral(x: np.ndarray, names: list[str], no_type: bool) -> np.ndarray:
    """``no_type``: the merchant-flag columns become constant (0 = the train mean after standardisation)."""
    if not no_type:
        return x
    x = x.copy()
    for j, c in enumerate(names):
        if "is_merchant" in c:
            x[:, j] = 0.0
    return x


@dataclass
class BuiltED:
    model: EDMSGNN
    make_batch: callable
    n_params: int
    info: dict = field(default_factory=dict)


def _beh_paths(ctx: Context, no_type: bool) -> dict[str, Path]:
    d, s = artifacts_dir(ctx.dataset), "_notype" if no_type else ""
    return {k: d / f"{k}{s}.npy" for k in BEH_FILES} | {"meta": d / f"beh_meta{s}.json"}


def build_ed(spec: RunSpec, ctx: Context, *, beh: dict | None = None, text: np.ndarray | None = None,
             surp: tuple[np.ndarray, np.ndarray] | None = None) -> BuiltED:
    """Model and batch builder for ``spec``. ``beh`` / ``text`` / ``surp`` inject arrays (synthetic tests); real runs
    load them from ``artifacts/``."""
    on = set(spec.streams)
    flow, pair_on, beh_on, sem_on = "flow" in on, "pair" in on, "beh" in on, "sem" in on
    sem_on = sem_on and not spec.no_type
    streams = tuple(s for s in spec.streams if s != "sem" or sem_on)
    d = artifacts_dir(ctx.dataset)
    n_tx = len(ctx.tx)

    seed_x = _neutral(ctx.features(spec.groups), feature_names(ctx, spec.groups), spec.no_type)
    edge_x = _neutral(ctx.features("T"), feature_names(ctx, "T"), spec.no_type)
    profile = np.zeros_like(ctx.profile) if spec.no_type else ctx.profile
    n_fmt = len(ctx.tx["fmt"].cat.categories)

    use_edge_surp = flow and spec.surprise != "none" and spec.flow_layers > 0
    cache = beh
    cohort = spec.surp_source == "cohort"
    if cache is None and (beh_on and spec.beh_kind == "cache" or use_edge_surp):
        paths = _beh_paths(ctx, spec.no_type)
        cache = {k: np.load(paths[k], mmap_mode="r") for k in BEH_FILES}
        cache["meta"] = json.loads(paths["meta"].read_text())
    if cache is not None and "meta" in cache:
        n_beh_heads = len(cache["meta"]["heads"])  # 6 for the default model, 5 for _notype
    else:
        n_beh_heads = cache["beh_surp_src"].shape[1] if cache is not None else 6
    # surprise source for BOTH the flow edges and the behaviour stream's seed surprise (states always from the cache)
    if surp is not None:
        surp_arrays = surp
    elif cohort:
        surp_arrays = (np.load(d / "beh_surp_src_cohort.npy", mmap_mode="r"), np.load(d / "beh_surp_dst_cohort.npy", mmap_mode="r"))
    elif cache is not None:
        surp_arrays = (cache["beh_surp_src"], cache["beh_surp_dst"])
    else:
        surp_arrays = None
    edge_surp = surp_arrays if use_edge_surp else None
    txt = None
    if sem_on:
        txt = text if text is not None else np.load(d / f"{spec.text}.npy")

    lookups = Lookups(edge_feat=edge_x, profile=profile, text_emb=txt,
                      beh_surp_src=edge_surp[0] if edge_surp else None, beh_surp_dst=edge_surp[1] if edge_surp else None)
    sampler = ctx.sampler() if flow or sem_on else None
    hist = PairHistory(ctx.tx, ctx.view, ctx.split == "train") if pair_on else None
    batcher = seqclf.SeqBatcher(ctx.events, ctx.tokens(), n_tx) if beh_on and spec.beh_kind == "scratch" else None
    flow_keys = ("node_p", "edge_x", "edge_dt", "edge_index", "seed_src", "seed_dst")

    def make_batch(rows: np.ndarray) -> dict:
        out: dict = {}
        if flow or sem_on:
            b = collate(sampler.sample(rows), lookups).tensors
            if flow:
                out.update({k: b[k] for k in flow_keys})
                out["seed_x"] = _t(seed_x[rows])
                if use_edge_surp:
                    out["edge_surp"] = b["edge_surp"]
            if sem_on:
                out["node_text"] = b["node_text"]
                out.setdefault("seed_src", b["seed_src"])
                out.setdefault("seed_dst", b["seed_dst"])
        if pair_on:
            out.update(hist(rows))
        if beh_on and spec.beh_kind == "cache":
            f = lambda k: _t(np.asarray(cache[k][rows], np.float32))
            out.update(state_src=f("beh_state_src"), state_dst=f("beh_state_dst"), surp_src=_t(np.asarray(surp_arrays[0][rows], np.float32)),
                       surp_dst=_t(np.asarray(surp_arrays[1][rows], np.float32)), hist=f("beh_hist") / bh.L_CONTEXT)
        if beh_on and spec.beh_kind == "scratch":
            h = batcher.history(rows)
            out.update(ctx=_t(h["ctx"]), valid=_t(h["valid"]), tgt=_t(h["tgt"]), prof=_t(profile[h["group"]]))
        return out

    cfg = EDConfig(streams=streams, layers=spec.flow_layers, surprise=spec.surprise, fusion=spec.fusion, time=spec.time, beh_kind=spec.beh_kind)
    dims = EDDims(p_dim=profile.shape[1], seed_dim=seed_x.shape[1], edge_dim=edge_x.shape[1],
                  surp_dim=2 * n_beh_heads, text_dim=0 if txt is None else txt.shape[1],
                  state_dim=cache["beh_state_src"].shape[1] if cache and beh_on and spec.beh_kind == "cache" else 64,
                  n_beh_heads=n_beh_heads, n_fmt=n_fmt)
    model = EDMSGNN(cfg, dims)
    info = {"streams": list(streams), "surprise": spec.surprise, "fusion": spec.fusion, "seed_groups": spec.groups,
            "seed_dim": dims.seed_dim, "beh_kind": spec.beh_kind, "flow_layers": spec.flow_layers, "surp_source": spec.surp_source,
            "no_type": spec.no_type, "n_beh_heads": n_beh_heads}
    return BuiltED(model, make_batch, sum(p.numel() for p in model.parameters()), info)


# --------------------------------------------------------------------------- inference with gates


@torch.no_grad()
def predict_with_gates(model: EDMSGNN, make_batch, rows: np.ndarray, device: str, batch: int = 512,
                       n_ahead: int = 3, amp: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Logits (n,) and fusion weights (n, n_streams) for ``rows`` in order."""
    model.eval()
    out = np.empty(len(rows), np.float32)
    beta = np.empty((len(rows), len(model.cfg.streams)), np.float32)
    blocks = [rows[i:i + batch] for i in range(0, len(rows), batch)]
    pos = 0
    for blk, b in prefetch(blocks, make_batch, n_ahead):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device == "cuda"):
            z = model(to_device(b, device))
        out[pos:pos + len(blk)] = z.float().cpu().numpy()
        beta[pos:pos + len(blk)] = model.last_beta.float().cpu().numpy()
        pos += len(blk)
    return out, beta


def write_gates(run_dir: Path, row_id: np.ndarray, rows_by_split: dict[str, np.ndarray], betas: dict[str, np.ndarray],
                streams: tuple[str, ...]) -> None:
    """``gates_{val,test}.parquet``: ``row_id`` plus one ``beta_<stream>`` column per active stream."""
    for name in ("val", "test"):
        df = pd.DataFrame(betas[name], columns=[f"beta_{s}" for s in streams])
        df.insert(0, "row_id", row_id[rows_by_split[name]].astype(np.int32))
        df.to_parquet(run_dir / f"gates_{name}.parquet", index=False)


# --------------------------------------------------------------------------- tuning and runs


def fit_config(spec: RunSpec, base: FitConfig | None = None) -> FitConfig:
    return replace(base or FitConfig(), loss=spec.loss)


def train_ed(name: str, spec: RunSpec, ctx: Context, lr: float, device: str, cfg: FitConfig, seed: int) -> dict:
    set_seed(seed)
    built = build_ed(spec, ctx)
    fc = replace(fit_config(spec, cfg), lr=lr)
    aux = make_aux_loss(ctx.tx["pair_id"].to_numpy(), spec.lam_rank) if spec.lam_rank > 0 else None
    t0 = time.time()
    res = fit(built.model, built.make_batch, ctx.plan, ctx.val_sub, ctx.y, device=device, seed=seed, cfg=fc, aux_loss=aux)
    return {"state": {k: v.cpu() for k, v in built.model.state_dict().items()}, "lr": lr, "val_sub_ap": res.best_val_sub_ap,
            "best_epoch": res.best_epoch, "epochs_run": res.epochs_run, "stopped": res.stopped, "log": res.log,
            "train_seconds": time.time() - t0, "n_params": built.n_params, "info": built.info, "seed": seed}


TUNED = ("edmsgnn", "edmsgnn_raw")
# Tuned runs and the run whose winner the ablations inherit, per dataset. AMLWorld has no semantic stream, so its
# headline model is edmsgnn_nosem; its optional ablation inherits that learning rate.
TUNED_BY_DATASET = {"transxion": TUNED, "amlworld": ("edmsgnn_nosem",)}
BASE_BY_DATASET = {"transxion": "edmsgnn", "amlworld": "edmsgnn_nosem"}


def _trial(name: str, spec: RunSpec, ctx: Context, lr: float, device: str, fc: FitConfig, force: bool, tag: str = "wp9") -> dict:
    path = trial_path(ctx.dataset, name, ctx.view, lr, tag, fc.batch_size)
    if path.exists() and not force:
        return torch.load(path, map_location="cpu", weights_only=False)
    rec = train_ed(name, spec, ctx, lr, device, fc, 0)
    torch.save(rec, path)
    return rec


def inherited_lr(ctx: Context, fc: FitConfig, tag: str = "wp9") -> float:
    """Learning rate of the base model's winner (seed-0 trials in the trial cache); every ablation uses it."""
    base = BASE_BY_DATASET.get(ctx.dataset, "edmsgnn")
    paths = [trial_path(ctx.dataset, base, "SANITISED", lr, tag, fc.batch_size) for lr in LR_GRID]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Ablations use the learning rate chosen for `{base}`, but its tuning trials are missing "
            f"({', '.join(p.name for p in missing)} in {paths[0].parent}). Run `{base}` first with the same --batch-size.")
    trials = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    return max(trials, key=lambda r: r["val_sub_ap"])["lr"]


def run_ed(name: str, ctx: Context, device: str, cfg: FitConfig, *, seeds: list[int] | None = None, force: bool = False,
           n_boot: int = ev_mod.N_BOOT, lr: float | None = None, wp: str = "wp9") -> None:
    """Tune lr on seed 0, train/score ``seeds`` (default: the run's ``seeds``), write predictions, gates and metrics.

    ``lr`` (optional) is the already chosen learning rate: no tuning and no trial cache is read. It lets a later
    session continue with the value an earlier session selected.
    """
    spec = RUNS[name]
    if spec.view != ctx.view:
        raise ValueError(f"{name} needs the {spec.view} view, context is {ctx.view}")
    seeds = list(spec.seeds) if seeds is None else seeds
    fc = fit_config(spec, cfg)
    tuned = name in TUNED_BY_DATASET.get(ctx.dataset, TUNED)
    if tuned and lr is None:
        trials = [_trial(name, spec, ctx, lr, device, fc, force, wp if wp13.is_amlworld(ctx.dataset) else "wp9") for lr in LR_GRID]
        best = max(trials, key=lambda r: r["val_sub_ap"])
        search = "lr in {3e-4, 1e-3} on seed 0"
        update_hparams([{"wp": wp, "model": name, "view": ctx.view, "variant": "default",
                         "search_space": f"{search}; d 64, 2 layers, 4 heads, dropout 0.1, focal gamma 2 alpha 0.75 (fixed), "
                                         f"lambda_rank {spec.lam_rank}", "batch_size": fc.batch_size, "n_trials": len(LR_GRID),
                         "lr": r["lr"], "val_sub_ap": r["val_sub_ap"], "winner": r["lr"] == best["lr"],
                         "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"], "stopped": r["stopped"]} for r in trials])
        best_lr, seed0 = best["lr"], best  # the winning seed-0 trial is the seed-0 run of the tuned model
    else:
        best_lr, seed0 = (lr if lr is not None else inherited_lr(ctx, fc, wp if wp13.is_amlworld(ctx.dataset) else "wp9")), None  # ablations: seed 0 is trained fresh with the edmsgnn winner
    for seed in seeds:
        rcfg = Config(dataset=ctx.dataset, view=ctx.view, wp=wp, model=name, variant="default", seed=seed, device=device,
                      params={"lr": best_lr, "lr_source": "tuned" if tuned else "base winner", "max_epochs": fc.max_epochs, "patience": fc.patience, "batch_size": fc.batch_size,
                              "loss": fc.loss, "lam_rank": spec.lam_rank, "n_neg": fc.n_neg, "amp": fc.amp,
                              "spec": {k: (list(v) if isinstance(v, tuple) else v) for k, v in spec.__dict__.items()}})
        rd = make_run_dir(rcfg, force=force)
        if rd.skip:
            print(f"   skip {rcfg.run_id}")
            if wp13.is_amlworld(ctx.dataset):
                wp13.score_notail(rd.path, ctx.tx, ctx.acc, n_boot)
            continue
        rec = seed0 if (seed == 0 and seed0 is not None) else train_ed(name, spec, ctx, best_lr, device, fc, seed)
        set_seed(seed)
        built = build_ed(spec, ctx)
        built.model.load_state_dict(rec["state"])
        built.model.to(device)
        t0 = time.time()
        res = {s: predict_with_gates(built.model, built.make_batch, ctx.rows[s], device, fc.eval_batch, fc.prefetch, fc.amp)
               for s in ("val", "test")}
        scores = {s: v[0] for s, v in res.items()}
        for s, v in scores.items():
            if not np.isfinite(v).all():
                raise FloatingPointError(f"non-finite {s} scores in {rcfg.run_id}")
        write_predictions(rd.path, ctx.tx["row_id"].to_numpy(), ctx.split, ctx.rows, scores)
        write_gates(rd.path, ctx.tx["row_id"].to_numpy(), ctx.rows, {s: v[1] for s, v in res.items()}, built.model.cfg.streams)
        pd.DataFrame(rec["log"]).to_csv(rd.path / "train_log.csv", index=False)
        torch.save(rec["state"], rd.path / "model.pt")
        (rd.path / "fit_info.json").write_text(json.dumps(
            {k: rec[k] for k in ("lr", "val_sub_ap", "best_epoch", "epochs_run", "stopped", "train_seconds", "n_params", "info", "seed")}
            | {"inference_seconds": time.time() - t0}, indent=2))
        met = ev_mod.score_run(rd.path, tx=ctx.tx, accounts=ctx.acc, n_boot=n_boot)
        print(f"   {rcfg.run_id}: val_sub_ap={rec['val_sub_ap']:.4f} test {wp13.fmt_metrics(met)}", flush=True)
        if wp13.is_amlworld(ctx.dataset):
            print(f"   {rcfg.run_id} notail: {wp13.fmt_metrics(wp13.score_notail(rd.path, ctx.tx, ctx.acc, n_boot))}", flush=True)


def main(argv: list[str] | None = None) -> None:
    import argparse

    from amlgnn.config import resolve_device

    ap = argparse.ArgumentParser(description="ED-MSGNN and its ablations")
    ap.add_argument("--run", nargs="+", required=True, choices=sorted(RUNS))
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--dataset", default="transxion")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch", type=int, default=512)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--lr", type=float, help="learning rate already selected on validation; skips tuning")
    ap.add_argument("--wp", help="run-id prefix (default wp9 for TransXion, wp13 for AMLWorld)")
    ap.add_argument("--n-boot", type=int, default=ev_mod.N_BOOT)
    a = ap.parse_args(argv)
    device = resolve_device(a.device)
    cfg = FitConfig(batch_size=a.batch_size, eval_batch=a.eval_batch, max_epochs=a.max_epochs)
    ctxs: dict[str, Context] = {}
    for name in a.run:
        v = RUNS[name].view
        ctxs.setdefault(v, Context.load(a.dataset, v))
        wp = a.wp or ("wp9" if a.dataset == "transxion" else "wp13")
        run_ed(name, ctxs[v], device, cfg, seeds=a.seeds, force=a.force, lr=a.lr, wp=wp, n_boot=a.n_boot)


if __name__ == "__main__":
    main()
