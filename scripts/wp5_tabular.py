"""Tabular and rule baselines. Predictions go to results/runs/<run_id>/ and are scored by amlgnn.evaluate.

Per model: choose hyper-parameters on seed 0 by validation AP (cached in artifacts/<dataset>/wp5_best/),
then fit seeds 0-4 (or the seeds given). The test split is only predicted, never used for selection.

Run: ``uv run python scripts/wp5_tabular.py [--only lgbm_all xgb_edge] [--seeds 0 1 2 3 4] [--force]``

``--dataset amlworld`` runs ``lgbm_all`` (T+B+R+G, no profiles) and ``xgb_edge`` (T) under the run prefix
``wp13`` and scores each run on the full test split (``default``) and without the time tail (``notail``).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from amlgnn import evaluate as ev
from amlgnn import features, sanitize, wp13
from amlgnn.config import Config, make_run_dir, resolve_device
from amlgnn.data import artifacts_dir, load_accounts, load_tx
from amlgnn.models import tabular as tb

EVAL_COLS = ["row_id", "split", "ts", "ts_min", "src", "dst", "pair_id", "amount_raw", "zero_fee", "injected", "y", "comp_id", "typology"]


@dataclass(frozen=True)
class Spec:
    model: str
    kind: str          # xgb | lgbm | lr | rf | mlp | legacy
    view: str
    groups: str
    variant: str = "default"
    drop_type: bool = False

    @property
    def key(self) -> str:
        return f"{self.model}_{self.view.lower()}_{self.variant}"


SPECS = [
    Spec("rule_legacy", "legacy", "SANITISED", "BG"),
    Spec("lr", "lr", "SANITISED", "TP"),
    Spec("rf", "rf", "SANITISED", "TP"),
    Spec("xgb_edge", "xgb", "SANITISED", "T"),
    Spec("xgb_edge", "xgb", "RAW", "T"),
    Spec("xgb_profile", "xgb", "SANITISED", "TP"),
    Spec("xgb_profile", "xgb", "RAW", "TP"),
    Spec("lgbm_all", "lgbm", "SANITISED", "TPBRG"),
    Spec("lgbm_all_burst", "lgbm", "SANITISED", "TPBRGX"),
    Spec("lgbm_all_no_type", "lgbm", "SANITISED", "TBRG", drop_type=True),
    Spec("lgbm_all", "lgbm", "SANITISED", "TPB", variant="TPB"),
    Spec("lgbm_all", "lgbm", "SANITISED", "TPR", variant="TPR"),
    Spec("lgbm_all", "lgbm", "SANITISED", "TPG", variant="TPG"),
    Spec("mlp", "mlp", "SANITISED", "TPB"),
]


# AMLWorld: no profiles, so lgbm_all is T+B+R+G and the P / peer-group features do not exist.
AML_SPECS = [
    Spec("lgbm_all", "lgbm", "SANITISED", "TBRG"),
    Spec("xgb_edge", "xgb", "SANITISED", "T"),
]


def load_features(view: str, need_burst: bool, tx: pd.DataFrame, acc: pd.DataFrame, cache: dict, dataset: str = "transxion") -> pd.DataFrame:
    if view not in cache:
        cache[view] = pd.read_parquet(artifacts_dir(dataset) / f"feat_{view}.parquet")
    f = cache[view]
    if need_burst and "X_burst_pair" not in f.columns:
        p = artifacts_dir(dataset) / f"feat_{view}_burst.parquet"
        if not p.exists():
            features.compute(tx, acc, view, ("X",)).to_parquet(p, index=False)
        x = pd.read_parquet(p)
        assert (x["row_id"].to_numpy() == f["row_id"].to_numpy()).all()
        f = pd.concat([f, x.drop(columns="row_id")], axis=1)
        cache[view] = f
    return f


def best_params_path(spec: Spec, dataset: str = "transxion"):
    d = artifacts_dir(dataset) / "wp5_best"
    d.mkdir(exist_ok=True)
    return d / f"{spec.key}.json"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", help="model names or model:variant keys to run")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--reselect", action="store_true", help="redo the validation grid")
    ap.add_argument("--n-boot", type=int, default=ev.N_BOOT)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dataset", default="transxion", choices=["transxion", "amlworld"])
    args = ap.parse_args(argv)

    dataset = args.dataset
    wp = "wp5" if dataset == "transxion" else "wp13"
    specs = SPECS if dataset == "transxion" else AML_SPECS
    tx = load_tx(dataset, columns=EVAL_COLS)
    acc = load_accounts(dataset)
    y = tx["y"].to_numpy(np.int8)
    split = tx["split"].astype(str).to_numpy()
    device = resolve_device(args.device)
    cache: dict[str, pd.DataFrame] = {}

    for spec in specs:
        if args.only and spec.model not in args.only and spec.key not in args.only:
            continue
        print(f"== {spec.key} ({spec.kind}, groups {spec.groups})", flush=True)
        F = load_features(spec.view, "X" in spec.groups, tx, acc, cache, dataset)
        assert (F["row_id"].to_numpy() == tx["row_id"].to_numpy()).all()
        cols = tb.select_columns(F.columns, spec.groups, spec.drop_type)
        if spec.view == "SANITISED":
            sanitize.assert_clean(cols)
        X = F[cols]

        params: dict = {}
        if spec.kind in ("xgb", "lgbm"):
            bp = best_params_path(spec, dataset)
            if bp.exists() and not args.reselect:
                params = json.loads(bp.read_text())
            else:
                params = tb.select_tree_params(spec.kind, X, y, split, seed=0)
                bp.write_text(json.dumps(params, indent=2))
            print(f"   params {params}", flush=True)

        for seed in args.seeds:
            cfg = Config(dataset=dataset, wp=wp, model=spec.model, view=spec.view, variant=spec.variant, seed=seed,
                         params={"kind": spec.kind, "groups": spec.groups, "drop_type": spec.drop_type,
                                 "n_features": len(cols), "selected": params})
            rd = make_run_dir(cfg, force=args.force)
            if rd.skip:
                print(f"   skip {cfg.run_id}")
                if dataset == "amlworld":
                    wp13.score_notail(rd.path, tx, acc, args.n_boot)
                continue
            extra: dict = {}
            if spec.kind in ("xgb", "lgbm"):
                r = tb.fit_tree(spec.kind, X, y, split, params, seed)
            elif spec.kind == "lr":
                r = tb.fit_lr(X, y, split, seed)
            elif spec.kind == "rf":
                r = tb.fit_rf(X, y, split, seed)
            elif spec.kind == "mlp":
                r = tb.fit_mlp(X, y, split, seed, device=device)
            elif spec.kind == "legacy":
                r, extra["weights"] = tb.legacy_rule(X, y, split, seed)
            else:
                raise ValueError(spec.kind)
            for name, s in (("val", r.val_score), ("test", r.test_score)):
                m = split == name
                pd.DataFrame({"row_id": tx["row_id"].to_numpy()[m], "score": s.astype(np.float32)}).to_parquet(
                    rd.path / f"preds_{name}.parquet", index=False)
            (rd.path / "fit_info.json").write_text(json.dumps(
                {"val_ap": r.val_ap, "n_rounds": r.n_rounds, "params": r.params, "columns": cols, **extra}, indent=2))
            met = ev.score_run(rd.path, tx=tx, accounts=acc, n_boot=args.n_boot)
            print(f"   {cfg.run_id}: val_ap={r.val_ap:.4f} test {wp13.fmt_metrics(met)}", flush=True)
            if dataset == "amlworld":
                print(f"   {cfg.run_id} notail: {wp13.fmt_metrics(wp13.score_notail(rd.path, tx, acc, args.n_boot))}", flush=True)


if __name__ == "__main__":
    main()
