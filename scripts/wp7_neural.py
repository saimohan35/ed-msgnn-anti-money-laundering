"""Neural baselines (GNN and sequence families) on the shared temporal sampler and `train.py` loop.

Per model and view: learning-rate grid {3e-4, 1e-3} on seed 0 by `val_sub_ap` (cached under
artifacts/<dataset>/wp7_tune/), then the winner is frozen for the requested seeds. Predictions are scored by
`amlgnn.evaluate` only. Hyper-parameter trials go to results/tables/hparams.csv.

Existing runs (metrics.json) are skipped; tuning trials are cached. Run (unbuffered):
``uv run python -u scripts/wp7_neural.py --models sage gat_edge --seeds 0 1 2 3 4 [--view RAW] [--max-epochs 40]``
"""

from __future__ import annotations

import argparse

from amlgnn import evaluate as ev_mod
from amlgnn.config import resolve_device
from amlgnn.neural_runs import MODEL_SPECS, Context, run_model
from amlgnn.train import FitConfig


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="*", default=[m for m, s in MODEL_SPECS.items() if s[2] == "main"], choices=list(MODEL_SPECS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--view", default="SANITISED", choices=["SANITISED", "RAW"])
    ap.add_argument("--dataset", default="transxion")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=128, help="seeds per batch (128 on every machine)")
    ap.add_argument("--n-neg", type=int, default=60_000)
    ap.add_argument("--eval-batch", type=int, default=512, help="inference batch size; does not change predictions")
    ap.add_argument("--time-budget", type=float, default=None, help="seconds; stop training after the epoch that crosses it")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--variant", default="default")
    ap.add_argument("--n-boot", type=int, default=ev_mod.N_BOOT)
    ap.add_argument("--wp", help="run-id prefix (default wp7 for TransXion, wp13 for AMLWorld)")
    a = ap.parse_args(argv)

    device = resolve_device(a.device)
    cfg = FitConfig(max_epochs=a.max_epochs, patience=a.patience, batch_size=a.batch_size, n_neg=a.n_neg, eval_batch=a.eval_batch,
                    amp=not a.no_amp, time_budget_s=a.time_budget)
    ctx = Context.load(a.dataset, a.view)
    print(f"device {device}; train {len(ctx.rows['train']):,} val {len(ctx.rows['val']):,} test {len(ctx.rows['test']):,}; "
          f"train positives {len(ctx.plan.pos):,}, pair-mates {len(ctx.plan.mates):,}; val subset {len(ctx.val_sub):,}", flush=True)
    for m in a.models:
        run_model(m, ctx, a.seeds, device, cfg, variant=a.variant, force=a.force, n_boot=a.n_boot,
                  wp=a.wp or ("wp7" if a.dataset == "transxion" else "wp13"))


if __name__ == "__main__":
    main()
