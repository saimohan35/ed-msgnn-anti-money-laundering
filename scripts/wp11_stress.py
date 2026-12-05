"""Evasion stress test driver (resumable).

  uv run python scripts/wp11_stress.py                       # b in {0,1,2,4}, edit seeds 0-2 (mixed), per-operator seed 0
  uv run python scripts/wp11_stress.py --budgets 0 2 --seeds 0 --ops mixed --models lgbm_all seq_pretrained   # a small cell
  uv run python scripts/wp11_stress.py --summarise            # only rebuild results/tables/wp11_*.csv and the figures
  uv run python scripts/wp11_stress.py --make-upload up.zip   # the files to upload to the GPU machine
  uv run python scripts/wp11_stress.py --pack out.zip         # results so far

A (table, model) cell whose ``results/runs/wp11_<model>_sanitised_<tag>_s0/metrics.json`` exists is skipped. Per table the
features and behaviour cache are rebuilt with the fitted objects of ``artifacts/transxion`` and deleted after scoring
(``--keep`` keeps them). No new table starts after ``--deadline-h`` hours.
"""

from __future__ import annotations

import argparse
import time

from amlgnn import edits, stress
from amlgnn.config import resolve_device


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budgets", nargs="*", type=int, default=list(stress.BUDGETS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2], help="edit seeds of the mixed-operator tables")
    ap.add_argument("--ops", nargs="*", default=["mixed", *edits.OPERATOR_NAMES], choices=["mixed", *edits.OPERATOR_NAMES])
    ap.add_argument("--op-seeds", nargs="*", type=int, default=[0], help="edit seeds of the single-operator tables")
    ap.add_argument("--models", nargs="*", default=list(stress.MODELS), choices=list(stress.MODELS))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--eval-batch", type=int, default=512)
    ap.add_argument("--keep", action="store_true", help="keep artifacts/transxion_edit/<tag>/ after scoring")
    ap.add_argument("--deadline-h", type=float, default=None, help="start no new table after this many hours")
    ap.add_argument("--limit", type=int, default=None, help="run at most this many tables (smoke tests)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--pack", metavar="ZIP")
    ap.add_argument("--with-preds", action="store_true", help="include preds_*.parquet in --pack")
    ap.add_argument("--make-upload", metavar="ZIP")
    ap.add_argument("--pack-after", metavar="ZIP", help="while running, repack the results into ZIP after every finished model/table cell")
    a = ap.parse_args(argv)

    if a.make_upload:
        files = stress.make_upload(a.make_upload, a.models)
        print(f"wrote {a.make_upload}: {len(files)} files")
        return
    if a.summarise or a.pack:
        if a.summarise:
            for k, v in stress.summarise().items():
                print(f"{k}: {v}")
        if a.pack:
            print(f"packed {stress.pack(a.pack, a.with_preds)} files into {a.pack}")
        return

    plan = stress.table_plan(tuple(a.budgets), tuple(a.seeds), tuple(a.ops), tuple(a.op_seeds))
    if a.limit:
        plan = plan[: a.limit]
    print(f"{len(plan)} tables x {len(a.models)} models:", ", ".join(stress.tag_for(*p) for p in plan), flush=True)
    if a.dry_run:
        return
    device = resolve_device(a.device)
    base = stress.Base.load()
    start = time.time()
    for op, b, s in plan:
        if a.deadline_h is not None and time.time() - start > a.deadline_h * 3600:
            print("deadline reached, no new table (rerun the same command to continue)", flush=True)
            break
        def after_cell() -> None:
            if a.pack_after:
                stress.pack(a.pack_after)

        stress.run_table(base, op, b, s, tuple(a.models), device, a.eval_batch, keep=a.keep, after_cell=after_cell)
        stress.summarise()
        after_cell()
    print(f"done in {(time.time() - start) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
