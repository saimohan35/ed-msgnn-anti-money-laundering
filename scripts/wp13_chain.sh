#!/usr/bin/env bash
# Every AMLWorld HI-Small model run, resumable, on one GPU (Colab L4 or one Kaggle T4).
#
#   bash scripts/wp13_chain.sh                 # mandatory models, seeds 0-2
#   OPTIONAL=1 bash scripts/wp13_chain.sh      # also edmsgnn_nosem_surp_none
#   DRY_RUN=1 bash scripts/wp13_chain.sh       # print the schedule only
#   SKIP_TAB=1 bash scripts/wp13_chain.sh      # GPU machine only: tabular models run elsewhere (CPU)
#
# Needs ONE of these in the repo (nothing else from the TransXion artifacts is used):
#   (a) data/amlworld/HI-Small_Trans.csv (475 MB): the script builds artifacts/amlworld/{tx,accounts}.parquet itself, or
#   (b) artifacts/amlworld/{tx.parquet,accounts.parquet,banks.json} (215 MB) uploaded from the local machine.
# Features, event indices, the behaviour model and its caches are built here (CPU stages first, GPU stages after).
# Rerunning skips finished stages and finished run directories (metrics.json); lr trials are cached under
# artifacts/amlworld/wp7_tune/. No new item starts after DEADLINE_H hours (default 10.5); the results are then
# packed into $OUT_ZIP (default wp13_out.zip) and the command to continue is the same command.
cd "$(dirname "$0")/.." || exit 1
START=$(date +%s)
DEADLINE_H="${DEADLINE_H:-10.5}"
OUT_ZIP="${OUT_ZIP:-wp13_out.zip}"
PY="${PY:-uv run python}"
SEEDS="${SEEDS:-0 1 2}"
D=artifacts/amlworld
mkdir -p "$D" artifacts/wp13_log
DEADLINE_S=$(awk -v h="$DEADLINE_H" 'BEGIN { printf "%d", h * 3600 }')
late() { [ $(( $(date +%s) - START )) -gt "$DEADLINE_S" ]; }
log() { echo "$(date +%H:%M) $*"; }
run() {  # run <log name> <command...>
  name="$1"; shift
  log "start $name: $*"
  if [ -n "$DRY_RUN" ]; then return 0; fi
  "$@" 2>&1 | grep --line-buffered -v -i warn | tee -a "artifacts/wp13_log/$name.log"
  return "${PIPESTATUS[0]}"
}

# ---- CPU stages (each skipped when its output exists)
if [ ! -f "$D/tx.parquet" ]; then
  [ -f data/amlworld/HI-Small_Trans.csv ] || { echo "need data/amlworld/HI-Small_Trans.csv or $D/tx.parquet"; exit 1; }
  run data $PY -m amlgnn.data --dataset amlworld || exit 1
fi
[ -f "$D/acc_events.npz" ] || run sequences $PY -m amlgnn.sequences --dataset amlworld --view SANITISED || exit 1
[ -f "$D/feat_SANITISED.parquet" ] || run features $PY -m amlgnn.features --dataset amlworld --view SANITISED --groups TBRG || exit 1
# rule baselines (rule_ach, rule_tail) and the audit table; cheap, idempotent; needs the raw CSV
[ -f data/amlworld/HI-Small_Trans.csv ] && run audit $PY -m amlgnn.audit_amlworld

# ---- tabular (CPU)
[ -n "$SKIP_TAB" ] || run tabular $PY -u scripts/wp5_tabular.py --dataset amlworld --only lgbm_all xgb_edge --seeds $SEEDS

# ---- behaviour-model pretraining and caches (GPU, train split only; skips itself when the cache exists)
if ! late; then run wp6 $PY -u scripts/wp6_behaviour.py --dataset amlworld --device cuda; fi

pack() {  # zip what is finished so far into $OUT_ZIP (called after every item, so a lost session keeps its results)
  [ -n "$DRY_RUN" ] && return 0
python - "$OUT_ZIP" <<'PY'
import sys, zipfile
from pathlib import Path
import pandas as pd

out = sys.argv[1]
keep = []
for d in sorted(Path("results/runs").glob("wp13_*")) + sorted(Path("results/runs").glob("wp6_beh_*amlworld*")):
    for f in d.glob("*"):
        if not f.is_file() or f.name == "model.pt" and d.name.startswith("wp13_"):
            continue
        if f.name.startswith("preds_") and "_notail_" in d.name:
            continue  # regenerated from the default run by amlgnn.wp13.score_notail
        if f.name.startswith("gates_") and "_notail_" in d.name:
            continue
        keep.append(f)
for pat in ("artifacts/amlworld/wp7_tune/*.pt", "artifacts/amlworld/wp5_best/*.json", "artifacts/amlworld/beh_meta*.json",
            "artifacts/amlworld/wp6_val_loss_comparison*.json", "artifacts/amlworld/wp7_featstats_*.json",
            "artifacts/amlworld/feat_*.json", "artifacts/wp13_log/*", "results/tables/audit_amlworld.csv"):
    keep += [p for p in Path(".").glob(pat) if p.is_file()]
h = Path("results/tables/hparams.csv")
extra = Path("results/tables/hparams_wp13.csv")
if h.exists():
    df = pd.read_csv(h)
    df[df["wp"] == "wp13"].to_csv(extra, index=False)  # only the AMLWorld rows, so a merge cannot overwrite TransXion rows
    keep.append(extra)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in keep:
        z.write(p, p.as_posix())
done = sorted(p.parent.name for p in Path("results/runs").glob("wp13_*_default_s*/metrics.json"))
print(f"packed {len(keep)} files into {out}; finished default runs: {len(done)}")
PY
}

# ---- neural items: one process per (model, seed); the first seed-0 item of a tuned model also runs its two lr trials
ITEMS=""
for m in multi_pna seq_pretrained edmsgnn_nosem; do for s in $SEEDS; do ITEMS="$ITEMS $m:$s"; done; done
if [ -n "$OPTIONAL" ]; then for s in $SEEDS; do ITEMS="$ITEMS edmsgnn_nosem_surp_none:$s"; done; fi

pack
for it in $ITEMS; do
  m="${it%%:*}"; s="${it##*:}"
  if late; then log "deadline reached, no new items (rerun the same command to continue)"; break; fi
  done_dir="results/runs/wp13_${m}_sanitised_default_s${s}"
  if [ -f "$done_dir/metrics.json" ] && [ -f "results/runs/wp13_${m}_sanitised_notail_s${s}/metrics.json" ]; then
    log "skip $it (finished)"; continue
  fi
  case "$m" in
    edmsgnn_*) run "$m" $PY -u -m amlgnn.edmsgnn_runs --dataset amlworld --run "$m" --seeds "$s" --device cuda ;;
    *)         run "$m" $PY -u scripts/wp7_neural.py --dataset amlworld --models "$m" --seeds "$s" --device cuda ;;
  esac
  pack
done

# ---- pack
pack
