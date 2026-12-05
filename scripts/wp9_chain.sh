#!/usr/bin/env bash
# ED-MSGNN and ablation runs on two GPUs (Kaggle T4 x2), one worker per GPU, one (run, seed) item at a time.
#
#   bash scripts/wp9_chain.sh
#       first GPU session: tunes edmsgnn (seed 0), then edmsgnn seeds 1-4 and the main ablations, seeds 0-2
#   LR=0.001 bash scripts/wp9_chain.sh edmsgnn_burst:1 edmsgnn_burst:2 ...
#       later GPU sessions: only the listed run:seed items, with the learning rate selected in the first
#
# No new item starts after DEADLINE_H hours (default 10.5), so the job ends inside a 12 h session. At the end the
# results are packed into $OUT_ZIP and the command for the items that are left is printed.
cd "$(dirname "$0")/.." || exit 1
START=$(date +%s)
DEADLINE_H="${DEADLINE_H:-10.5}"
OUT_ZIP="${OUT_ZIP:-wp9_out.zip}"
TUNE=artifacts/transxion/wp7_tune
# edmsgnn_no_rank (lambda_rank 0) is not in the queue: it does not depend on the selected lambda_rank and has seeds 0-4.
MAIN="edmsgnn_no_flow edmsgnn_no_pair edmsgnn_no_beh edmsgnn_nosem edmsgnn_surp_feature edmsgnn_surp_none edmsgnn_beh_scratch
edmsgnn_no_time edmsgnn_bce edmsgnn_wbce edmsgnn_concat edmsgnn_burst edmsgnn_no_tab edmsgnn_no_type"
mkdir -p artifacts/wp9_log
CLAIM=$(mktemp -d)

if [ $# -gt 0 ]; then
  : "${LR:?set LR to the learning rate selected by the first session}"
  ITEMS="$*"; FIRST=0
else
  ITEMS="edmsgnn:1 edmsgnn:2 edmsgnn:3 edmsgnn:4"
  for s in 0 1 2; do for r in $MAIN; do ITEMS="$ITEMS $r:$s"; done; done
  FIRST=1
fi

DEADLINE_S=$(awk -v h="$DEADLINE_H" 'BEGIN { printf "%d", h * 3600 }')
late() { [ $(( $(date +%s) - START )) -gt "$DEADLINE_S" ]; }
if [ -n "$DRY_RUN" ]; then TUNE=$(mktemp -d); fi   # DRY_RUN=1: print the schedule without training

run_item() {  # run_item <gpu> <run> <seed> [extra args]
  gpu="$1"; r="$2"; s="$3"; shift 3
  echo "$(date +%H:%M) gpu$gpu start $r seed $s $*"
  if [ -n "$DRY_RUN" ]; then sleep 1; [ "$r:$s" = edmsgnn:0 ] && touch "$TUNE/edmsgnn_sanitised_wp9_bs128_lr0.0003.pt" "$TUNE/edmsgnn_sanitised_wp9_bs128_lr0.001.pt"; return; fi
  CUDA_VISIBLE_DEVICES="$gpu" uv run python -u -m amlgnn.edmsgnn_runs --run "$r" --seeds "$s" --device cuda "$@" 2>&1 \
    | grep --line-buffered -v -i warn | tee -a "artifacts/wp9_log/${r}.log" | sed -u "s/^/[gpu$gpu $r s$s] /"
}

worker() {  # worker <gpu>
  for it in $ITEMS; do
    if late; then echo "gpu$1: deadline reached, no new items"; break; fi
    mkdir "$CLAIM/$it" 2>/dev/null || continue   # another worker has it
    run_item "$1" "${it%%:*}" "${it##*:}" ${LR:+--lr "$LR"}
  done
}

if [ "$FIRST" = 1 ]; then
  ( run_item 0 edmsgnn 0; worker 0 ) &          # tuning (two lr trials) and seed 0, then the queue
  first=$!
  ( while [ "$(ls $TUNE/edmsgnn_sanitised_wp9_bs128_lr*.pt 2>/dev/null | wc -l)" -lt 2 ] && kill -0 $first 2>/dev/null; do sleep "${POLL_S:-60}"; done
    worker 1 ) &                                 # ablations need the edmsgnn trials for their learning rate
else
  worker 0 &
  worker 1 &
fi
wait

python - "$OUT_ZIP" $ITEMS <<'PY'
import json, sys, zipfile
from pathlib import Path
out, items = sys.argv[1], sys.argv[2:]
keep = [p for pat in ("results/runs/wp9_*/*", "results/tables/hparams.csv", "artifacts/transxion/wp7_tune/edmsgnn*", "artifacts/wp9_log/*")
        for p in Path(".").glob(pat) if p.is_file()]
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in keep:
        z.write(p, p.as_posix())
print(f"packed {len(keep)} files into {out}")
done = {p.parent.name for p in Path("results/runs").glob("wp9_*/metrics.json")}
left = [it for it in items if "wp9_{}_sanitised_default_s{}".format(*it.split(":")) not in done]
print(f"finished runs: {len(done)}; items left: {len(left)}")
if left:
    print("next session:  LR=<winner lr from the log line above or hparams.csv> bash scripts/wp9_chain.sh " + " ".join(left))
PY
