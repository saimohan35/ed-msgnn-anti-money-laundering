#!/usr/bin/env bash
# Evasion stress test: every (edited table, model) cell, resumable, on one GPU (Colab L4, 53 GB RAM).
#
#   bash scripts/wp11_chain.sh                    # b in {0,1,2,4}: mixed operators x edit seeds 0-2, plus each operator alone (seed 0)
#   DRY_RUN=1 bash scripts/wp11_chain.sh          # print the table schedule only
#   OP_SEEDS="0 1 2" bash scripts/wp11_chain.sh   # single-operator tables for all three edit seeds (3x the per-operator cost)
#   MODELS="lgbm_all seq_pretrained" bash scripts/wp11_chain.sh
#
# Needs (upload with `python scripts/wp11_stress.py --make-upload wp11_upload.zip` on the local machine, unzip in the repo root):
#   artifacts/transxion/{tx.parquet,accounts.parquet,feat_SANITISED.parquet,profile.npy,profile_meta.json,text_emb.npy,
#     wp7_valsub.npy,wp7_featstats_SANITISED_T.json,wp7_featstats_SANITISED_TBRG.json,beh_meta.json,
#     beh_state_src.npy,beh_state_dst.npy,beh_surp_src.npy,beh_surp_dst.npy,beh_hist.npy,wp5_best/lgbm_all_sanitised_default.json}
#   results/runs/{wp6_beh_sanitised_default_s0/model.pt, wp5_lgbm_all_sanitised_default_s0, wp7_multi_pna_sanitised_default_s0,
#     wp7_seq_pretrained_sanitised_default_s0, wp9_edmsgnn_sanitised_default_s0, wp9_edmsgnn_no_beh_sanitised_default_s0,
#     wp9_edmsgnn_surp_none_sanitised_default_s0}   (metrics.json, preds_val.parquet, preds_test.parquet, model.pt)
#
# A finished (table, model) cell (results/runs/wp11_*/metrics.json) is skipped, so rerunning the same command continues.
# No new table starts after DEADLINE_H hours (default 10.5). After every cell the results are packed into $OUT_ZIP.
cd "$(dirname "$0")/.." || exit 1
export MPLBACKEND=Agg  # Colab sets an inline backend the venv matplotlib rejects
DEADLINE_H="${DEADLINE_H:-10.5}"
OUT_ZIP="${OUT_ZIP:-wp11_out.zip}"
PY="${PY:-uv run python}"
OP_SEEDS="${OP_SEEDS:-0}"
mkdir -p artifacts/wp11_log
A=artifacts/transxion
missing=0
for f in tx.parquet accounts.parquet feat_SANITISED.parquet profile.npy profile_meta.json text_emb.npy wp7_valsub.npy \
         wp7_featstats_SANITISED_T.json wp7_featstats_SANITISED_TBRG.json beh_meta.json beh_state_src.npy beh_state_dst.npy \
         beh_surp_src.npy beh_surp_dst.npy beh_hist.npy wp5_best/lgbm_all_sanitised_default.json; do
  [ -f "$A/$f" ] || { echo "missing $A/$f"; missing=1; }
done
[ -f results/runs/wp6_beh_sanitised_default_s0/model.pt ] || { echo "missing results/runs/wp6_beh_sanitised_default_s0/model.pt"; missing=1; }
[ "$missing" = 0 ] || exit 1

ARGS="--device cuda --deadline-h $DEADLINE_H --pack-after $OUT_ZIP --op-seeds $OP_SEEDS"
[ -n "$MODELS" ] && ARGS="$ARGS --models $MODELS"
[ -n "$DRY_RUN" ] && ARGS="$ARGS --dry-run"
echo "$(date +%H:%M) start: $PY -u scripts/wp11_stress.py $ARGS"
$PY -u scripts/wp11_stress.py $ARGS 2>&1 | grep --line-buffered -v -i warn | tee -a artifacts/wp11_log/chain.log
rc=${PIPESTATUS[0]}
[ -n "$DRY_RUN" ] && exit $rc
$PY scripts/wp11_stress.py --summarise --pack "$OUT_ZIP"
echo "$(date +%H:%M) end (exit $rc). Rerun the same command to continue; results are in $OUT_ZIP"
exit $rc
