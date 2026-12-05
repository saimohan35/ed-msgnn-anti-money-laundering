#!/usr/bin/env bash
# Language-model scoring chain on one GPU (Colab L4, 24 GB): (model, mode) pairs one after the other, resumable.
#
#   bash scripts/wp10_chain.sh                               # TransXion: phi4mini then olmo3, zero_shot and few_shot
#   WORKDIR=artifacts/wp10/amlworld OUT_ZIP=wp10_amlworld_out.zip bash scripts/wp10_chain.sh     # AMLWorld control
#   MODELS="phi4mini" MODES="zero_shot" bash scripts/wp10_chain.sh
#   RATIONALES_ONLY=1 OUT_ZIP=wp10_rationales_out.zip bash scripts/wp10_chain.sh   # regenerate rationales from existing scores
#   DRY_RUN=1 bash scripts/wp10_chain.sh                     # print the command only
#
# Needs (from `wp10_llm.py build --make-upload`, unzipped in the repo root): $WORKDIR/{prompts.parquet,cand.parquet} and src/amlgnn.
# phi4mini and olmo3 are not gated (HF_TOKEN only raises the download rate limit); mistral7b is gated.
# On a 16 GB T4 run olmo3 with QUANT4=1.
# After every (model, mode) the scores, rationales, model metadata and determinism checks are packed into $OUT_ZIP, so a lost
# session keeps what is done; rerunning the same command skips finished prompts and finished rationale files.
cd "$(dirname "$0")/.." || exit 1
export MPLBACKEND=Agg  # Colab sets an inline backend the venv matplotlib rejects
WORKDIR="${WORKDIR:-artifacts/wp10/transxion}"
OUT_ZIP="${OUT_ZIP:-wp10_out.zip}"
MODELS="${MODELS:-phi4mini olmo3}"
MODES="${MODES:-zero_shot few_shot}"
PY="${PY:-python}"
DET="${DET:-50}"
for f in prompts.parquet cand.parquet; do
  [ -f "$WORKDIR/$f" ] || { echo "missing $WORKDIR/$f"; exit 1; }
done
ARGS="--workdir $WORKDIR --models $MODELS --modes $MODES --rationales --determinism $DET --pack-after $OUT_ZIP"
[ -n "$QUANT4" ] && ARGS="$ARGS --quant4"
[ -n "$RATIONALES_ONLY" ] && ARGS="--workdir $WORKDIR --models $MODELS --modes $MODES --rationales-only --pack-after $OUT_ZIP"
echo "$(date +%H:%M) start: $PY -u scripts/wp10_llm.py score $ARGS"
[ -n "$DRY_RUN" ] && exit 0
mkdir -p artifacts/wp10_log
$PY -u scripts/wp10_llm.py score $ARGS 2>&1 | grep --line-buffered -v -i warn | tee -a artifacts/wp10_log/chain.log
rc=${PIPESTATUS[0]}
echo "$(date +%H:%M) end (exit $rc). Rerun the same command to continue; results are in $OUT_ZIP"
exit $rc
