#!/usr/bin/env bash
# Neural baselines that fit a 4 GB GPU, one process at a time. Re-running skips finished runs and cached lr trials.
# Run from the repo root: bash scripts/wp7_light_chain.sh      Progress: artifacts/wp7_<model>.log
cd "$(dirname "$0")/.." || exit 1
mkdir -p artifacts
run() {  # run <log name> <model> <extra args...>
  log="artifacts/wp7_$1.log"; shift
  echo "$(date +%H:%M) start $*"
  uv run python -u scripts/wp7_neural.py --models "$@" 2>&1 | grep --line-buffered -v -i warn >> "$log"
}
for m in sage seq_pretrained seq_scratch multi_gin gat_edge; do
  run "$m" "$m" --seeds 0 1 2 3 4
done
run multi_gin_raw multi_gin --view RAW --seeds 0 1 2 3 4
run tgat tgat --seeds 0 1 2
echo "$(date +%H:%M) light chain finished"
