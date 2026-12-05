#!/usr/bin/env bash
# Neural baselines that need a 16 GB GPU (Kaggle T4 x2). Re-running skips finished runs and cached lr trials.
#   bash scripts/wp7_heavy_chain.sh pna        multi_pna on GPU 0 and multi_pna_tab on GPU 1, in parallel
#   bash scripts/wp7_heavy_chain.sh graph_tf   graph_tf (seeds 0-2) on GPU 0
# Afterwards results, lr trials and logs are packed into $OUT_ZIP (default: wp7_<group>_out.zip in the repo root).
cd "$(dirname "$0")/.." || exit 1
mkdir -p artifacts
group="${1:?usage: wp7_heavy_chain.sh pna|graph_tf}"
run() {  # run <gpu> <model> <extra args...>
  gpu="$1"; m="$2"; shift 2
  CUDA_VISIBLE_DEVICES="$gpu" uv run python -u scripts/wp7_neural.py --models "$m" --device cuda "$@" 2>&1     | grep --line-buffered -v -i warn | tee -a "artifacts/wp7_${m}.log" | sed -u "s/^/[$m] /"
}
case "$group" in
  pna)
    run 0 multi_pna --seeds 0 1 2 3 4 &
    sleep 120  # let the first process write its feature statistics before the second reads them
    run 1 multi_pna_tab --seeds 0 1 2 3 4 &
    wait ;;
  graph_tf)
    run 0 graph_tf --seeds 0 1 2 --eval-batch 256 ;;
  *) echo "unknown group $group"; exit 1 ;;
esac
out="${OUT_ZIP:-wp7_${group}_out.zip}"
python - "$out" <<'PY'
import sys, zipfile
from pathlib import Path
keep = [p for pat in ("results/runs/wp7_*/*", "results/tables/hparams.csv", "artifacts/transxion/wp7_tune/*", "artifacts/wp7_*.log")
        for p in Path(".").glob(pat) if p.is_file()]
with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED) as z:
    for p in keep:
        z.write(p, p.as_posix())
print(f"packed {len(keep)} files into {sys.argv[1]}")
PY
