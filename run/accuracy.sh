#!/bin/bash
# Click accuracy of one model under one condition, on one server boot (Table 1, Figure 1a).
# Conditions:
#   unpruned
#   pepite    PéPITE at pruning rate 0.5
#   random    random selection at pruning rate 0.5
#   resc      unpruned server, screenshots downscaled by 1/sqrt(2) per side
#   rho<r>    PéPITE at pruning rate r, e.g. rho0.3
# Results: $OUT/<tag>_<dataset>_<condition>.{jsonl,summary.json} (default OUT: results/accuracy).
# usage: run/accuracy.sh <model tag> <condition> [ssv2|sspro ...]
# env: see run/lib.sh. EVAL_ARGS is appended to the evaluator's arguments, e.g. "--limit 50".
. "$(dirname "$0")/lib.sh"
TAG=$1; JOB=$2; shift 2; DATASETS=${*:-ssv2 sspro}
OUT=${OUT:-$ROOT/results/accuracy}; mkdir -p "$OUT"
model_spec "$TAG"
PRUNE=(); DOWNSCALE=(); COND=$JOB
case $JOB in
  unpruned) ;;
  pepite) PRUNE=("${PEPITE[@]}") ;;
  random) PRUNE=(--image-pruning-rate 0.5 --image-pruning-method random) ;;
  resc) DOWNSCALE=(--downscale 0.7071067811865476) ;;
  rho*) PRUNE=(--image-pruning-rate "${JOB#rho}" --image-pruning-method cosine); COND=pepite_$JOB ;;
  *) echo "unknown condition $JOB" >&2; exit 1 ;;
esac
start_server "accuracy_${TAG}_${COND}" "${PRUNE[@]}"
cd "$ROOT"
for ds in $DATASETS; do
  if [ "$EVAL" = holo ]; then EVALUATOR=(eval_screenspot.py); else EVALUATOR=(eval_grounding.py --adapter "$EVAL"); fi
  "$PY" "${EVALUATOR[@]}" --dataset "$ds" --data-dir "$DATA" --base-url "http://localhost:$PORT/v1" \
    --concurrency 48 "${DOWNSCALE[@]}" --out "$OUT/${TAG}_${ds}_${COND}.jsonl" ${EVAL_ARGS:-} | tail -1
done
stop_server
