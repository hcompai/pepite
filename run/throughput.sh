#!/bin/bash
# Serving benchmark of one model, unpruned and PéPITE (Figure 1b, serving table).
# Every screenshot is unique, and prefix caching and the multimodal processor cache are off, so
# no cache reuses work. Each boot runs both conditions on the same requests, for 1, 2 and 3
# screenshots per request.
# Results: $OUT/<tag>_<condition>_k<k>_boot<n>.json (default OUT: results/throughput).
# usage: run/throughput.sh <model tag>
# env: see run/lib.sh. BOOTS (default "1 2"). BENCH_ARGS is appended to bench_throughput.py's
# arguments, e.g. "--n 64 --passes 1".
. "$(dirname "$0")/lib.sh"
TAG=$1
OUT=${OUT:-$ROOT/results/throughput}; mkdir -p "$OUT"
model_spec "$TAG"
cd "$ROOT"
for boot in ${BOOTS:-1 2}; do
  for cond in unpruned pepite; do
    PRUNE=(); [ $cond = pepite ] && PRUNE=("${PEPITE[@]}")
    start_server "throughput_${TAG}_${cond}_boot${boot}" --no-enable-prefix-caching --mm-processor-cache-gb 0 "${PRUNE[@]}"
    for k in 1 2 3; do
      "$PY" bench_throughput.py --data-dir "$DATA" --base-url "http://localhost:$PORT/v1" --k $k --passes 5 \
        --seed $((boot * 1000 + k * 10)) --out "$OUT/${TAG}_${cond}_k${k}_boot${boot}.json" ${BENCH_ARGS:-} | tail -1
    done
    stop_server
  done
done
