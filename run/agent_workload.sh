#!/bin/bash
# Simulated agent workload of one model, unpruned and PéPITE (agent table and figure).
# 64 concurrent trajectories of 12 steps; each request carries the last 3 screenshots. The
# server keeps its prefix cache and multimodal processor cache on, without and with vLLM's CPU
# embedding cache (ECCPUConnector). Each boot runs every condition on the same requests.
# Results: $OUT/<tag>_<condition>[_ec]_boot<n>.json (default OUT: results/agent).
# usage: run/agent_workload.sh <model tag>
# env: see run/lib.sh. BOOTS (default "1 2"). CACHES (default "off on"): run without, with the
# embedding cache. EC_BYTES (default 8 GiB): size of the embedding cache. BENCH_ARGS is appended
# to bench_sliding_window.py's arguments, e.g. "--trajectories 8 --passes 1".
. "$(dirname "$0")/lib.sh"
TAG=$1
OUT=${OUT:-$ROOT/results/agent}; mkdir -p "$OUT"
model_spec "$TAG"
cd "$ROOT"
for boot in ${BOOTS:-1 2}; do
  for cache in ${CACHES:-off on}; do
    for cond in unpruned pepite; do
      PRUNE=(); [ $cond = pepite ] && PRUNE=("${PEPITE[@]}")
      EC=(); SUFFIX=""
      if [ $cache = on ]; then
        EC=(--ec-transfer-config "{\"ec_connector\": \"ECCPUConnector\", \"ec_role\": \"ec_both\", \"ec_connector_extra_config\": {\"ec_cpu_bytes\": ${EC_BYTES:-8589934592}}}")
        SUFFIX=_ec
      fi
      start_server "agent_${TAG}_${cond}${SUFFIX}_boot${boot}" --mm-processor-cache-gb 60 --mm-processor-cache-type shm \
        "${PRUNE[@]}" "${EC[@]}"
      "$PY" bench_sliding_window.py --data-dir "$DATA" --base-url "http://localhost:$PORT/v1" \
        --metrics-url "http://localhost:$PORT/metrics" --trajectories 64 --steps 12 --window 3 --passes 3 \
        --seed $((boot * 1000)) --out "$OUT/${TAG}_${cond}${SUFFIX}_boot${boot}.json" ${BENCH_ARGS:-} | tail -1
      stop_server
    done
  done
done
