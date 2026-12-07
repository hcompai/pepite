# Sourced by the run scripts: the model table and the server helpers.
# Environment:
#   VLLM   vllm binary of a build with image pruning (default: vllm)
#   PY     python with requirements.txt installed (default: python)
#   PORT   server port (default: 8000)
#   DATA   directory holding ssv2/*.parquet and sspro/*.parquet (default: data)
#   LOGS   directory for server logs (default: logs)
# Select the GPU with CUDA_VISIBLE_DEVICES; each server runs alone on one GPU.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VLLM=${VLLM:-vllm}; PY=${PY:-python}; PORT=${PORT:-8000}
DATA=${DATA:-$ROOT/data}; LOGS=${LOGS:-$ROOT/logs}
mkdir -p "$LOGS"
PEPITE=(--image-pruning-rate 0.5 --image-pruning-method cosine)

# Sets MODEL (Hugging Face id), EVAL (holo for eval_screenspot.py, otherwise an eval_grounding.py
# adapter) and MODEL_ARGS (serve flags) for a model tag.
model_spec() {
  MODEL_ARGS="--max-model-len 32768"
  case $1 in
    holo31-4b) MODEL=Hcompany/Holo-3.1-4B; EVAL=holo; MODEL_ARGS="--max-model-len 65537 --reasoning-parser qwen3" ;;
    holo31-9b) MODEL=Hcompany/Holo-3.1-9B; EVAL=holo; MODEL_ARGS="--max-model-len 65537 --reasoning-parser qwen3" ;;
    uivenus-7b) MODEL=inclusionAI/UI-Venus-Ground-7B; EVAL=uivenus ;;
    guiowl-7b) MODEL=mPLUG/GUI-Owl-7B; EVAL=guiowl ;;
    jedi-3b) MODEL=xlangai/Jedi-3B-1080p; EVAL=jedi ;;
    uitars15-7b) MODEL=ByteDance-Seed/UI-TARS-1.5-7B; EVAL=uitars15 ;;
    glm41v-9b) MODEL=zai-org/GLM-4.1V-9B-Thinking; EVAL=glm41v ;;
    *) echo "unknown model tag $1" >&2; exit 1 ;;
  esac
}

# start_server <log name> [serve flags...]: serves $MODEL and waits until /health answers.
start_server() {
  local log=$LOGS/$1.log; shift
  setsid nohup "$VLLM" serve "$MODEL" --served-model-name model --port "$PORT" $MODEL_ARGS \
    --max-num-seqs 100 --long-prefill-token-threshold 8192 --chat-template-content-format openai \
    --gpu-memory-utilization 0.9 --mm-encoder-tp-mode data --limit-mm-per-prompt '{"image": 5, "video": 0}' "$@" \
    > "$log" 2>&1 < /dev/null &
  SERVER_PID=$!
  for _ in $(seq 1 180); do
    curl -sf "localhost:$PORT/health" > /dev/null && return 0
    kill -0 $SERVER_PID 2> /dev/null || break
    sleep 5
  done
  echo "server did not start; see $log" >&2
  stop_server
  exit 1
}

stop_server() {
  kill -- -$SERVER_PID 2> /dev/null; sleep 5
  kill -9 -- -$SERVER_PID 2> /dev/null; sleep 5
}
