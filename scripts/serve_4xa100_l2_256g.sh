#!/usr/bin/env bash
# ==============================================================================
# DeepSeek-V4.1-Flash-1214 (510.3 GB Full Precision, 1M Context)
# Single-Node 4x NVIDIA A100-80GB (320 GB Total VRAM, Pure TP4) Launcher
#
# Three Pillars:
#   1. High Cache:   L1 GPU HBM (1.10 GB Indexer K + SWA)
#                  + L1.5 SharedHostKVPool (/dev/shm 4-layer 80.9% compressed KV)
#                  + L2 LMCache v0.5.5 256 GiB /dev/shm (0 MiB GPU VRAM, engine_driven)
#   2. High Prefill: NVSwitch NV12 lossless BF16 AllGather + Sparse Indexer 4-way
#                    row sharding + interval=8 (76.5% prefill share) + SJF/SRPT
#                    shortest-remaining-prefill-first scheduling
#   3. High Decode:  DSpark-5 speculative decoding + strict uniform FULL CUDA Graphs
#                    (COHORT_UNIFORM_K=1) + graph-aware dynamic draft-step cap
#                    + NUMA-interleaved 28-thread Engram CPU offload
#
# Self-Healing:
#   Keeps the 256 GiB LMCache /dev/shm sidecar alive across vLLM process restarts
#   (zero L2 cache loss & warm OS page cache reload).
# ==============================================================================
set -Eeuo pipefail
umask 077

MODEL_PATH="${MODEL_PATH:?Please set MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1214}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
LMCACHE_BIN="${LMCACHE_BIN:-lmcache}"
VLLM_SRC_DIR="${VLLM_SRC_DIR:-}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
SERVED_NAME="${SERVED_NAME:-deepseek-v4.1-flash-1214}"
API_KEY="${API_KEY:-}"
GPUS="${GPUS:-0,1,2,3}"
RUN_DIR="${RUN_DIR:-./runs/dsv41_tp4_$(date +%Y%m%dT%H%M%S)}"

# Core capacity & scheduler knobs
MAX_SEQS="${MAX_SEQS:-64}"
MAX_BATCHED="${MAX_BATCHED:-2048}"
LONG_PREFILL_THRESH="${LONG_PREFILL_THRESH:-512}"
PREFILL_INTERVAL="${PREFILL_INTERVAL:-8}"
SJF_PREFILL="${SJF_PREFILL:-1}"
WAITING_RESERVE="${WAITING_RESERVE:-512}"
KV_MEM="${KV_MEM:-1100000000}"
HOST_KV_OFFLOAD="${HOST_KV_OFFLOAD:-1}"
ADAPTIVE_VERIFY="${ADAPTIVE_VERIFY:-true}"
AUTO_HEAL_IN_JOB="${AUTO_HEAL_IN_JOB:-1}"

# LMCache v0.5.5 (with canoziia/vllm-sm80 0001..0014 patches) 256 GiB /dev/shm pool
LMC_SIZE_GB="${LMC_SIZE_GB:-256}"
LMC_CHUNK_SIZE="${LMC_CHUNK_SIZE:-1024}"
LMC_SHM_ID="${LMC_SHM_ID:-$$}"
LMC_SHM_NAME="${LMC_SHM_NAME:-lmcache_l1_pool_dsv41_${LMC_SHM_ID}}"

mkdir -p "$RUN_DIR"
test -f "$MODEL_PATH/model.safetensors.index.json" || {
  echo "ERROR: model.safetensors.index.json not found under MODEL_PATH=$MODEL_PATH" >&2
  exit 2
}

# Scale Engram & LMCache CPU worker threads to available CPU cores
CORES="$(nproc)"
if [ "${CORES:-32}" -ge 60 ]; then
  ENGRAM_THREADS="${ENGRAM_THREADS:-14}"
  LMC_MAX_WORKERS="${LMC_MAX_WORKERS:-12}"
  ENGRAM_NUMA_INTERLEAVE="${ENGRAM_NUMA_INTERLEAVE:-0}"
else
  ENGRAM_THREADS="${ENGRAM_THREADS:-7}"
  LMC_MAX_WORKERS="${LMC_MAX_WORKERS:-8}"
  ENGRAM_NUMA_INTERLEAVE="${ENGRAM_NUMA_INTERLEAVE:-1}"
fi

# Pick free localhost ZMQ & HTTP ports for LMCache sidecar
read -r AUTO_LMC_PORT AUTO_LMC_HTTP_PORT < <("$PYTHON_BIN" -c '
import socket
s1 = socket.socket(); s1.bind(("127.0.0.1", 0)); p1 = s1.getsockname()[1]
s2 = socket.socket(); s2.bind(("127.0.0.1", 0)); p2 = s2.getsockname()[1]
s1.close(); s2.close()
print(p1, p2)
')
LMC_PORT="${LMC_PORT:-$AUTO_LMC_PORT}"
LMC_HTTP_PORT="${LMC_HTTP_PORT:-$AUTO_LMC_HTTP_PORT}"

KV_TRANSFER_CONFIG="$("$PYTHON_BIN" - "$LMC_PORT" <<'PY'
import json, sys
cfg = {
    "kv_connector": "LMCacheMPConnector",
    "kv_connector_module_path": "lmcache.integration.vllm.lmcache_mp_connector",
    "kv_role": "kv_both",
    "kv_load_failure_policy": "recompute",
    "kv_connector_extra_config": {
        "lmcache.mp.host": "127.0.0.1",
        "lmcache.mp.port": int(sys.argv[1]),
        "lmcache.mp.mp_transfer_mode": "engine_driven",
    },
}
print(json.dumps(cfg, separators=(",", ":")))
PY
)"

SPEC_CONFIG="$("$PYTHON_BIN" - "$ADAPTIVE_VERIFY" <<'PY'
import json, sys
adaptive = sys.argv[1].strip().lower() in ("1", "true", "yes")
cfg = {
    "method": "dspark",
    "num_speculative_tokens": 5,
    "use_local_argmax_reduction": True,
    "enable_adaptive_verification": adaptive,
    "adaptive_verification_decay": 0.95,
}
print(json.dumps(cfg, separators=(",", ":")))
PY
)"

# Reap stale /dev/shm segments from dead processes owned by current user
ME="$(id -un)"
for shm_f in /dev/shm/lmcache_l1_pool_dsv41_* /dev/shm/vllm_dsv41_host_kv_*; do
  [ -e "$shm_f" ] || continue
  [ "$(stat -c %U "$shm_f" 2>/dev/null || true)" = "$ME" ] || continue
  case "$shm_f" in *"_${LMC_SHM_ID}"*) continue ;; esac
  if ! fuser -s "$shm_f" 2>/dev/null; then
    echo "[serve] reaping stale /dev/shm segment: $shm_f"
    rm -f "$shm_f" || true
  fi
done

LMC_PID=""
SERVER_PID=""
STOPPING=0

kill_vllm_tree() {
  if [ -n "${SERVER_PID:-}" ]; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 0.5
    done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
  pkill -KILL -u "$ME" -f "vllm.entrypoints.cli.main.*--port ${PORT}" 2>/dev/null || true
  for f in /dev/shm/vllm_dsv41_host_kv_*.bin; do
    [ -e "$f" ] && [ -O "$f" ] || continue
    fpid="$(basename "$f" | sed -n 's/^vllm_dsv41_host_kv_\([0-9][0-9]*\).*/\1/p')"
    if [ -n "$fpid" ] && ! kill -0 "$fpid" 2>/dev/null; then
      rm -f "$f" 2>/dev/null || true
    fi
  done
}

cleanup() {
  STOPPING=1
  kill_vllm_tree
  if [ -n "${LMC_PID:-}" ]; then
    kill -TERM "$LMC_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$LMC_PID" 2>/dev/null || break
      sleep 0.5
    done
    kill -KILL "$LMC_PID" 2>/dev/null || true
    wait "$LMC_PID" 2>/dev/null || true
  fi
  rm -f "/dev/shm/${LMC_SHM_NAME}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# 1. Start 0-VRAM CPU-only LMCache 256 GiB /dev/shm sidecar
CUDA_VISIBLE_DEVICES="" "$LMCACHE_BIN" server \
  --host 127.0.0.1 \
  --port "$LMC_PORT" \
  --http-host 127.0.0.1 \
  --http-port "$LMC_HTTP_PORT" \
  --chunk-size "$LMC_CHUNK_SIZE" \
  --separate-object-groups \
  --supported-transfer-mode engine_driven \
  --shm-name "$LMC_SHM_NAME" \
  --no-l1-use-lazy \
  --l1-size-gb "$LMC_SIZE_GB" \
  --eviction-policy LRU \
  --max-workers "$LMC_MAX_WORKERS" > "$RUN_DIR/lmcache.log" 2>&1 &
LMC_PID=$!
echo "[serve] started LMCache ${LMC_SIZE_GB}G sidecar pid=$LMC_PID shm=/dev/shm/$LMC_SHM_NAME"

LMC_READY=0
for i in $(seq 1 150); do
  kill -0 "$LMC_PID" 2>/dev/null || { echo "ERROR: LMCache exited early"; tail -n 40 "$RUN_DIR/lmcache.log"; exit 3; }
  if "$PYTHON_BIN" -c "
import json, urllib.request
with urllib.request.urlopen('http://127.0.0.1:${LMC_HTTP_PORT}/status', timeout=2) as r:
    assert r.status == 200 and json.loads(r.read().decode()).get('is_healthy') is True
" 2>/dev/null; then
    LMC_READY=1
    echo "[serve] LMCache READY after $((i * 2))s"
    break
  fi
  sleep 2
done
[ "$LMC_READY" -eq 1 ] || { echo "ERROR: LMCache timeout"; exit 4; }

# 2. Launch vLLM Pure TP4 inside cache-preserving self-healing loop
RESTART_COUNT=0
FAST_FAIL_COUNT=0
API_KEY_ARGS=()
[ -n "$API_KEY" ] && API_KEY_ARGS=(--api-key "$API_KEY")
[ -n "$VLLM_SRC_DIR" ] && export PYTHONPATH="$VLLM_SRC_DIR:${PYTHONPATH:-}"

while true; do
  kill -0 "$LMC_PID" 2>/dev/null || { echo "ERROR: LMCache died"; exit 6; }
  ATTEMPT_START=$(date +%s)
  if [ "$RESTART_COUNT" -gt 0 ]; then
    mv -f "$RUN_DIR/server.log" "$RUN_DIR/server.log.prev.${RESTART_COUNT}" 2>/dev/null || true
    echo "[serve] AUTO-HEAL restart #${RESTART_COUNT} (preserving 256 GiB LMCache)"
  fi

  (
    export CUDA_VISIBLE_DEVICES="$GPUS"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export OMP_NUM_THREADS=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
    export NCCL_IB_DISABLE=1
    export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=120

    # Zero-VRAM PyNCCL fallback (~970 MiB/GPU saved) + NVSwitch NV12 collectives
    export VLLM_DISABLE_PYNCCL=1
    export VLLM_WORKER_MULTIPROC_METHOD=spawn
    export VLLM_ENGINE_READY_TIMEOUT_S=3600
    export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64
    export VLLM_DSV4_MXFP4_DECODE_MAX_TOKENS=192
    export VLLM_DSV41_AMPERE_AR_MAX_ROWS=192
    export VLLM_DSV41_OPT_PROFILE=auto
    export VLLM_DSV41_AMPERE_PEER_TOPOLOGY="${AMPERE_PEER_TOPOLOGY:-nvlink}"

    # High-Prefill + High-Decode scheduling & uniform CUDA Graph alignment
    export VLLM_DSV41_PROTECT_DECODE_ALWAYS=1
    export VLLM_DSV41_WAITING_RESERVE_TOKENS="$WAITING_RESERVE"
    export VLLM_DSV41_SJF_PREFILL="$SJF_PREFILL"
    export VLLM_DSV41_PREFILL_DMA_RING=0
    export VLLM_DSV41_PREFILL_ROW_SHARD=1
    export VLLM_DSV41_ALLOW_K0=1
    export VLLM_DSV41_ONLINE_COST_MODEL=1
    export VLLM_DSV41_BATCH_CAP=1
    export VLLM_DSV41_COHORT_UNIFORM_K=1
    export VLLM_DSV41_MIXED_SPEC_TOKENS="16,32,48,64"
    export VLLM_DSV41_METADATA_SHARE_PADDED=1
    export VLLM_DSV41_DECODE_REQ_SIZES="1,2,4,8,10"
    export VLLM_DSV41_DSPARK_REQ_SIZES="1,2,4,6,8,10,12,16,24,32"
    export VLLM_DSV41_SUBWIDTH_GRAPHS="1,2:2-4;4,8:2-4;6:2;10,12,16:2-3;24:2;32:1-2;48,64:1"

    # L1.5 Sparse Host KV Offload & NUMA-interleaved Engram CPU Offload
    export VLLM_DSV41_HOST_KV_OFFLOAD="$HOST_KV_OFFLOAD"
    export VLLM_DSV41_HOST_KV_PREFILL_ALLGATHER=0
    export VLLM_DSV41_OFFLOAD_INDEXER_BLOCK_SIZE=1024
    export VLLM_DSV41_ENGRAM_CPU_THREADS="$ENGRAM_THREADS"
    export VLLM_DSV41_ENGRAM_NUMA_INTERLEAVE="$ENGRAM_NUMA_INTERLEAVE"

    exec "$PYTHON_BIN" -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
      --host "$HOST" --port "$PORT" \
      "${API_KEY_ARGS[@]}" \
      --served-model-name "$SERVED_NAME" \
      --trust-remote-code \
      --disable-custom-all-reduce \
      --dtype bfloat16 \
      --tensor-parallel-size 4 \
      --decode-context-parallel-size 1 \
      --pipeline-parallel-size 1 \
      --max-model-len 1048576 \
      --max-num-seqs "$MAX_SEQS" \
      --max-num-batched-tokens "$MAX_BATCHED" \
      --scheduling-policy fcfs \
      --cache-aware-admission-window 64 \
      --cache-aware-admission-threshold 0.0 \
      --prefill-schedule-interval "$PREFILL_INTERVAL" \
      --long-prefill-token-threshold "$LONG_PREFILL_THRESH" \
      --long-prefill-token-threshold-adaptive \
      --kv-cache-dtype auto \
      --kv-cache-memory-bytes "$KV_MEM" \
      --prefix-cache-retention-interval "$LMC_CHUNK_SIZE" \
      --kv-transfer-config "$KV_TRANSFER_CONFIG" \
      --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_decoder_replay":false,"max_cudagraph_capture_size":64,"max_decode_cudagraph_capture_tokens":64}' \
      --enable-prefix-caching \
      --enable-prompt-tokens-details \
      --engram-config '{"cpu_offload":true}' \
      --speculative-config "$SPEC_CONFIG" \
      --per-request-spec-decode-metrics detailed \
      --tokenizer-mode deepseek_v41 \
      --enable-auto-tool-choice \
      --structured-outputs-config '{"backend":"auto","disable_any_whitespace":false}' \
      --tool-call-parser deepseek_v41 \
      --reasoning-parser deepseek_v41 \
      --shutdown-timeout 30 \
      --sse-keep-alive-interval 15
  ) > "$RUN_DIR/server.log" 2>&1 &
  SERVER_PID=$!
  echo "[serve] launched vLLM TP4 pid=$SERVER_PID port=$PORT log=$RUN_DIR/server.log"

  rc=0
  wait "$SERVER_PID" || rc=$?
  ATTEMPT_ELAPSED=$(( $(date +%s) - ATTEMPT_START ))
  echo "[serve] vLLM exited rc=$rc after ${ATTEMPT_ELAPSED}s (stopping=$STOPPING)"
  kill_vllm_tree
  if [ "$STOPPING" -eq 1 ] || [ "$AUTO_HEAL_IN_JOB" != "1" ]; then
    exit "$rc"
  fi
  if [ "$ATTEMPT_ELAPSED" -lt 600 ]; then
    FAST_FAIL_COUNT=$((FAST_FAIL_COUNT + 1))
  else
    FAST_FAIL_COUNT=0
  fi
  if [ "$FAST_FAIL_COUNT" -ge 3 ]; then
    echo "[serve] 3 consecutive fast failures (<600s); aborting."
    exit "$rc"
  fi
  RESTART_COUNT=$((RESTART_COUNT + 1))
  sleep 4
done
