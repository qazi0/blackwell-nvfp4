#!/usr/bin/env bash
# OpenAI-compatible SGLang launcher for blackwell-turbo on Blackwell SM120a GPUs
# (tested on 1x RTX PRO 6000 Blackwell 96 GB and 1x RTX 5090 32 GB).
# Supports:
#   - Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 (--preset muse-turbo | muse-speed | muse-throughput | muse-capacity)
#   - Generic dense ModelOpt NVFP4 models like nvidia/Qwen3.8-27B-NVFP4 or nvidia/Qwen3-32B-NVFP4 (--preset dense)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${SM120_IMAGE:-ghcr.io/qazi0/blackwell-turbo:latest}"
CONTAINER_NAME="${SM120_CONTAINER:-blackwell-turbo-server}"
GPU_ID="${SM120_GPU:-0}"
PORT="${SM120_PORT:-8000}"
PRESET="${SM120_PRESET:-muse-speed}"
MODEL_PATH="${SM120_MODEL:-}"
DRAFT_MODEL_PATH="${SM120_DRAFT_MODEL:-}"
SERVED_MODEL="${SM120_SERVED_MODEL:-}"
MEM_FRACTION="${SM120_MEM_FRACTION:-}"
CONTEXT_LENGTH="${SM120_CONTEXT_LENGTH:-}"
CUDA_GRAPH_MAX_BS="${SM120_CUDA_GRAPH_MAX_BS:-}"
MAX_RUNNING_REQUESTS="${SM120_MAX_RUNNING_REQUESTS:-}"
CHUNKED_PREFILL_SIZE="${SM120_CHUNKED_PREFILL_SIZE:-}"
MAX_PREFILL_TOKENS="${SM120_MAX_PREFILL_TOKENS:-}"
DISABLE_RADIX_CACHE="${SM120_DISABLE_RADIX_CACHE:-0}"
CACHE_DIR="${SM120_CACHE_DIR:-${HOME}/.cache/blackwell-turbo}"
WHEEL_PATH="${BLACKWELL_TURBO_WHEEL:-}"
ENABLE_VISION="${MUSE_ENABLE_VISION:-0}"
ACTION="start"

usage() {
  cat <<'EOF'
Usage: ./scripts/serve.sh [start|stop] [options]

Presets:
  muse-turbo       Muse-Glimmer-1.5-30B-NVFP4 + hybrid suffix, B=24 draft KV ring, and V=64 tree (peak c=1..2)
  muse-speed       Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 K=16 (peak c=1..2 linear)
  muse-ring        Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 K=16 + draft KV ring
  muse-throughput  Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 K=8 (peak c=4..16 throughput)
  muse-capacity    Muse-Glimmer-1.5-30B-NVFP4 + Hybrid NVFP4 Global KV (3.56x capacity)
  dense            Any dense ModelOpt NVFP4 model (e.g. nvidia/Qwen3-32B-NVFP4)

Options:
  --preset NAME                Preset name (default: muse-speed)
  --model PATH_OR_HF_ID        Target NVFP4 model (local dir or HF repo ID)
  --draft-model PATH_OR_HF_ID  Optional DFlash-2 draft model (Muse-Glimmer presets)
  --served-model NAME          Served OpenAI model ID
  --gpu ID                     CUDA GPU index (default: 0)
  --port PORT                  Host HTTP port (default: 8000)
  --mem-fraction FLOAT         Static KV cache fraction (default: 0.62 muse-turbo B=24, 0.65 muse-capacity, 0.68 muse-speed/muse-ring/muse-throughput, 0.84 muse-turbo / 0.835 other on 32 GB GPU, 0.78 dense)
  --context-length INT         Max sequence length
  --max-running-requests INT   Max concurrent requests (default: 8 for muse-turbo/muse-ring on 32 GB GPU to size draft KV ring to 0.39 GB)
  --chunked-prefill-size INT   Prefill chunk size (default: 32768 on 96 GB GPU, 2048 on 32 GB GPU)
  --max-prefill-tokens INT     Max tokens per prefill batch (default: 32768 on 96 GB GPU, 4096 on 32 GB GPU)
  --disable-radix-cache        Disable RadixAttention prefix caching (for cold benchmarks)
  --cache-dir PATH             Persistent SGLang/FlashInfer/HF cache dir
  --wheel PATH                 Optional prebuilt blackwell_turbo wheel (or BLACKWELL_TURBO_WHEEL)
  --enable-vision              Keep Muse-Glimmer vision encoder enabled (omit --language-model-only)
  --container NAME             Docker container name (default: blackwell-turbo-server)
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    start|stop) ACTION="$1"; shift ;;
    --preset) PRESET="$2"; shift 2 ;;
    --model) MODEL_PATH="$2"; shift 2 ;;
    --draft-model) DRAFT_MODEL_PATH="$2"; shift 2 ;;
    --served-model) SERVED_MODEL="$2"; shift 2 ;;
    --gpu) GPU_ID="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --mem-fraction) MEM_FRACTION="$2"; shift 2 ;;
    --context-length) CONTEXT_LENGTH="$2"; shift 2 ;;
    --max-running-requests) MAX_RUNNING_REQUESTS="$2"; shift 2 ;;
    --chunked-prefill-size) CHUNKED_PREFILL_SIZE="$2"; shift 2 ;;
    --max-prefill-tokens) MAX_PREFILL_TOKENS="$2"; shift 2 ;;
    --disable-radix-cache) DISABLE_RADIX_CACHE="1"; shift ;;
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --wheel) WHEEL_PATH="$2"; shift 2 ;;
    --enable-vision) ENABLE_VISION="1"; shift ;;
    --container) CONTAINER_NAME="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if [ "${ACTION}" = "stop" ]; then
  docker stop -t 30 "${CONTAINER_NAME}" >/dev/null 2>&1 || true
  docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
  echo "[blackwell-turbo] Stopped ${CONTAINER_NAME}."
  exit 0
fi

if [ -z "${WHEEL_PATH}" ]; then
  for _cand in "${REPO_ROOT}"/dist/blackwell_turbo-*.whl; do
    if [ -f "${_cand}" ]; then
      WHEEL_PATH="${_cand}"
    fi
  done
fi

ABS_WHEEL=""
CONTAINER_WHEEL=""
if [ -n "${WHEEL_PATH}" ]; then
  if [ ! -f "${WHEEL_PATH}" ]; then
    echo "[blackwell-turbo] ERROR: wheel not found at '${WHEEL_PATH}'" >&2
    exit 1
  fi
  ABS_WHEEL="$(cd "$(dirname "${WHEEL_PATH}")" && pwd)/$(basename "${WHEEL_PATH}")"
  CONTAINER_WHEEL="/opt/blackwell-turbo/wheel/$(basename "${ABS_WHEEL}")"
fi

# Auto-detect GPU VRAM so 32 GB RTX 5090 and 96 GB RTX PRO 6000 both boot cleanly out of the box.
GPU_VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "${GPU_ID}" 2>/dev/null | head -n1 | tr -dc '0-9' || true)"
IS_32GB_GPU=0
if [ -n "${GPU_VRAM_MIB}" ] && [ "${GPU_VRAM_MIB}" -lt 45000 ]; then
  IS_32GB_GPU=1
fi

if [ "${PRESET}" = "dense" ]; then
  MODEL_PATH="${MODEL_PATH:-nvidia/Qwen3-32B-NVFP4}"
  SERVED_MODEL="${SERVED_MODEL:-qwen3-32b-nvfp4}"
  CONTEXT_LENGTH="${CONTEXT_LENGTH:-32768}"
  DEFAULT_MEM_FRACTION="0.78"
  MEM_FRACTION="${MEM_FRACTION:-${DEFAULT_MEM_FRACTION}}"
  CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-64}"
else
  MODEL_PATH="${MODEL_PATH:-meta-models/Muse-Glimmer-1.5-30B-NVFP4}"
  DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-meta-models/Muse-Glimmer-1.5-30B-NVFP4-Assistant}"
  SERVED_MODEL="${SERVED_MODEL:-muse-glimmer-1.5}"
  if [ "${PRESET}" = "muse-turbo" ]; then
    DEFAULT_BLOCK_SIZE="24"
  elif [ "${PRESET}" = "muse-throughput" ]; then
    DEFAULT_BLOCK_SIZE="8"
  else
    DEFAULT_BLOCK_SIZE="16"
  fi
  _B_SIZE="${MUSE_DFLASH_BLOCK_SIZE:-${DEFAULT_BLOCK_SIZE}}"
  if [ "${IS_32GB_GPU}" = "1" ]; then
    CONTEXT_LENGTH="${CONTEXT_LENGTH:-40960}"
    if [ "${PRESET}" = "muse-turbo" ]; then
      MEM_FRACTION="${MEM_FRACTION:-0.84}"
      MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-8}"
      CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-8}"
    elif [ "${PRESET}" = "muse-ring" ]; then
      MEM_FRACTION="${MEM_FRACTION:-0.835}"
      MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-8}"
      CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-8}"
    elif [ "${PRESET}" = "muse-throughput" ]; then
      MEM_FRACTION="${MEM_FRACTION:-0.835}"
      CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-16}"
    else
      MEM_FRACTION="${MEM_FRACTION:-0.835}"
      CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-8}"
    fi
  elif [ "${PRESET}" = "muse-capacity" ]; then
    CONTEXT_LENGTH="${CONTEXT_LENGTH:-1048576}"
    MEM_FRACTION="${MEM_FRACTION:-0.65}"
    CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-16}"
  else
    CONTEXT_LENGTH="${CONTEXT_LENGTH:-262144}"
    if [ "${PRESET}" = "muse-turbo" ]; then
      DEFAULT_MEM_FRACTION="0.65"
    else
      DEFAULT_MEM_FRACTION="0.68"
    fi
    if [[ "${_B_SIZE}" =~ ^[0-9]+$ ]] && [ "${_B_SIZE}" -ge 24 ] && [ "${PRESET}" != "muse-throughput" ]; then
      DEFAULT_MEM_FRACTION="0.62"
    fi
    MEM_FRACTION="${MEM_FRACTION:-${DEFAULT_MEM_FRACTION}}"
    CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-32}"
  fi
  # Ensure SGLang's SWA write-location buffer (CUDA_GRAPH_MAX_BS * _B_SIZE) fits V=64 bs=2 and Stage-0 K=128 (>= 128 slots).
  if [ "${PRESET}" = "muse-turbo" ] && [[ "${_B_SIZE}" =~ ^[0-9]+$ ]] && [[ "${CUDA_GRAPH_MAX_BS}" =~ ^[0-9]+$ ]]; then
    _MIN_CGBS=$(( (128 + _B_SIZE - 1) / _B_SIZE ))
    if [ "${CUDA_GRAPH_MAX_BS}" -lt "${_MIN_CGBS}" ]; then
      CUDA_GRAPH_MAX_BS="${_MIN_CGBS}"
    fi
  fi
fi

if [ "${IS_32GB_GPU}" = "1" ]; then
  CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-2048}"
  MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-4096}"
else
  CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-32768}"
  MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-32768}"
fi

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
mkdir -p "${CACHE_DIR}/sglang" "${CACHE_DIR}/flashinfer" "${CACHE_DIR}/hf"

SGL_PY="/sgl-workspace/sglang/python/sglang"
DOCKER_ARGS=(
  -d
  --name "${CONTAINER_NAME}"
  --gpus "device=${GPU_ID}"
  --ipc=host
  --ulimit memlock=-1:-1
  --shm-size=16g
  -p "127.0.0.1:${PORT}:8000"
  -v "${CACHE_DIR}/sglang:/root/.cache/sglang:rw"
  -v "${CACHE_DIR}/flashinfer:/root/.cache/flashinfer:rw"
  -v "${CACHE_DIR}/hf:/root/.cache/huggingface:rw"
  -v "${REPO_ROOT}/csrc/common:${SGL_PY}/kernels/jit/csrc/common:ro"
  -v "${REPO_ROOT}/csrc/kernels/sm120_nvfp4_swapab.cuh:${SGL_PY}/kernels/jit/csrc/gemm/sm120_nvfp4_swapab.cuh:ro"
  -v "${REPO_ROOT}/csrc/kernels/sm120_w4a8_gemm.cuh:${SGL_PY}/kernels/jit/csrc/gemm/sm120_w4a8_gemm.cuh:ro"
  -v "${REPO_ROOT}/csrc/kernels/sm120_w4a16_swapab.cuh:${SGL_PY}/kernels/jit/csrc/gemm/sm120_w4a16_swapab.cuh:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/muse_sm120_t4a.py:${SGL_PY}/srt/models/muse_sm120_t4a.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/muse_sm120_t4b.py:${SGL_PY}/srt/models/muse_sm120_t4b.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/muse_sm120_t4c.py:${SGL_PY}/srt/models/muse_sm120_t4c.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/muse_glimmer.py:${SGL_PY}/srt/models/muse_glimmer.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/qwen2.py:${SGL_PY}/srt/models/qwen2.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/qwen2_moe.py:${SGL_PY}/srt/models/qwen2_moe.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/dflash.py:${SGL_PY}/srt/models/dflash.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/modelopt_quant.py:${SGL_PY}/srt/layers/quantization/modelopt_quant.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/dflash_utils.py:${SGL_PY}/srt/speculative/dflash_utils.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/spec_info.py:${SGL_PY}/srt/speculative/spec_info.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/dflash_draft_ring.py:${SGL_PY}/srt/speculative/dflash_draft_ring.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/dflash_worker_v2.py:${SGL_PY}/srt/speculative/dflash_worker_v2.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/muse_suffix_lookup.py:${SGL_PY}/srt/speculative/muse_suffix_lookup.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/muse_kv_compact.py:${SGL_PY}/srt/speculative/muse_kv_compact.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/muse_tree_extractor.py:${SGL_PY}/srt/speculative/muse_tree_extractor.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/muse_tree_graph_runner.py:${SGL_PY}/srt/speculative/muse_tree_graph_runner.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/muse_hybrid_spec.py:${SGL_PY}/srt/speculative/muse_hybrid_spec.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/fused_kv_materialize.py:${SGL_PY}/kernels/ops/speculative/fused_kv_materialize.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/swa_memory_pool.py:${SGL_PY}/srt/mem_cache/swa_memory_pool.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/flashinfer_backend.py:${SGL_PY}/srt/layers/attention/flashinfer_backend.py:ro"
  -v "${REPO_ROOT}/sglang_overlays/python/trtllm_mha_backend.py:${SGL_PY}/srt/layers/attention/trtllm_mha_backend.py:ro"
  -v "${REPO_ROOT}/csrc:/opt/blackwell-turbo/csrc:ro"
  -e "CUDA_MODULE_LOADING=${CUDA_MODULE_LOADING:-EAGER}"
  -e SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
  -e SM120_NVFP4_MLP=1
  -e "SM120_NVFP4_GEMM=${SM120_NVFP4_GEMM:-1}"
  -e "SM120_NVFP4_MAX_M=${SM120_NVFP4_MAX_M:-128}"
  -e "SM120_NVFP4_WIDE_MAX_M=${SM120_NVFP4_WIDE_MAX_M:-64}"
  -e "BLACKWELL_TURBO_CUBLASLT_PREFILL=${BLACKWELL_TURBO_CUBLASLT_PREFILL:-1}"
  -e "BLACKWELL_TURBO_CUBLASLT_AUTOTUNE=${BLACKWELL_TURBO_CUBLASLT_AUTOTUNE:-1}"
  -e "BLACKWELL_TURBO_A16_CUBLASLT_PREFILL=${BLACKWELL_TURBO_A16_CUBLASLT_PREFILL:-1}"
  -e "BLACKWELL_TURBO_DRAFT_LMHEAD_CUBLASLT_MIN_M=${BLACKWELL_TURBO_DRAFT_LMHEAD_CUBLASLT_MIN_M:-24}"
  -e "BLACKWELL_TURBO_FUSED_PREFILL_NORM=${BLACKWELL_TURBO_FUSED_PREFILL_NORM:-1}"
  -e "BLACKWELL_TURBO_INTERLAYER_NORM_FUSION=${BLACKWELL_TURBO_INTERLAYER_NORM_FUSION:-1}"
  -e "BLACKWELL_TURBO_SPARSE_LAST_LAYER=${BLACKWELL_TURBO_SPARSE_LAST_LAYER:-1}"
  -e "BLACKWELL_TURBO_W4A8_MXF8=${BLACKWELL_TURBO_W4A8_MXF8:-0}"
  -e "BLACKWELL_TURBO_FP8_PREFILL=${BLACKWELL_TURBO_FP8_PREFILL:-1}"
  -e "BLACKWELL_TURBO_SPARSE_KV=${BLACKWELL_TURBO_SPARSE_KV:-${BLACKWELL_TURBO_QUEST_SPARSE_KV:-0}}"
  -e "BLACKWELL_TURBO_QUEST_SPARSE_KV=${BLACKWELL_TURBO_QUEST_SPARSE_KV:-${BLACKWELL_TURBO_SPARSE_KV:-0}}"
  -e "BLACKWELL_TURBO_SCREENED_LMHEAD=${BLACKWELL_TURBO_SCREENED_LMHEAD:-0}"
)

if [ -n "${PYTORCH_CUDA_ALLOC_CONF:-}" ]; then
  DOCKER_ARGS+=(-e "PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF}")
elif [ "${IS_32GB_GPU}" = "1" ]; then
  DOCKER_ARGS+=(-e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
fi

if [ -n "${CONTAINER_WHEEL}" ]; then
  echo "[blackwell-turbo] Using wheel: ${ABS_WHEEL}"
  DOCKER_ARGS+=(-v "${ABS_WHEEL}:${CONTAINER_WHEEL}:ro")
elif [[ "${IMAGE}" != ghcr.io/qazi0/blackwell-turbo* ]]; then
  echo "[blackwell-turbo] WARNING: No blackwell_turbo wheel supplied (--wheel / BLACKWELL_TURBO_WHEEL) and none found in ${REPO_ROOT}/dist/." >&2
  echo "[blackwell-turbo] WARNING: Unless ${IMAGE} already has blackwell_turbo installed (e.g. built from Dockerfile), AOT C++/CUDA ops (suffix matcher, GPU tree extractor, NVFP4 attention) will fall back or be unavailable." >&2
fi

if [ -d "${MODEL_PATH}" ]; then
  ABS_MODEL="$(cd "${MODEL_PATH}" && pwd)"
  DOCKER_ARGS+=(-v "${ABS_MODEL}:/models/target:ro")
  MODEL_ARG="/models/target"
else
  MODEL_ARG="${MODEL_PATH}"
fi

DRAFT_ARG=""
if [ -n "${DRAFT_MODEL_PATH}" ]; then
  if [ -d "${DRAFT_MODEL_PATH}" ]; then
    ABS_DRAFT="$(cd "${DRAFT_MODEL_PATH}" && pwd)"
    DOCKER_ARGS+=(-v "${ABS_DRAFT}:/models/draft:ro")
    DRAFT_ARG="/models/draft"
  else
    DRAFT_ARG="${DRAFT_MODEL_PATH}"
  fi
fi

if [ -n "${HF_TOKEN:-}" ]; then
  DOCKER_ARGS+=(-e "HF_TOKEN=${HF_TOKEN}")
fi

SGLANG_ARGS=(
  python3 -m sglang.launch_server
  --model-path "${MODEL_ARG}"
  --served-model-name "${SERVED_MODEL}"
  --host 0.0.0.0
  --port 8000
  --enable-metrics
  --enable-cache-report
  --mem-fraction-static "${MEM_FRACTION}"
  --context-length "${CONTEXT_LENGTH}"
  --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}"
  --max-prefill-tokens "${MAX_PREFILL_TOKENS}"
  --fp4-gemm-backend flashinfer_cutedsl
)

if [ -n "${MAX_RUNNING_REQUESTS}" ]; then
  SGLANG_ARGS+=(--max-running-requests "${MAX_RUNNING_REQUESTS}")
fi

if [ "${DISABLE_RADIX_CACHE}" = "1" ]; then
  SGLANG_ARGS+=(--disable-radix-cache)
fi

case "${PRESET}" in
  dense)
    SGLANG_ARGS+=(--cuda-graph-max-bs-decode "${CUDA_GRAPH_MAX_BS}")
    ;;
  muse-turbo|muse-speed|muse-ring|muse-throughput|muse-capacity)
    # On 32 GB RTX 5090, muse-turbo reuses the a16_cublaslt weight buffers for T4B=1 + lm_head
    # (verified 66,752 Full KV tokens, direct_tree_mask=True, quality_gate ALL_PASSED). Keep T4B=0
    # on other 32 GB presets (e.g. muse-throughput c=16 / muse-capacity) to preserve peak KV headroom.
    DEFAULT_T4B=1
    DEFAULT_T4B_LM_HEAD=1
    DEFAULT_MAX_VERIFY_TOKENS=512
    if [ "${IS_32GB_GPU}" = "1" ]; then
      DEFAULT_MAX_VERIFY_TOKENS=128
      if [ "${PRESET}" != "muse-turbo" ]; then
        DEFAULT_T4B=0
        DEFAULT_T4B_LM_HEAD=0
      fi
    fi
    DOCKER_ARGS+=(
      -e MUSE_TURBO_FUSED_QKV_GATE=1
      -e MUSE_TURBO_FUSED_DRAFT_KV=1
      -e MUSE_TURBO_SM120_MLP_T4A=1
      -e "MUSE_TURBO_T4A_MAX_M=${MUSE_TURBO_T4A_MAX_M:-128}"
      -e "MUSE_TURBO_SM120_W4A8_T4B=${MUSE_TURBO_SM120_W4A8_T4B:-${DEFAULT_T4B}}"
      -e "MUSE_TURBO_W4A8_INCLUDE_LM_HEAD=${MUSE_TURBO_W4A8_INCLUDE_LM_HEAD:-${DEFAULT_T4B_LM_HEAD}}"
      -e MUSE_TURBO_SM120_W4A16_T4C=1
      -e "MUSE_TURBO_T4C_MAX_M=${MUSE_TURBO_T4C_MAX_M:-64}"
      -e "SGLANG_OPT_DFLASH_AUX_OVERLAP=${SGLANG_OPT_DFLASH_AUX_OVERLAP:-1}"
      -e "SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH=${SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH:-1}"
      -e "SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY=${SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY:-1}"
      -e "BLACKWELL_TURBO_SPEC_MODE=${BLACKWELL_TURBO_SPEC_MODE:-ze}"
      -e "BLACKWELL_TURBO_ZE_BETA=${BLACKWELL_TURBO_ZE_BETA:-0.25}"
      -e "BLACKWELL_TURBO_ADAPTIVE_K=${BLACKWELL_TURBO_ADAPTIVE_K:-0}"
      -e "BLACKWELL_TURBO_ATTN_BRIDGE=${BLACKWELL_TURBO_ATTN_BRIDGE:-1}"
      -e "BLACKWELL_TURBO_DRAFT_PREFILL_TAIL_CAP=${BLACKWELL_TURBO_DRAFT_PREFILL_TAIL_CAP:-1}"
      -e "MUSE_DFLASH_BLOCK_SIZE=${_B_SIZE}"
    )
    SGLANG_ARGS+=(
      --trust-remote-code
      --tool-call-parser muse
      --reasoning-parser muse
      --cuda-graph-max-bs-decode "${CUDA_GRAPH_MAX_BS}"
      --decode-attention-backend trtllm_mha
      --prefill-attention-backend flashinfer
      --speculative-algorithm DFLASH
      --speculative-draft-model-path "${DRAFT_ARG}"
    )
    if [ "${IS_32GB_GPU}" = "1" ]; then
      SGLANG_ARGS+=(--cuda-graph-backend-prefill=disabled)
      if [ "${PRESET}" != "muse-capacity" ]; then
        SGLANG_ARGS+=(--swa-full-tokens-ratio "${MUSE_SWA_FULL_TOKENS_RATIO:-0.25}")
      fi
    fi
    if [ "${ENABLE_VISION}" != "1" ]; then
      SGLANG_ARGS+=(--language-model-only)
    fi
    if [ "${PRESET}" = "muse-turbo" ]; then
      DOCKER_ARGS+=(
        -e "SGLANG_OPT_DFLASH_DRAFT_KV_RING=${SGLANG_OPT_DFLASH_DRAFT_KV_RING:-1}"
        -e "MUSE_TURBO_HYBRID_SPEC=1"
        -e "MUSE_TURBO_STAGE0_SUFFIX=${MUSE_TURBO_STAGE0_SUFFIX:-1}"
        -e "MUSE_TURBO_STAGE1_TREE=${MUSE_TURBO_STAGE1_TREE:-1}"
        -e "MUSE_TURBO_TIER_C_K128=${MUSE_TURBO_TIER_C_K128:-1}"
        -e "MUSE_TURBO_TREE_V=${MUSE_TURBO_TREE_V:-64}"
        -e "MUSE_TURBO_MAX_VERIFY_TOKENS=${MUSE_TURBO_MAX_VERIFY_TOKENS:-${DEFAULT_MAX_VERIFY_TOKENS}}"
        -e "MUSE_TURBO_TREE_TAU=${MUSE_TURBO_TREE_TAU:-0.65}"
        -e "MUSE_TURBO_SPINE_THRESH=${MUSE_TURBO_SPINE_THRESH:-0.20}"
      )
      SGLANG_ARGS+=(--speculative-num-draft-tokens "${_B_SIZE}" --speculative-draft-attention-backend "${MUSE_DRAFT_ATTN_BACKEND:-trtllm_mha}")
    elif [ "${PRESET}" = "muse-speed" ]; then
      SGLANG_ARGS+=(--speculative-num-draft-tokens "${_B_SIZE}")
    elif [ "${PRESET}" = "muse-ring" ]; then
      DOCKER_ARGS+=(-e SGLANG_OPT_DFLASH_DRAFT_KV_RING=1)
      SGLANG_ARGS+=(--speculative-num-draft-tokens "${_B_SIZE}" --speculative-draft-attention-backend "${MUSE_DRAFT_ATTN_BACKEND:-trtllm_mha}")
    elif [ "${PRESET}" = "muse-throughput" ]; then
      SGLANG_ARGS+=(--speculative-num-draft-tokens 8)
    elif [ "${PRESET}" = "muse-capacity" ]; then
      CAPACITY_MAX_TOTAL_TOKENS="${MUSE_CAPACITY_MAX_TOTAL_TOKENS:-1048576}"
      if [ "${IS_32GB_GPU}" = "1" ]; then
        CAPACITY_MAX_TOTAL_TOKENS="${MUSE_CAPACITY_MAX_TOTAL_TOKENS:-131072}"
      fi
      DOCKER_ARGS+=(
        -e MUSE_TURBO_HYBRID_NVFP4_KV=1
        -e "MUSE_TURBO_SM120_NVFP4_ATTN=${MUSE_TURBO_SM120_NVFP4_ATTN:-1}"
        -e "MUSE_TURBO_SM120_BF16_SWA_ATTN=${MUSE_TURBO_SM120_BF16_SWA_ATTN:-1}"
      )
      SGLANG_ARGS+=(
        --kv-cache-dtype nvfp4
        --speculative-draft-kv-cache-dtype bf16
        --speculative-attention-mode decode
        --max-total-tokens "${CAPACITY_MAX_TOTAL_TOKENS}"
        --swa-full-tokens-ratio "${MUSE_SWA_FULL_TOKENS_RATIO:-0.25}"
        --speculative-num-draft-tokens 16
      )
    fi
    ;;
  *)
    echo "ERROR: Unknown --preset '${PRESET}'" >&2
    exit 1
    ;;
esac

echo "[blackwell-turbo] Starting ${CONTAINER_NAME} on GPU ${GPU_ID} (port ${PORT}, preset=${PRESET})..."
if [ -n "${CONTAINER_WHEEL}" ]; then
  docker run "${DOCKER_ARGS[@]}" "${IMAGE}" \
    bash -c 'python3 -m pip install --no-deps --force-reinstall --progress-bar off -q "$1" && shift && exec "$@"' \
    _ "${CONTAINER_WHEEL}" "${SGLANG_ARGS[@]}" >/dev/null
else
  docker run "${DOCKER_ARGS[@]}" "${IMAGE}" \
    bash -c 'python3 -c "import blackwell_turbo" 2>/dev/null || echo "[blackwell-turbo] WARNING: blackwell_turbo package is NOT installed in this container; pass --wheel PATH (or BLACKWELL_TURBO_WHEEL) or build from Dockerfile." >&2; exec "$@"' \
    _ "${SGLANG_ARGS[@]}" >/dev/null
fi

t0=$(date +%s)
for _ in $(seq 1 240); do
  if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    echo "[blackwell-turbo] ERROR: container exited early:" >&2
    docker logs --tail 60 "${CONTAINER_NAME}" >&2 || true
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    dt=$(( $(date +%s) - t0 ))
    echo "[blackwell-turbo] READY in ${dt}s at http://127.0.0.1:${PORT}/v1 (model=${SERVED_MODEL})"
    exit 0
  fi
  sleep 2
done

echo "[blackwell-turbo] ERROR: timed out waiting for /health" >&2
docker logs --tail 60 "${CONTAINER_NAME}" >&2 || true
exit 1
