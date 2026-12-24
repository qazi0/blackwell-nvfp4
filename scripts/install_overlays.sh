#!/usr/bin/env bash
# Install blackwell-nvfp4 SM120a CUDA/PTX kernels and SGLang overlays into an SGLang tree.
set -euo pipefail

REPO_ROOT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SGL_PY="${SGLANG_PYTHON_DIR:-/sgl-workspace/sglang/python/sglang}"

if [ ! -d "${SGL_PY}/srt/models" ]; then
  echo "ERROR: SGLang python directory not found at ${SGL_PY}. Set SGLANG_PYTHON_DIR." >&2
  exit 1
fi

install -Dm644 "${REPO_ROOT}/csrc/common/sm120_common.cuh"           "${SGL_PY}/kernels/jit/csrc/common/sm120_common.cuh"
install -Dm644 "${REPO_ROOT}/csrc/kernels/sm120_nvfp4_swapab.cuh"    "${SGL_PY}/kernels/jit/csrc/gemm/sm120_nvfp4_swapab.cuh"
install -Dm644 "${REPO_ROOT}/csrc/kernels/sm120_w4a8_gemm.cuh"       "${SGL_PY}/kernels/jit/csrc/gemm/sm120_w4a8_gemm.cuh"
install -Dm644 "${REPO_ROOT}/csrc/kernels/sm120_w4a16_swapab.cuh"    "${SGL_PY}/kernels/jit/csrc/gemm/sm120_w4a16_swapab.cuh"

install -Dm644 "${REPO_ROOT}/sglang_overlays/python/muse_sm120_t4a.py"         "${SGL_PY}/srt/models/muse_sm120_t4a.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/muse_sm120_t4b.py"         "${SGL_PY}/srt/models/muse_sm120_t4b.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/muse_sm120_t4c.py"         "${SGL_PY}/srt/models/muse_sm120_t4c.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/muse_glimmer.py"           "${SGL_PY}/srt/models/muse_glimmer.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/qwen2.py"                  "${SGL_PY}/srt/models/qwen2.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/qwen2_moe.py"              "${SGL_PY}/srt/models/qwen2_moe.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/dflash.py"                 "${SGL_PY}/srt/models/dflash.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/modelopt_quant.py"         "${SGL_PY}/srt/layers/quantization/modelopt_quant.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/dflash_utils.py"           "${SGL_PY}/srt/speculative/dflash_utils.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/spec_info.py"              "${SGL_PY}/srt/speculative/spec_info.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/dflash_draft_ring.py"      "${SGL_PY}/srt/speculative/dflash_draft_ring.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/dflash_worker_v2.py"       "${SGL_PY}/srt/speculative/dflash_worker_v2.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/muse_suffix_lookup.py"     "${SGL_PY}/srt/speculative/muse_suffix_lookup.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/muse_kv_compact.py"        "${SGL_PY}/srt/speculative/muse_kv_compact.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/muse_tree_extractor.py"    "${SGL_PY}/srt/speculative/muse_tree_extractor.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/muse_tree_graph_runner.py" "${SGL_PY}/srt/speculative/muse_tree_graph_runner.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/muse_hybrid_spec.py"       "${SGL_PY}/srt/speculative/muse_hybrid_spec.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/fused_kv_materialize.py"   "${SGL_PY}/kernels/ops/speculative/fused_kv_materialize.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/swa_memory_pool.py"        "${SGL_PY}/srt/mem_cache/swa_memory_pool.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/flashinfer_backend.py"     "${SGL_PY}/srt/layers/attention/flashinfer_backend.py"
install -Dm644 "${REPO_ROOT}/sglang_overlays/python/trtllm_mha_backend.py"     "${SGL_PY}/srt/layers/attention/trtllm_mha_backend.py"

echo "[blackwell-nvfp4] Installed 4 SM120a PTX headers and 21 SGLang overlay files into ${SGL_PY}."
