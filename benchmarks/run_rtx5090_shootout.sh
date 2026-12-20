#!/usr/bin/env bash
# End-to-end RTX 5090 (32 GB, sm_120a, 170 SMs) benchmark script run directly inside
# the lmsysorg/sglang:dev-cu13-muse-glimmer-15 RunPod container.
set -euo pipefail

export PATH="/opt/sglang/bin:/usr/local/cuda/bin:${PATH}"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TQDM_DISABLE=1

REPO="/root/blackwell-nvfp4"
MODELS="/root/models"
OUT="/root/results_5090"
mkdir -p "$MODELS" "$OUT" /root/.cache/sglang /root/.cache/flashinfer /root/.cache/huggingface

echo "=== 0. GPU & Host Telemetry ==="
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm,clocks.max.mem --format=csv
python3 -c '
import torch
p = torch.cuda.get_device_properties(0)
print(f"torch={torch.__version__} name={p.name} cc={p.major}.{p.minor} sm_count={p.multi_processor_count} mem_gb={p.total_memory/1e9:.2f}")
'

echo "=== 1. Download Muse-Glimmer-1.5-30B-NVFP4 + Assistant (fast hf_transfer) ==="
pip install -q hf_transfer 2>/dev/null || true
export HF_HUB_ENABLE_HF_TRANSFER=1
python3 - << 'PYEOF'
from huggingface_hub import snapshot_download
snapshot_download("meta-models/Muse-Glimmer-1.5-30B-NVFP4", local_dir="/root/models/muse-target")
snapshot_download("meta-models/Muse-Glimmer-1.5-30B-NVFP4-Assistant", local_dir="/root/models/muse-draft")
print("MODELS_DOWNLOADED_OK")
PYEOF

echo "=== 2. Back up stock SGLang files for clean Stock SGLang baseline ==="
SGL_PY="/sgl-workspace/sglang/python/sglang"
if [ ! -d /root/sgl_stock_backup ]; then
  mkdir -p /root/sgl_stock_backup
  for rel in \
    srt/models/muse_glimmer.py \
    srt/models/qwen2.py \
    srt/models/qwen2_moe.py \
    srt/models/dflash.py \
    srt/layers/quantization/modelopt_quant.py \
    srt/speculative/dflash_utils.py \
    srt/speculative/spec_info.py \
    srt/speculative/dflash_draft_ring.py \
    srt/speculative/dflash_worker_v2.py \
    kernels/ops/speculative/fused_kv_materialize.py \
    srt/mem_cache/swa_memory_pool.py \
    srt/layers/attention/flashinfer_backend.py \
    srt/layers/attention/trtllm_mha_backend.py; do
    mkdir -p "/root/sgl_stock_backup/$(dirname "$rel")"
    cp -a "${SGL_PY}/${rel}" "/root/sgl_stock_backup/${rel}"
  done
fi

wait_health() {
  local pid=$1
  for _ in $(seq 1 240); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "SERVER_EXITED_EARLY" >&2
      tail -n 60 /root/server.log >&2 || true
      return 1
    fi
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "SERVER_READY"
      return 0
    fi
    sleep 2
  done
  echo "SERVER_TIMEOUT" >&2
  tail -n 60 /root/server.log >&2 || true
  return 1
}

stop_server() {
  pkill -9 -f "sglang.launch_server" >/dev/null 2>&1 || true
  pkill -9 -f "sglang::scheduler" >/dev/null 2>&1 || true
  sleep 3
}

COMMON_ARGS=(
  --model-path /root/models/muse-target
  --served-model-name muse-glimmer-1.5
  --host 0.0.0.0 --port 8000
  --enable-metrics
  --mem-fraction-static 0.78
  --context-length 32768
  --trust-remote-code
  --language-model-only
  --tool-call-parser muse
  --reasoning-parser muse
  --cuda-graph-max-bs-decode 8
  --decode-attention-backend trtllm_mha
  --prefill-attention-backend flashinfer
  --speculative-algorithm DFLASH
  --speculative-draft-model-path /root/models/muse-draft
  --speculative-num-draft-tokens 16
)

echo "=== 3. Arm 1: Stock SGLang (flashinfer_cutlass, ZERO overlays) on RTX 5090 ==="
stop_server
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
  python3 -m sglang.launch_server "${COMMON_ARGS[@]}" --fp4-gemm-backend flashinfer_cutlass \
  > /root/server.log 2>&1 &
SPID=$!
wait_health "$SPID"
python3 "${REPO}/benchmarks/bench_hybrid_spec.py" \
  --port 8000 --gpu 0 --label rtx5090_stock_sglang --panels A,B,L \
  --out "${OUT}/rtx5090_stock_sglang.json"
stop_server

echo "=== 4. Install blackwell-nvfp4 SM120a Kernels + Hybrid Overlays ==="
bash "${REPO}/scripts/install_overlays.sh" "${REPO}"

echo "=== 5. Layer-0 Real-Weight MLP Microbenchmark on RTX 5090 (170 SMs) ==="
python3 - << 'PYEOF' > "${OUT}/rtx5090_layer0_microbench.json"
import json, types, torch
from safetensors import safe_open
from pathlib import Path
from sglang.srt.models import muse_sm120_t4a as t4a
from sglang.srt.layers.quantization.utils import swizzle_blockscale
from flashinfer import fp4_quantize, mm_fp4

model_dir = Path("/root/models/muse-target")
idx = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
gate_k = next(k for k in idx if k.endswith("layers.0.mlp.gate_proj.weight"))
pref = gate_k[: -len(".gate_proj.weight")]
def load_t(name):
    with safe_open(model_dir / idx[name], framework="pt", device="cuda") as f:
        return f.get_tensor(name)

gu_w = torch.cat([load_t(f"{pref}.gate_proj.weight"), load_t(f"{pref}.up_proj.weight")], dim=0).contiguous()
gu_ws = torch.cat([load_t(f"{pref}.gate_proj.weight_scale"), load_t(f"{pref}.up_proj.weight_scale")], dim=0).contiguous()
gu_w2 = torch.maximum(load_t(f"{pref}.gate_proj.weight_scale_2").float(), load_t(f"{pref}.up_proj.weight_scale_2").float())
gu_a = torch.maximum(load_t(f"{pref}.gate_proj.input_scale").float(), load_t(f"{pref}.up_proj.input_scale").float())
dn_w = load_t(f"{pref}.down_proj.weight").contiguous()
dn_ws = load_t(f"{pref}.down_proj.weight_scale").contiguous()
dn_w2 = load_t(f"{pref}.down_proj.weight_scale_2").float()
dn_a = load_t(f"{pref}.down_proj.input_scale").float()

gu_ws_i = swizzle_blockscale(gu_ws).contiguous()
dn_ws_i = swizzle_blockscale(dn_ws).contiguous()
gu_alpha = (gu_a * gu_w2).reshape(1).float().contiguous()
dn_alpha = (dn_a * dn_w2).reshape(1).float().contiguous()
gu_gs = (1.0 / gu_a).reshape(1).float().contiguous()
dn_gs = (1.0 / dn_a).reshape(1).float().contiguous()

mlp = types.SimpleNamespace(
    gate_up_proj=types.SimpleNamespace(
        weight=gu_w, weight_scale_interleaved=gu_ws_i, alpha=gu_alpha, input_scale_inv=gu_gs,
        bias=None, weights_padding_cols=0, tp_size=1,
    ),
    down_proj=types.SimpleNamespace(
        weight=dn_w, weight_scale_interleaved=dn_ws_i, alpha=dn_alpha, input_scale_inv=dn_gs,
        bias=None, weights_padding_cols=0, tp_size=1,
    ),
)
t4a.warmup_t4a(torch.device("cuda"))

H = gu_w.shape[1] * 2
bytes_mlp = gu_w.numel() + gu_ws.numel() + dn_w.numel() + dn_ws.numel()
l2_flush = torch.empty((256 * 1024 * 1024 // 4,), dtype=torch.int32, device="cuda")

def bench(fn, iters=60, warm=15):
    for _ in range(warm):
        l2_flush.zero_()
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        l2_flush.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    times.sort()
    return round(times[len(times)//2], 2)

rows = []
for M in [1, 4, 8, 16, 32, 64]:
    x = torch.randn((M, H), dtype=torch.bfloat16, device="cuda") * 0.1
    def run_t4a():
        return t4a.run_sm120_mlp(mlp, x)
    def run_fi(backend):
        q, qs = fp4_quantize(x, gu_gs, is_sf_swizzled_layout=True)
        gu = mm_fp4(q, gu_w.t(), qs, gu_ws_i.t(), gu_alpha, torch.bfloat16, backend=backend)
        g, u = gu.chunk(2, dim=-1)
        act = (torch.nn.functional.silu(g.float()) * u.float()).to(torch.bfloat16)
        qa, qas = fp4_quantize(act, dn_gs, is_sf_swizzled_layout=True)
        return mm_fp4(qa, dn_w.t(), qas, dn_ws_i.t(), dn_alpha, torch.bfloat16, backend=backend)
    y_t4a = run_t4a()
    y_ref = run_fi("cutlass")
    cos = float(torch.nn.functional.cosine_similarity(y_t4a.float().flatten(), y_ref.float().flatten(), dim=0))
    t_t4a = bench(run_t4a)
    t_cut = bench(lambda: run_fi("cutlass"))
    t_dsl = bench(lambda: run_fi("cute-dsl"))
    gbps = round((bytes_mlp / (t_t4a * 1e-6)) / 1e9, 1)
    rows.append({
        "M": M,
        "t4a_us": t_t4a,
        "t4a_gbps": gbps,
        "cutlass_us": t_cut,
        "cutedsl_us": t_dsl,
        "vs_cutlass": round(t_cut / t_t4a, 3),
        "vs_cutedsl": round(t_dsl / t_t4a, 3),
        "cosine_sim": round(cos, 6),
    })

p = torch.cuda.get_device_properties(0)
print(json.dumps({
    "gpu": p.name,
    "sm_count": p.multi_processor_count,
    "mlp_weight_bytes": bytes_mlp,
    "rows": rows,
}, indent=2))
PYEOF
cat "${OUT}/rtx5090_layer0_microbench.json"

echo "=== 6. Arm 2: blackwell-nvfp4 K=16 (muse-speed) on RTX 5090 ==="
stop_server
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
SM120_NVFP4_MLP=1 SM120_NVFP4_MAX_M=64 \
MUSE_TURBO_FUSED_QKV_GATE=1 MUSE_TURBO_FUSED_DRAFT_KV=1 \
MUSE_TURBO_SM120_MLP_T4A=1 MUSE_TURBO_T4A_MAX_M=64 \
MUSE_TURBO_SM120_W4A8_T4B=1 MUSE_TURBO_W4A8_INCLUDE_LM_HEAD=1 \
MUSE_TURBO_SM120_W4A16_T4C=1 MUSE_TURBO_T4C_MAX_M=32 \
  python3 -m sglang.launch_server "${COMMON_ARGS[@]}" --fp4-gemm-backend flashinfer_cutedsl \
  > /root/server.log 2>&1 &
SPID=$!
wait_health "$SPID"
python3 "${REPO}/benchmarks/bench_hybrid_spec.py" \
  --port 8000 --gpu 0 --label rtx5090_k16 --panels A,B,L \
  --out "${OUT}/rtx5090_k16.json"
stop_server

echo "=== 7. Arm 3: blackwell-nvfp4 muse-turbo (V=32 Tree + K=512 Stage-0) on RTX 5090 ==="
stop_server
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
SM120_NVFP4_MLP=1 SM120_NVFP4_MAX_M=64 \
MUSE_TURBO_FUSED_QKV_GATE=1 MUSE_TURBO_FUSED_DRAFT_KV=1 \
MUSE_TURBO_SM120_MLP_T4A=1 MUSE_TURBO_T4A_MAX_M=64 \
MUSE_TURBO_SM120_W4A8_T4B=1 MUSE_TURBO_W4A8_INCLUDE_LM_HEAD=1 \
MUSE_TURBO_SM120_W4A16_T4C=1 MUSE_TURBO_T4C_MAX_M=32 \
MUSE_TURBO_HYBRID_SPEC=1 MUSE_TURBO_STAGE0_SUFFIX=1 MUSE_TURBO_STAGE1_TREE=1 \
MUSE_TURBO_TIER_C_K128=1 MUSE_TURBO_TREE_V=32 MUSE_TURBO_MAX_VERIFY_TOKENS=512 \
MUSE_TURBO_TREE_TAU=0.65 MUSE_TURBO_SPINE_THRESH=0.20 \
  python3 -m sglang.launch_server "${COMMON_ARGS[@]}" --fp4-gemm-backend flashinfer_cutedsl \
  > /root/server.log 2>&1 &
SPID=$!
wait_health "$SPID"
python3 "${REPO}/benchmarks/bench_hybrid_spec.py" \
  --port 8000 --gpu 0 --label rtx5090_muse_turbo --panels A,B,L,S \
  --out "${OUT}/rtx5090_muse_turbo.json"
stop_server
echo "RTX5090_ALL_DONE"
