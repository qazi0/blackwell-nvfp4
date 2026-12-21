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
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.quantization.utils import swizzle_blockscale
from flashinfer import fp4_quantize, mm_fp4
from flashinfer.autotuner import autotune

try:
    from sglang.srt.layers.quantization.silu_fp4_quant_fusion import (
        silu_and_mul_fp4_quant as _sgl_silu_fp4_quant,
    )
except Exception:
    _sgl_silu_fp4_quant = None

try:
    from flashinfer import silu_and_mul_scaled_nvfp4_experts_quantize as _fi_silu_fp4_quant
except Exception:
    _fi_silu_fp4_quant = None

# 1. Measure physical 1 GiB read-only streaming bandwidth before running kernels.
ro_1gib = torch.ones((1024**3 // 4,), dtype=torch.float32, device="cuda")
for _ in range(5):
    _ = ro_1gib.sum()
torch.cuda.synchronize()
ro_times_ms = []
for _ in range(20):
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    _ = ro_1gib.sum()
    e.record()
    torch.cuda.synchronize()
    ro_times_ms.append(s.elapsed_time(e))
ro_times_ms.sort()
peak_ro_bw_gbps = round((1024**3 / 1e9) / (ro_times_ms[len(ro_times_ms) // 2] * 1e-3), 1)
del ro_1gib
torch.cuda.empty_cache()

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
        bias=None, weights_padding_cols=0, tp_size=1, scheme=None,
    ),
    _down_input_scale_inv_1d=dn_gs.reshape(1),
    _masked_m_cache={},
)
act_fn = SiluAndMul()
t4a.warmup_t4a(torch.device("cuda"))

I = gu_w.shape[0] // 2
H = gu_w.shape[1] * 2
bytes_mlp = gu_w.numel() + gu_ws.numel() + dn_w.numel() + dn_ws.numel()

# 2. Clean 256 MiB read-only L2 flush (eliminates dirty writeback artifact from .zero_()).
l2_flush = torch.ones((256 * 1024 * 1024 // 4,), dtype=torch.float32, device="cuda")

def bench(fn, iters=60, warm=15):
    for _ in range(warm):
        _ = l2_flush.sum()
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        _ = l2_flush.sum()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    times.sort()
    return round(times[len(times) // 2], 2)

def fused_silu_fp4_quant(gate_up, masked_m):
    if _sgl_silu_fp4_quant is not None:
        return _sgl_silu_fp4_quant(mlp, gate_up)
    if _fi_silu_fp4_quant is not None:
        y_fp4, y_sf = _fi_silu_fp4_quant(
            gate_up.unsqueeze(0),
            masked_m,
            mlp._down_input_scale_inv_1d,
        )
        y_fp4 = y_fp4.squeeze(0).view(torch.uint8)
        m_padded = y_sf.shape[2] * y_sf.shape[0] * y_sf.shape[3]
        y_sf = y_sf.view(torch.uint8).permute(2, 4, 0, 1, 3, 5).reshape(m_padded, -1)
        return y_fp4, y_sf
    return None

BACKENDS = (
    ("cutlass", "cutlass"),
    ("cute-dsl", "cutedsl"),
    ("b12x", "b12x"),
)

rows = []
for M in [1, 4, 8, 16, 32, 64]:
    x = torch.randn((M, H), dtype=torch.bfloat16, device="cuda") * 0.1
    out_gu = torch.empty((M, 2 * I), dtype=torch.bfloat16, device="cuda")
    out_dn = torch.empty((M, H), dtype=torch.bfloat16, device="cuda")
    masked_m = torch.tensor([M], dtype=torch.int32, device="cuda")

    # Pre-quantized reference inputs for autotuning and isolated 2-GEMM timing.
    q_ref, qs_ref = fp4_quantize(x, gu_gs, is_sf_swizzled_layout=True)
    mm_fp4(q_ref, gu_w.t(), qs_ref, gu_ws_i.t(), gu_alpha, torch.bfloat16, out=out_gu, backend="cutlass")
    act_ref = act_fn(out_gu)
    qa_ref, qas_ref = fp4_quantize(act_ref, dn_gs, is_sf_swizzled_layout=True)

    # Probe optional FlashInfer/SGLang fused SiLU+FP4 quant path on this GPU.
    fused_silu_ok = False
    if _sgl_silu_fp4_quant is not None or _fi_silu_fp4_quant is not None:
        try:
            fq, fqs = fused_silu_fp4_quant(out_gu, masked_m)
            mm_fp4(fq, dn_w.t(), fqs, dn_ws_i.t(), dn_alpha, torch.bfloat16, out=out_dn, backend="cutlass")
            torch.cuda.synchronize()
            fused_silu_ok = True
        except Exception:
            fused_silu_ok = False

    def run_t4a():
        return t4a.run_sm120_mlp(mlp, x)

    def make_fi_full(backend):
        def _run():
            q, qs = fp4_quantize(x, gu_gs, is_sf_swizzled_layout=True)
            mm_fp4(q, gu_w.t(), qs, gu_ws_i.t(), gu_alpha, torch.bfloat16, out=out_gu, backend=backend)
            act = act_fn(out_gu)
            qa, qas = fp4_quantize(act, dn_gs, is_sf_swizzled_layout=True)
            mm_fp4(qa, dn_w.t(), qas, dn_ws_i.t(), dn_alpha, torch.bfloat16, out=out_dn, backend=backend)
            return out_dn
        return _run

    def make_fi_2gemm(backend):
        def _run():
            mm_fp4(q_ref, gu_w.t(), qs_ref, gu_ws_i.t(), gu_alpha, torch.bfloat16, out=out_gu, backend=backend)
            mm_fp4(qa_ref, dn_w.t(), qas_ref, dn_ws_i.t(), dn_alpha, torch.bfloat16, out=out_dn, backend=backend)
            return out_dn
        return _run

    def make_fi_fused_silu(backend):
        def _run():
            q, qs = fp4_quantize(x, gu_gs, is_sf_swizzled_layout=True)
            mm_fp4(q, gu_w.t(), qs, gu_ws_i.t(), gu_alpha, torch.bfloat16, out=out_gu, backend=backend)
            qa, qas = fused_silu_fp4_quant(out_gu, masked_m)
            mm_fp4(qa, dn_w.t(), qas, dn_ws_i.t(), dn_alpha, torch.bfloat16, out=out_dn, backend=backend)
            return out_dn
        return _run

    y_t4a = run_t4a().clone()
    y_ref = make_fi_full("cutlass")().clone()
    cos = float(torch.nn.functional.cosine_similarity(y_t4a.float().flatten(), y_ref.float().flatten(), dim=0))

    t_t4a = bench(run_t4a)
    t4a_gbps = round((bytes_mlp / (t_t4a * 1e-6)) / 1e9, 1)
    row = {
        "M": M,
        "t4a_us": t_t4a,
        "t4a_gbps": t4a_gbps,
        "pct_peak_ro": round(100.0 * t4a_gbps / peak_ro_bw_gbps, 1),
        "fused_silu_fp4_available": fused_silu_ok,
    }

    for backend, key in BACKENDS:
        try:
            with autotune(True):
                mm_fp4(q_ref, gu_w.t(), qs_ref, gu_ws_i.t(), gu_alpha, torch.bfloat16, out=out_gu, backend=backend)
                mm_fp4(qa_ref, dn_w.t(), qas_ref, dn_ws_i.t(), dn_alpha, torch.bfloat16, out=out_dn, backend=backend)
            t_full = bench(make_fi_full(backend))
            t_2gemm = bench(make_fi_2gemm(backend))
            full_gbps = round((bytes_mlp / (t_full * 1e-6)) / 1e9, 1)
            gemm2_gbps = round((bytes_mlp / (t_2gemm * 1e-6)) / 1e9, 1)
            row[f"{key}_us"] = t_full
            row[f"{key}_gbps"] = full_gbps
            row[f"{key}_pct_peak_ro"] = round(100.0 * full_gbps / peak_ro_bw_gbps, 1)
            row[f"{key}_2gemm_us"] = t_2gemm
            row[f"{key}_2gemm_gbps"] = gemm2_gbps
            row[f"{key}_2gemm_pct_peak_ro"] = round(100.0 * gemm2_gbps / peak_ro_bw_gbps, 1)
            row[f"vs_{key}"] = round(t_full / t_t4a, 3)
            row[f"vs_{key}_2gemm"] = round(t_2gemm / t_t4a, 3)
            if fused_silu_ok:
                t_fs = bench(make_fi_fused_silu(backend))
                row[f"{key}_fused_silu_us"] = t_fs
                row[f"vs_{key}_fused_silu"] = round(t_fs / t_t4a, 3)
        except Exception as exc:
            row[f"{key}_us"] = None
            row[f"{key}_2gemm_us"] = None
            row[f"{key}_error"] = str(exc)

    row["cosine_sim"] = round(cos, 6)
    rows.append(row)

p = torch.cuda.get_device_properties(0)
print(json.dumps({
    "gpu": p.name,
    "sm_count": p.multi_processor_count,
    "measured_peak_ro_bw_gbps": peak_ro_bw_gbps,
    "mlp_weight_bytes": bytes_mlp,
    "autotuned_baselines": True,
    "l2_flush": "256MiB_ro_sum",
    "silu_reference": "sglang.srt.layers.activation.SiluAndMul",
    "rows": rows,
}, indent=2))
PYEOF
cat "${OUT}/rtx5090_layer0_microbench.json"

# Default T4B=0 on 32 GB RTX 5090 (matching scripts/serve.sh) to save ~4.3 GB duplicate W4A16 VRAM.
T4B_ENABLE="${MUSE_TURBO_SM120_W4A8_T4B:-0}"
T4B_LM_HEAD="${MUSE_TURBO_W4A8_INCLUDE_LM_HEAD:-0}"

echo "=== 6. Arm 2: blackwell-nvfp4 K=16 (muse-speed) on RTX 5090 (T4B=${T4B_ENABLE}) ==="
stop_server
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
SM120_NVFP4_MLP=1 SM120_NVFP4_MAX_M=64 \
MUSE_TURBO_FUSED_QKV_GATE=1 MUSE_TURBO_FUSED_DRAFT_KV=1 \
MUSE_TURBO_SM120_MLP_T4A=1 MUSE_TURBO_T4A_MAX_M=64 \
MUSE_TURBO_SM120_W4A8_T4B="${T4B_ENABLE}" MUSE_TURBO_W4A8_INCLUDE_LM_HEAD="${T4B_LM_HEAD}" \
MUSE_TURBO_SM120_W4A16_T4C=1 MUSE_TURBO_T4C_MAX_M=32 \
  python3 -m sglang.launch_server "${COMMON_ARGS[@]}" --fp4-gemm-backend flashinfer_cutedsl \
  > /root/server.log 2>&1 &
SPID=$!
wait_health "$SPID"
python3 "${REPO}/benchmarks/bench_hybrid_spec.py" \
  --port 8000 --gpu 0 --label rtx5090_k16 --panels A,B,L \
  --out "${OUT}/rtx5090_k16.json"
stop_server

echo "=== 7. Arm 3: blackwell-nvfp4 muse-turbo (V=32 Tree + K=512 Stage-0) on RTX 5090 (T4B=${T4B_ENABLE}) ==="
stop_server
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
SM120_NVFP4_MLP=1 SM120_NVFP4_MAX_M=64 \
MUSE_TURBO_FUSED_QKV_GATE=1 MUSE_TURBO_FUSED_DRAFT_KV=1 \
MUSE_TURBO_SM120_MLP_T4A=1 MUSE_TURBO_T4A_MAX_M=64 \
MUSE_TURBO_SM120_W4A8_T4B="${T4B_ENABLE}" MUSE_TURBO_W4A8_INCLUDE_LM_HEAD="${T4B_LM_HEAD}" \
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
