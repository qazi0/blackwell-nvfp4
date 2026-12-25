# SGLang container image with Blackwell Turbo SM120a AOT package, kernels, and overlays
FROM lmsysorg/sglang:dev-cu13-muse-glimmer-15@sha256:b3bf08e765265b5e5e49a33d1f04e3d335a04dc5b46076f66043c7ab0383e587

LABEL org.opencontainers.image.source="https://github.com/qazi0/blackwell-turbo" \
      org.opencontainers.image.description="Blackwell Turbo: SM120a CUDA/PTX kernels (NVFP4, FP8, INT8), Split-KV attention, and hybrid speculative SGLang image" \
      org.opencontainers.image.licenses="MITNC-1.0" \
      org.opencontainers.image.version="0.3.0"

ARG BLACKWELL_TURBO_CPU_ONLY=OFF
ARG BLACKWELL_TURBO_INCLUDE_PTX=OFF

COPY pyproject.toml CMakeLists.txt LICENSE README.md /opt/blackwell-turbo/
COPY cmake/ /opt/blackwell-turbo/cmake/
COPY csrc/ /opt/blackwell-turbo/csrc/
COPY python/ /opt/blackwell-turbo/python/
COPY sglang_overlays/python/ /opt/blackwell-turbo/sglang_overlays/python/
COPY scripts/install_overlays.sh /opt/blackwell-turbo/scripts/install_overlays.sh

RUN chmod +x /opt/blackwell-turbo/scripts/install_overlays.sh \
    && /opt/blackwell-turbo/scripts/install_overlays.sh /opt/blackwell-turbo \
    && python3 -m pip install --no-cache-dir --progress-bar off "scikit-build-core>=0.10" cmake ninja \
    && BLACKWELL_TURBO_CPU_ONLY="${BLACKWELL_TURBO_CPU_ONLY}" \
       BLACKWELL_TURBO_INCLUDE_PTX="${BLACKWELL_TURBO_INCLUDE_PTX}" \
       python3 -m pip install --no-cache-dir --no-build-isolation --no-deps --progress-bar off /opt/blackwell-turbo \
    && python3 -c "import blackwell_turbo; assert blackwell_turbo.is_native_available(), 'native _C missing'"

ENV CUDA_MODULE_LOADING=EAGER \
    SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
    SM120_NVFP4_MLP=1 \
    SM120_NVFP4_GEMM=1 \
    SM120_NVFP4_MAX_M=128 \
    SM120_NVFP4_WIDE_MAX_M=64 \
    BLACKWELL_TURBO_CUBLASLT_PREFILL=1 \
    BLACKWELL_TURBO_CUBLASLT_AUTOTUNE=1 \
    BLACKWELL_TURBO_A16_CUBLASLT_PREFILL=1 \
    BLACKWELL_TURBO_FUSED_PREFILL_NORM=1 \
    BLACKWELL_TURBO_INTERLAYER_NORM_FUSION=1 \
    BLACKWELL_TURBO_FP8_PREFILL=1 \
    BLACKWELL_TURBO_W4A8_MXF8=0 \
    BLACKWELL_TURBO_SPARSE_LAST_LAYER=1 \
    BLACKWELL_TURBO_SPEC_MODE=ze \
    BLACKWELL_TURBO_ZE_BETA=0.25 \
    BLACKWELL_TURBO_ADAPTIVE_K=0 \
    BLACKWELL_TURBO_ATTN_BRIDGE=1 \
    BLACKWELL_TURBO_DRAFT_PREFILL_TAIL_CAP=1 \
    SGLANG_OPT_DFLASH_AUX_OVERLAP=1 \
    SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH=1 \
    SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY=1 \
    MUSE_DFLASH_BLOCK_SIZE=16 \
    MUSE_TURBO_FUSED_QKV_GATE=1 \
    MUSE_TURBO_FUSED_DRAFT_KV=1 \
    MUSE_TURBO_SM120_MLP_T4A=1 \
    MUSE_TURBO_T4A_MAX_M=128 \
    MUSE_TURBO_SM120_W4A8_T4B=1 \
    MUSE_TURBO_W4A8_INCLUDE_LM_HEAD=1 \
    MUSE_TURBO_SM120_W4A16_T4C=1 \
    MUSE_TURBO_T4C_MAX_M=64
