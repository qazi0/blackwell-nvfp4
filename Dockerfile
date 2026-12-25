# SGLang container image with blackwell-nvfp4 SM120a AOT package, kernels, and overlays
FROM lmsysorg/sglang:dev-cu13-muse-glimmer-15@sha256:b3bf08e765265b5e5e49a33d1f04e3d335a04dc5b46076f66043c7ab0383e587

LABEL org.opencontainers.image.source="https://github.com/qazi0/blackwell-nvfp4" \
      org.opencontainers.image.description="SM120a Blackwell dense NVFP4 PTX kernels, Split-KV FlashAttention, and hybrid speculative SGLang image" \
      org.opencontainers.image.licenses="MITNC-1.0" \
      org.opencontainers.image.version="0.3.0"

ARG BLACKWELL_NVFP4_CPU_ONLY=OFF
ARG BLACKWELL_NVFP4_INCLUDE_PTX=OFF

COPY pyproject.toml CMakeLists.txt LICENSE README.md /opt/blackwell-nvfp4/
COPY cmake/ /opt/blackwell-nvfp4/cmake/
COPY csrc/ /opt/blackwell-nvfp4/csrc/
COPY python/ /opt/blackwell-nvfp4/python/
COPY sglang_overlays/python/ /opt/blackwell-nvfp4/sglang_overlays/python/
COPY scripts/install_overlays.sh /opt/blackwell-nvfp4/scripts/install_overlays.sh

RUN chmod +x /opt/blackwell-nvfp4/scripts/install_overlays.sh \
    && /opt/blackwell-nvfp4/scripts/install_overlays.sh /opt/blackwell-nvfp4 \
    && python3 -m pip install --no-cache-dir --progress-bar off "scikit-build-core>=0.10" cmake ninja \
    && BLACKWELL_NVFP4_CPU_ONLY="${BLACKWELL_NVFP4_CPU_ONLY}" \
       BLACKWELL_NVFP4_INCLUDE_PTX="${BLACKWELL_NVFP4_INCLUDE_PTX}" \
       python3 -m pip install --no-cache-dir --no-build-isolation --no-deps --progress-bar off /opt/blackwell-nvfp4 \
    && python3 -c "import blackwell_nvfp4; assert blackwell_nvfp4.is_native_available(), 'native _C missing'"

ENV CUDA_MODULE_LOADING=EAGER \
    SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
    SM120_NVFP4_MLP=1 \
    SM120_NVFP4_GEMM=1 \
    SM120_NVFP4_MAX_M=128 \
    SM120_NVFP4_WIDE_MAX_M=64 \
    BLACKWELL_NVFP4_CUBLASLT_PREFILL=1 \
    BLACKWELL_NVFP4_CUBLASLT_AUTOTUNE=1 \
    BLACKWELL_NVFP4_A16_CUBLASLT_PREFILL=1 \
    BLACKWELL_NVFP4_FUSED_PREFILL_NORM=1 \
    BLACKWELL_NVFP4_INTERLAYER_NORM_FUSION=1 \
    BLACKWELL_NVFP4_FP8_PREFILL=1 \
    BLACKWELL_NVFP4_W4A8_MXF8=0 \
    BLACKWELL_NVFP4_SPARSE_LAST_LAYER=1 \
    BLACKWELL_NVFP4_SPEC_MODE=ze \
    BLACKWELL_NVFP4_ZE_BETA=0.25 \
    BLACKWELL_NVFP4_ADAPTIVE_K=0 \
    BLACKWELL_NVFP4_ATTN_BRIDGE=1 \
    BLACKWELL_NVFP4_DRAFT_PREFILL_TAIL_CAP=1 \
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
