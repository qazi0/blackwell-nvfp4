# blackwell-nvfp4: Ready-to-serve Blackwell SM120a (RTX PRO 6000 & RTX 5090) dense NVFP4 SGLang image
FROM lmsysorg/sglang:dev-cu13-muse-glimmer-15@sha256:b3bf08e765265b5e5e49a33d1f04e3d335a04dc5b46076f66043c7ab0383e587

COPY csrc/ /opt/blackwell-nvfp4/csrc/
COPY sglang_overlays/python/ /opt/blackwell-nvfp4/sglang_overlays/python/
COPY scripts/install_overlays.sh /opt/blackwell-nvfp4/scripts/install_overlays.sh

RUN chmod +x /opt/blackwell-nvfp4/scripts/install_overlays.sh \
    && /opt/blackwell-nvfp4/scripts/install_overlays.sh /opt/blackwell-nvfp4

ENV SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
    SM120_NVFP4_MLP=1 \
    SM120_NVFP4_GEMM=1 \
    SM120_NVFP4_MAX_M=64 \
    MUSE_TURBO_FUSED_QKV_GATE=1 \
    MUSE_TURBO_FUSED_DRAFT_KV=1 \
    MUSE_TURBO_SM120_MLP_T4A=1 \
    MUSE_TURBO_T4A_MAX_M=64 \
    MUSE_TURBO_SM120_W4A8_T4B=1 \
    MUSE_TURBO_W4A8_INCLUDE_LM_HEAD=1 \
    MUSE_TURBO_SM120_W4A16_T4C=1 \
    MUSE_TURBO_T4C_MAX_M=32
