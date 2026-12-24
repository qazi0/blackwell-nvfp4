"""vLLM `vllm.general_plugins` entry point for `blackwell-nvfp4`.

Discovered automatically across all vLLM worker processes via
`[project.entry-points."vllm.general_plugins"]`. Idempotent across repeated
calls as required by `vllm/plugins/__init__.py`.
"""

from __future__ import annotations

import logging
import os


def _get_vllm_logger(name: str):
    try:
        from vllm.logger import init_logger

        return init_logger(name)
    except Exception:
        return logging.getLogger(name)


logger = _get_vllm_logger("vllm.plugins.blackwell_nvfp4")

_REGISTERED = False
_MLP_FUSION_REGISTERED = False


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _mark_frontend_neutral() -> None:
    """Declare blackwell-nvfp4 frontend-neutral so vLLM keeps the vllm-rs Rust frontend."""
    try:
        import vllm.entrypoints.launchers.frontend_selection as fs

        neutral = getattr(fs, "_FRONTEND_NEUTRAL_GENERAL_PLUGINS", None)
        if isinstance(neutral, frozenset):
            entry = ("blackwell-nvfp4", "blackwell_nvfp4")
            if entry not in neutral:
                fs._FRONTEND_NEUTRAL_GENERAL_PLUGINS = neutral | frozenset({entry})
    except Exception:
        pass


def _build_inductor_mlp_fusion_pass(config):
    """Wrap `BlackwellNvFp4MlpFusionPass` in a vLLM V1 `VllmInductorPass`-compatible adapter."""
    from .mlp_fusion_pass import BlackwellNvFp4MlpFusionPass

    inner = BlackwellNvFp4MlpFusionPass()

    try:
        from vllm.compilation.passes.vllm_inductor_pass import VllmInductorPass
    except Exception:
        VllmInductorPass = None  # type: ignore[assignment]

    if VllmInductorPass is not None:
        class _BlackwellVllmInductorMlpFusionPass(VllmInductorPass):  # type: ignore[misc,valid-type]
            def __init__(self, vllm_config):
                super().__init__(vllm_config)
                self._inner = inner

            def __call__(self, graph):
                self._inner(graph)

            def is_applicable_for_range(self, compile_range) -> bool:
                return True

            @classmethod
            def uuid(cls) -> str:
                return "blackwell_nvfp4.mlp_fusion_pass.v0_3"

        try:
            return _BlackwellVllmInductorMlpFusionPass(config)
        except Exception:
            pass

    class _FallbackVllmInductorMlpFusionPass:
        def __init__(self, vllm_config):
            self.vllm_config = vllm_config
            self.pass_name = "blackwell_nvfp4_mlp_fusion"
            self.dump_size = None
            self._inner = inner

        def __call__(self, graph):
            self._inner(graph)

        def is_applicable_for_range(self, compile_range) -> bool:
            return True

        @classmethod
        def uuid(cls) -> str:
            return "blackwell_nvfp4.mlp_fusion_pass.v0_3"

    return _FallbackVllmInductorMlpFusionPass(config)


def register_vllm_mlp_fusion_pass() -> bool:
    """Attach `BlackwellNvFp4MlpFusionPass` to vLLM's `PostGradPassManager` (fail-open)."""
    global _MLP_FUSION_REGISTERED
    if _MLP_FUSION_REGISTERED:
        return True
    if not (_env_flag("BLACKWELL_NVFP4_VLLM_MLP_FUSION", "1") and _env_flag("BLACKWELL_NVFP4_MLP", "1")):
        return False
    try:
        from vllm.compilation import pass_manager as pm_mod
    except Exception as exc:
        logger.debug("[blackwell-nvfp4] vLLM compilation pass_manager unavailable: %s", exc)
        return False

    pm_cls = getattr(pm_mod, "PostGradPassManager", None)
    orig_configure = getattr(pm_cls, "configure", None) if pm_cls is not None else None
    if pm_cls is None or orig_configure is None:
        logger.debug("[blackwell-nvfp4] PostGradPassManager.configure not found; skipping FX pass hook.")
        return False
    if getattr(orig_configure, "_bw_mlp_fusion_wrapped", False):
        _MLP_FUSION_REGISTERED = True
        return True

    def _wrapped_configure(self, config, *args, **kwargs):
        res = orig_configure(self, config, *args, **kwargs)
        try:
            passes = getattr(self, "passes", None)
            if isinstance(passes, list):
                already = any(
                    getattr(p, "uuid", lambda: "")() == "blackwell_nvfp4.mlp_fusion_pass.v0_3"
                    for p in passes
                )
                if not already:
                    passes.append(_build_inductor_mlp_fusion_pass(config))
        except Exception as exc:
            logger.debug("[blackwell-nvfp4] Skipped attaching BlackwellNvFp4MlpFusionPass: %s", exc)
        return res

    _wrapped_configure._bw_mlp_fusion_wrapped = True  # type: ignore[attr-defined]
    pm_cls.configure = _wrapped_configure
    _MLP_FUSION_REGISTERED = True
    logger.info("[blackwell-nvfp4] Hooked vLLM PostGradPassManager for BlackwellNvFp4MlpFusionPass.")
    return True


def register() -> None:
    """Register blackwell-nvfp4 quantization config, kernels, FX fusion, and speculators in vLLM."""
    global _REGISTERED
    if _REGISTERED:
        return

    # blackwell-nvfp4 only hooks CUDA linear kernels and never registers HTTP routes.
    _mark_frontend_neutral()

    if not _env_flag("BLACKWELL_NVFP4_ENABLE", "1"):
        logger.info("[blackwell-nvfp4] vLLM plugin disabled via BLACKWELL_NVFP4_ENABLE=0.")
        return

    import blackwell_nvfp4

    if not blackwell_nvfp4.has_cuda_kernels():
        logger.debug("[blackwell-nvfp4] Native SM120a CUDA kernels unavailable; skipping vLLM hooks.")
        return

    # Defer SM120 capability checks to kernel.is_supported() so load_general_plugins()
    # in the parent vLLM process never initializes CUDA before worker fork/spawn.
    from .quant_config import register_blackwell_quant_config
    from .linear_kernel import register_sm120_linear_kernels
    from .suffix_proposer import register_vllm_suffix_proposer
    from .mtp_hybrid_proposer import register_vllm_mtp_hybrid_proposer

    register_blackwell_quant_config()
    if _env_flag("BLACKWELL_NVFP4_VLLM_AUTO_KERNEL", "1"):
        register_sm120_linear_kernels()
    if _env_flag("BLACKWELL_NVFP4_VLLM_MLP_FUSION", "1") and _env_flag("BLACKWELL_NVFP4_MLP", "1"):
        try:
            register_vllm_mlp_fusion_pass()
        except Exception as exc:
            logger.debug("[blackwell-nvfp4] vLLM MLP fusion pass registration skipped: %s", exc)
    if _env_flag("BLACKWELL_NVFP4_VLLM_SUFFIX", "1"):
        try:
            register_vllm_suffix_proposer()
        except Exception as exc:
            logger.debug("[blackwell-nvfp4] vLLM suffix proposer registration skipped: %s", exc)
    if _env_flag("BLACKWELL_NVFP4_VLLM_MTP_HYBRID", "1"):
        try:
            register_vllm_mtp_hybrid_proposer()
        except Exception as exc:
            logger.debug("[blackwell-nvfp4] vLLM MTP hybrid registration skipped: %s", exc)

    _REGISTERED = True
    logger.info("[blackwell-nvfp4] Registered vLLM SM120a general plugin.")
