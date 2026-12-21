"""SGLang `SpeculativeAlgorithm.register` plugin for `MUSE_HYBRID`.

Registers `--speculative-algorithm MUSE_HYBRID` via SGLang's official speculative
algorithm plugin registry (`sglang.srt.speculative.spec_info.SpeculativeAlgorithm.register`)
without editing `spec_info.py` or `dflash_worker_v2.py`.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_SPEC_REGISTERED = False


def register_hybrid_spec_algorithm() -> None:
    """Register `MUSE_HYBRID` as a first-class SGLang speculative algorithm plugin."""
    global _SPEC_REGISTERED
    if _SPEC_REGISTERED:
        return

    try:
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang.srt.speculative.spec_registry import CustomSpecAlgo
    except ImportError:
        logger.debug("[blackwell-nvfp4] SGLang spec_registry unavailable; skipping MUSE_HYBRID registration.")
        return

    class MuseHybridSpecAlgo(CustomSpecAlgo):
        """DFlash-family speculative algorithm with Stage-0 C++ suffix + V=32 GPU tree."""

        def is_dflash(self) -> bool:
            return True

        def is_dflash_family(self) -> bool:
            return True

        def has_draft_model(self) -> bool:
            return True

        def has_draft_kv(self) -> bool:
            return True

        def get_speculative_num_draft_tokens(self, server_args) -> int:
            base = int(getattr(server_args, "speculative_num_draft_tokens", 16) or 16)
            max_verify = int(os.environ.get("MUSE_TURBO_MAX_VERIFY_TOKENS", "512"))
            return max(base, max_verify)

    @SpeculativeAlgorithm.register(
        "MUSE_HYBRID",
        supports_overlap=True,
        spec_class=MuseHybridSpecAlgo,
    )
    def _muse_hybrid_worker_factory(server_args):
        os.environ.setdefault("MUSE_TURBO_HYBRID_SPEC", "1")
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        return DFlashWorkerV2

    _SPEC_REGISTERED = True
    logger.info("[blackwell-nvfp4] Registered SGLang speculative plugin algorithm: MUSE_HYBRID.")
