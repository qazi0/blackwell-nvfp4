"""Command-line diagnostics for `blackwell-turbo`."""

from __future__ import annotations

import argparse
import json
import sys


def _cmd_check() -> int:
    import blackwell_turbo

    info = {
        "version": blackwell_turbo.__version__,
        "native_loaded": blackwell_turbo.is_native_available(),
        "has_cuda_kernels": blackwell_turbo.has_cuda_kernels(),
        "torch_version": None,
        "cuda_available": False,
        "devices": [],
        "ops": [],
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                info["devices"].append(
                    {
                        "index": i,
                        "name": props.name,
                        "cc": f"{props.major}.{props.minor}",
                        "sm_count": props.multi_processor_count,
                        "vram_gib": round(props.total_memory / (1024**3), 2),
                        "sm120": props.major == 12,
                    }
                )
        try:
            schemas = torch._C._jit_get_all_schemas()
            info["ops"] = sorted(
                {
                    s.name.split("::", 1)[1]
                    for s in schemas
                    if s.name.startswith("blackwell_turbo::")
                }
            )
        except Exception:
            ns = getattr(torch.ops, "blackwell_turbo", None)
            if ns is not None:
                info["ops"] = sorted(
                    name for name in dir(ns) if not name.startswith("_") and name != "name"
                )
    except ImportError:
        pass

    print(json.dumps(info, indent=2))
    return 0


def _cmd_doctor() -> int:
    import blackwell_turbo

    ok = True
    print(f"blackwell-turbo {blackwell_turbo.__version__}")
    print(f"  Native _C loaded : {blackwell_turbo.is_native_available()}")
    print(f"  SM120a CUDA ops  : {blackwell_turbo.has_cuda_kernels()}")
    if not blackwell_turbo.is_native_available():
        print(f"  Load error       : {blackwell_turbo._NATIVE_LOAD_ERROR}")
        ok = False
    try:
        import torch

        print(f"  PyTorch          : {torch.__version__} (CUDA {torch.version.cuda})")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                tag = "SUPPORTED (sm_120a)" if props.major == 12 else "UNSUPPORTED (needs sm_120a)"
                print(
                    f"  GPU {i}            : {props.name} | cc={props.major}.{props.minor} "
                    f"| SMs={props.multi_processor_count} | {tag}"
                )
        else:
            print("  GPU              : No CUDA device detected (CPU-only mode)")
    except ImportError:
        print("  PyTorch          : NOT INSTALLED")
        ok = False

    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="blackwell-turbo",
        description="Diagnostics and utilities for blackwell-turbo SM120a kernels.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="Print JSON summary of native ops and GPU capabilities.")
    sub.add_parser("doctor", help="Run human-readable environment and SM120a readiness checks.")

    args = parser.parse_args(argv)
    if args.cmd == "check":
        return _cmd_check()
    if args.cmd == "doctor":
        return _cmd_doctor()
    return 1


if __name__ == "__main__":
    sys.exit(main())
