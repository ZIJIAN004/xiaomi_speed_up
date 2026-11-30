"""Only placed on server PYTHONPATH by the benchmark launcher."""
import os
import sys

# Preserve any environment-provided sitecustomize instead of silently replacing it.
import importlib.machinery
import importlib.util

_here = os.path.dirname(os.path.abspath(__file__))
_paths = [p for p in sys.path if os.path.abspath(p or os.curdir) != _here]
_spec = importlib.machinery.PathFinder.find_spec("sitecustomize", _paths)
if _spec and _spec.loader:
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)

# Opt-in vLLM overlay (vllm_patches/gdn_static_capture): only when VLLM_GDN_STATIC_CAPTURE=1.
if os.environ.get("VLLM_GDN_STATIC_CAPTURE") == "1":
    try:
        _repo = os.path.dirname(os.path.dirname(os.path.dirname(_here)))
        if _repo not in sys.path:
            sys.path.append(_repo)
        from vllm_patches.gdn_static_capture.overlay import install as _install_gdn_overlay
        _install_gdn_overlay()
    except Exception as exc:
        print("GDN STATIC CAPTURE OVERLAY FAILED, stock vLLM is used: " + repr(exc), file=sys.stderr)

if os.environ.get("VLLM_BENCHMARK_PROCESSOR_DIR") or os.environ.get("VLLM_BENCHMARK_STARTUP_DIR"):
    try:
        from baseline.harness.server_processor import install
        install()
    except Exception as exc:
        print("BENCHMARK PROCESSOR BOOTSTRAP FAILED: " + repr(exc), file=sys.stderr)
