"""Load the patched vLLM modules of this directory in place of the installed ones.

Switch: VLLM_GDN_STATIC_CAPTURE=1 turns it on for the process (and every process it spawns, which
inherits the variable); anything else leaves vLLM untouched. The installed vLLM is never modified.

install() runs from baseline/harness/server_bootstrap/sitecustomize.py, before vLLM is imported. It
refuses (prints why, changes nothing) unless the installed vLLM is the version in MANIFEST.json and every
original file still has the recorded sha256, so a vLLM upgrade can never pick up a stale patch.
"""
import hashlib
import importlib.abc
import importlib.metadata
import importlib.util
import json
import os
import sys

ENV = "VLLM_GDN_STATIC_CAPTURE"
_HERE = os.path.dirname(os.path.abspath(__file__))
_TAG = "[gdn_static_capture]"


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, modules):
        self.modules = modules  # module name -> patched file path

    def find_spec(self, fullname, path=None, target=None):
        file = self.modules.get(fullname)
        if file is None:
            return None
        return importlib.util.spec_from_file_location(fullname, file)


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _refuse(reason):
    sys.stderr.write("%s NOT enabled, stock vLLM is used: %s\n" % (_TAG, reason))
    return False


def install():
    if os.environ.get(ENV) != "1":
        return False
    if any(isinstance(f, _Finder) for f in sys.meta_path):
        return True
    with open(os.path.join(_HERE, "MANIFEST.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return _refuse("vllm is not installed")
    if version != manifest["vllm_version"]:
        return _refuse("installed vllm %s, patch is for %s" % (version, manifest["vllm_version"]))
    already = [m for m in manifest["modules"] if m in sys.modules]
    if already:
        return _refuse("already imported before install(): %s" % ", ".join(already))
    spec = importlib.util.find_spec("vllm")  # top-level only: does not import vllm
    site_vllm = os.path.dirname(os.path.dirname(spec.origin))
    modules = {}
    for name, entry in manifest["modules"].items():
        original = os.path.join(site_vllm, entry["path"])
        if not os.path.isfile(original) or _sha256(original) != entry["orig_sha256"]:
            return _refuse("installed %s differs from the file the patch was made against" % entry["path"])
        modules[name] = os.path.join(_HERE, "files", entry["path"])
    sys.meta_path.insert(0, _Finder(modules))
    # The static GDN core is captured only inside breakable CUDA graphs. An explicit setting wins.
    os.environ.setdefault("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
    sys.stderr.write("%s enabled in pid %d: %d vLLM modules overlaid, VLLM_USE_BREAKABLE_CUDAGRAPH=%s\n"
                     % (_TAG, os.getpid(), len(modules), os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"]))
    return True
