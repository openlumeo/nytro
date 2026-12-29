"""Low-import standalone CLI and API for trusted immutable Nytro bundles."""
from __future__ import annotations

import _frozen_importlib as _bootstrap
import _frozen_importlib_external as _external
import math
import os
import sys
import _thread

_STAGE = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
_CHECKER = os.path.join(_STAGE, "nytro-check")
_VERIFIERS = {
    False: os.path.join(_STAGE, "ready", "python", "nytro", "_bundle.py"),
    True: os.path.join(_STAGE, "lean", "min_bundle.py"),
}
_LAUNCHER_DIR = os.path.join(_STAGE, "launcher")
_LOCK = _thread.RLock()
_MODULES: dict[tuple[bool, bool], object] = {}
_NATIVE = None


def _regular_file(path: str) -> bool:
    return not os.path.islink(path) and os.path.isfile(path)


def _module(name: str, path: str):
    if not _regular_file(path):
        raise RuntimeError(f"trusted staged file is missing or a symlink: {path}")
    spec = _external.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create module spec for {path}")
    module = _bootstrap.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _verifier(lean: bool, native: bool):
    key = (lean, native)
    cached = _MODULES.get(key)
    if cached is not None:
        return cached
    with _LOCK:
        cached = _MODULES.get(key)
        if cached is None:
            name = "_nytro_staged_" + ("lean" if lean else "bundle")
            if native:
                name += "_native"
            cached = _module(name, _VERIFIERS[lean])
            cached._LOAD_LOCK = _LOCK
            if native:
                cached._run_checker = _native_launcher().run
            _MODULES[key] = cached
    return cached


def _native_launcher():
    global _NATIVE
    if _NATIVE is not None:
        return _NATIVE
    with _LOCK:
        if _NATIVE is not None:
            return _NATIVE
        names = [name for name in os.listdir(_LAUNCHER_DIR)
                 if name.startswith("_nytro_launch") and name.endswith(".so")]
        if len(names) != 1:
            raise RuntimeError("expected exactly one staged native launcher")
        _NATIVE = _module("_nytro_launch", os.path.join(_LAUNCHER_DIR, names[0]))
        if not callable(getattr(_NATIVE, "run", None)):
            _NATIVE = None
            raise RuntimeError("native launcher has no run function")
    return _NATIVE


def load_verified_bundle(bundle_path: str | os.PathLike[str], *, timeout: float = 2.0,
                         native: bool = False, lean: bool = False):
    """Verify and load one trusted immutable bundle with the staged checker.

    Trust the publisher, staged checker and extension. Keep their paths
    immutable through loading because native initialization can run before
    its embedded manifest comparison. Lean mode has no fallback.
    """
    if (type(timeout) not in (int, float) or not math.isfinite(timeout)
            or not 0 < timeout <= 2147483):
        raise ValueError("timeout must be positive and fit poll's millisecond range")
    if type(native) is not bool or type(lean) is not bool:
        raise TypeError("native and lean must be bool values")
    if sys.platform != "linux" or sys.version_info[:2] < (3, 14):
        raise RuntimeError("requires Linux CPython 3.14+")
    if not _regular_file(_CHECKER):
        raise RuntimeError("staged checker is missing or a symlink")
    verifier = _verifier(lean, native)
    return verifier._load(os.path.realpath(_CHECKER), os.path.abspath(os.fspath(bundle_path)),
                          float(timeout))


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if len(argv) == 1 and argv[0] in ("-h", "--help"):
        print("usage: nytro_client.py [--native] [--lean] [--timeout SEC] BUNDLE")
        print("Reverify and load a trusted immutable bundle on Linux CPython 3.14+.")
        return 0
    native = lean = False
    timeout = 2.0
    bundle = None
    i = 0
    try:
        while i < len(argv):
            arg = argv[i]
            if arg == "--native":
                if native:
                    raise ValueError("duplicate --native")
                native = True
            elif arg == "--lean":
                if lean:
                    raise ValueError("duplicate --lean")
                lean = True
            elif arg == "--timeout":
                i += 1
                if i == len(argv):
                    raise ValueError("--timeout requires seconds")
                timeout = float(argv[i])
            elif arg.startswith("--timeout="):
                timeout = float(arg[10:])
            elif arg.startswith("-"):
                raise ValueError(f"unknown option: {arg}")
            elif bundle is None:
                bundle = arg
            else:
                raise ValueError("only one bundle path is accepted")
            i += 1
        if bundle is None:
            raise ValueError("bundle path is required")
        module = load_verified_bundle(bundle, timeout=timeout, native=native, lean=lean)
        print(module.__nytro_manifest__())
        return 0
    except Exception as exc:
        print(f"bundle rejected: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
