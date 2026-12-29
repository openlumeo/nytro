"""Cross-platform verifier and loader for immutable, publisher-trusted Nytro bundles.

Uses a low-overhead `posix_spawn` + `pidfd_open` + `POSIX_SPAWN_CLOSEFROM` fast path
on Linux Python 3.13+ (when `SIGCHLD` is `SIG_DFL`), and a bounded-output portable
`subprocess.Popen` fallback on macOS, Windows, Linux Python 3.9-3.12, or when a
custom `SIGCHLD` handler is installed.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import select
import signal
import subprocess
import sys
import threading
import time

_POSIX_ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}
_SO_SUFFIX = ".pyd" if os.name == "nt" else ".abi3.so"
_SUFFIXES = {"so": _SO_SUFFIX, "pyvir": ".pyvir", "pyrcert": ".pyrcert", "smt2": ".smt2"}
_VALID_BACKENDS = frozenset({"c11", "rust", "metal", "cuda", "rocm"})
_MAX_OUTPUT_BYTES = 4096
_LOAD_LOCK = threading.RLock()


def _has_linux_pidfd() -> bool:
    return (
        sys.platform == "linux"
        and hasattr(os, "POSIX_SPAWN_CLOSEFROM")
        and hasattr(os, "pidfd_open")
        and hasattr(signal, "pidfd_send_signal")
    )


def _checker_env() -> dict[str, str]:
    if os.name != "nt":
        return _POSIX_ENV
    env = {}
    for key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "PATH"):
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    return env


def _identifier(value: object) -> bool:
    return isinstance(value, str) and value.isascii() and value.isidentifier()


def _run_checker_linux_pidfd(checker: str, bundle_path: str, timeout: float) -> bytes:
    """Fast path on Linux Python 3.13+: accept one small merged response from a freshly reaped child."""
    deadline = time.monotonic() + timeout
    pid = pidfd = None
    reader, writer = os.pipe()
    try:
        try:
            os.set_blocking(reader, False)
            pid = os.posix_spawn(
                checker,
                [checker, "--bundle", bundle_path],
                _POSIX_ENV,
                file_actions=[
                    (os.POSIX_SPAWN_CLOSE, reader),
                    (os.POSIX_SPAWN_DUP2, writer, 1),
                    (os.POSIX_SPAWN_DUP2, writer, 2),
                    (os.POSIX_SPAWN_CLOSEFROM, 3),
                ],
            )
        finally:
            os.close(writer)
        pidfd = os.pidfd_open(pid, 0)
        poller = select.poll()
        poller.register(pidfd, select.POLLIN)
        # A valid line fits in one Linux pipe page. A flooding child that
        # blocks on write is killed at the same deadline as a hung checker.
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not poller.poll(math.ceil(remaining * 1000)):
            raise TimeoutError("nytro-check timed out")
        if time.monotonic() > deadline:
            raise TimeoutError("nytro-check timed out")
        try:
            reaped, status = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pid = None  # another waiter already consumed the exit status
            raise
        if reaped != pid:
            raise RuntimeError("unexpected pidfd readiness")
        pid = None
        if status != 0:
            raise RuntimeError(f"nytro-check failed with wait status {status}")
        output = os.read(reader, _MAX_OUTPUT_BYTES + 1)
        if len(output) > _MAX_OUTPUT_BYTES or os.read(reader, 1):
            raise ValueError("oversized nytro-check response")
        return output
    finally:
        try:
            if pid is not None:
                try:
                    if pidfd is None:
                        # No pidfd was acquired. Only signal an unreaped
                        # direct child, under the exclusive waiter contract.
                        if os.waitpid(pid, os.WNOHANG)[0] == 0:
                            os.kill(pid, signal.SIGKILL)
                        else:
                            pid = None
                    else:
                        signal.pidfd_send_signal(pidfd, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                finally:
                    if pid is not None:
                        os.waitpid(pid, 0)
        finally:
            os.close(reader)
            if pidfd is not None:
                os.close(pidfd)


def _run_checker_subprocess(checker: str, bundle_path: str, timeout: float) -> bytes:
    """Portable bounded-output checker runner for macOS, Windows, and older Python."""
    proc = subprocess.Popen(
        [checker, "--bundle", bundle_path],
        env=_checker_env(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        close_fds=(os.name != "nt"),
    )
    timed_out = threading.Event()

    def _on_timeout() -> None:
        timed_out.set()
        try:
            proc.kill()
        except OSError:
            pass

    timer = threading.Timer(timeout, _on_timeout)
    timer.daemon = True
    timer.start()
    try:
        assert proc.stdout is not None
        chunks: list[bytes] = []
        total = 0
        while total <= _MAX_OUTPUT_BYTES:
            chunk = proc.stdout.read(_MAX_OUTPUT_BYTES + 1 - total)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > _MAX_OUTPUT_BYTES:
            try:
                proc.kill()
            except OSError:
                pass
            proc.wait()
            raise ValueError("oversized nytro-check response")
        rc = proc.wait()
        if timed_out.is_set():
            raise TimeoutError("nytro-check timed out")
        if rc != 0:
            raise RuntimeError(f"nytro-check failed with exit code {rc}")
        return b"".join(chunks)
    finally:
        timer.cancel()
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait()
            except OSError:
                pass


def _run_checker(checker: str, bundle_path: str, timeout: float) -> bytes:
    """Run `nytro-check --bundle`, using Linux pidfd fast path when available."""
    if _has_linux_pidfd() and signal.getsignal(signal.SIGCHLD) == signal.SIG_DFL:
        return _run_checker_linux_pidfd(checker, bundle_path, timeout)
    return _run_checker_subprocess(checker, bundle_path, timeout)


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate bundle field")
    return fields


def _metadata(path: str) -> dict[str, object]:
    with open(path, "rb") as stream:
        raw = stream.read(65537).decode("ascii")
    if len(raw) > 65536 or "\\" in raw:
        raise ValueError("oversized or escaped bundle metadata")
    fields = json.loads(raw, object_pairs_hook=_unique_fields)
    keys = {"module", "schema", "so_bytes", "obligations_verified"}
    for kind in _SUFFIXES:
        keys.update((kind + "_filename", kind + "_sha256"))
    if type(fields) is not dict or fields.keys() != keys:
        raise ValueError("unexpected bundle fields")
    name = fields["module"]
    if fields["schema"] != "nytro.pep740.bundle.v1" or not _identifier(name):
        raise ValueError("unsupported bundle schema or module")
    for key in ("so_bytes", "obligations_verified"):
        if type(fields[key]) is not int or fields[key] < 0:
            raise ValueError(f"invalid {key}")
    for kind, suffix in _SUFFIXES.items():
        if fields[kind + "_filename"] != name + suffix:
            raise ValueError(f"invalid {kind} filename")
        digest = fields[kind + "_sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or digest.strip("0123456789abcdef")
        ):
            raise ValueError(f"invalid {kind} digest")
    # The stock checker searches for literal key/value substrings. Restrict
    # input to a flat, escape-free document with matching literal spellings.
    for key, value in fields.items():
        if isinstance(value, str) and raw.count(f'"{key}": "{value}"') != 1:
            raise ValueError(f"noncanonical bundle field {key}")
    return fields


def _load(checker: str, path: str | os.PathLike[str], timeout: float):
    path_str = os.path.abspath(os.fspath(path))
    if os.path.islink(path_str) or not os.path.isfile(path_str):
        raise ValueError("expected a regular bundle file")
    fields = _metadata(path_str)
    directory = os.path.dirname(path_str)
    name = fields["module"]
    assert isinstance(name, str)
    paths: dict[str, str] = {}
    for kind in ("so", "pyvir", "pyrcert"):
        fname = fields[kind + "_filename"]
        assert isinstance(fname, str)
        artifact = os.path.join(directory, fname)
        if os.path.islink(artifact) or not os.path.isfile(artifact):
            raise ValueError(f"expected regular artifact {artifact}")
        paths[kind] = artifact
    if os.path.getsize(paths["so"]) != fields["so_bytes"]:
        raise ValueError("binary size mismatch")
    if os.path.getsize(paths["pyrcert"]) > 16 * 1024 * 1024:
        raise ValueError("certificate exceeds 16 MiB")
    functions: list[str] = []
    with open(paths["pyrcert"], encoding="utf-8") as cert:
        for line in cert:
            if line.startswith("FUNC "):
                parts = line.split()
                if len(parts) != 4 or not _identifier(parts[1]):
                    raise ValueError("invalid certificate function")
                functions.append(parts[1])
    if not functions:
        raise ValueError("invalid certificate function list")

    output = _run_checker(os.path.abspath(checker), path_str, timeout)
    so = fields["so_sha256"]
    vir = fields["pyvir_sha256"]
    assert isinstance(so, str) and isinstance(vir, str)
    expected = (
        f"BUNDLE VERIFIED OK: module=`{name}` funcs={len(functions)} "
        f"obligations={fields['obligations_verified']} completeness_audited=true "
        f"witnesses_bound=true so_sha256={so[:12]}..{so[-12:]} "
        f"pyvir_sha256={vir[:12]}..{vir[-12:]} "
    ).encode("ascii")
    duration = output[len(expected) + 1 : -5]
    if (
        not output.startswith(expected + b"(")
        or not output.endswith(b" us)\n")
        or not duration.isdigit()
        or len(duration) > 20
        or int(duration) >= 2**64
    ):
        raise ValueError("unexpected nytro-check evidence")

    # CPython may publish a single-phase extension during module_from_spec.
    # Isolate that temporary entry from the application's top-level imports.
    key = f"nytro._bundle.{name}"
    spec = importlib.util.spec_from_file_location(key, paths["so"])
    if spec is None or spec.loader is None:
        raise ImportError("cannot create extension spec")
    with _LOAD_LOCK:
        if key in sys.modules:
            raise ImportError("private extension name already in use")
        try:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        finally:
            sys.modules.pop(key, None)

    manifest = module.__nytro_manifest__()
    expected_manifest = {
        "module": name,
        "pyvir_sha256": vir,
        "cert_file": fields["pyrcert_filename"],
        "functions": ",".join(functions),
    }
    if (
        module.__file__ != paths["so"]
        or not isinstance(manifest, dict)
        or any(manifest.get(k) != v for k, v in expected_manifest.items())
        or manifest.get("backend") not in _VALID_BACKENDS
    ):
        raise ValueError("extension path or manifest mismatch")
    return module
