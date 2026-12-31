"""Out-of-tree backends and stdlib packs, discovered through Python entry points (`nytro.plugins`).

A package registers a `BackendPlugin` in the `nytro.backends` group or a `StdlibPack` in
`nytro.stdlib_packs`:

    [project.entry-points."nytro.backends"]
    tileir = "nytro_tileir:BACKEND"

Every kernel a plugin supplies is checked by core Nytro before it is returned:

  - `nytro-check` replays the certificate against the canonical PyVIR.
  - The PyVIR hash, the certificate and the binary's own manifest must all match the expected hash.
    A pack declares that hash up front. A backend never supplies one: core verifies the source itself.
  - PTX text found in the binary must pass the checker's zero-`.local` audit. There is no opt-out, so a
    kernel that declares a `LocalArray` cannot ship as CUDA PTX through a plugin.

Duplicate names, built-in names and malformed descriptors are rejected.

What this does not cover: importing a plugin runs its Python code with full privileges, and a binary can
misreport its manifest or hide PTX in a compressed blob. Nytro checks proofs, not publishers, so install
only packages you trust. Nothing is imported until you load a plugin by name.
"""

from __future__ import annotations

from dataclasses import dataclass
import hmac
import importlib.machinery
import importlib.metadata
import importlib.util
import os
import re
import subprocess
import tempfile
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional

import nytro

__all__ = [
    "BACKEND_GROUP",
    "PACK_GROUP",
    "PLUGIN_API_VERSION",
    "BackendPlugin",
    "CompileRequest",
    "LoadedBackend",
    "LoadedPack",
    "PackKernel",
    "PluginError",
    "PluginInfo",
    "StdlibPack",
    "list_plugins",
    "load_backend_plugin",
    "load_stdlib_pack",
]

BACKEND_GROUP = "nytro.backends"
PACK_GROUP = "nytro.stdlib_packs"
PLUGIN_API_VERSION = 1

_NAME = re.compile(r"[a-z][a-z0-9_-]{0,63}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_BUILTIN_BACKENDS = frozenset(
    "auto c c11 cpu rust rs metal gpu mps cuda ptx nvptx rocm hip amd".split()
)


class PluginError(nytro.VerificationError):
    """A plugin was rejected. `code` says why."""

    def __init__(self, message: str, code: str = "PLUGIN_REJECTED") -> None:
        super().__init__(message, code=code)


@dataclass(frozen=True)
class CompileRequest:
    """What a backend's `compile` hook receives. The PyVIR has already been verified by core Nytro."""

    function: str
    pyvir: str
    pyvir_sha256: str
    out_dir: str


@dataclass(frozen=True)
class BackendPlugin:
    """Descriptor of an external backend.

    `compile(request)` returns the path of the binary it wrote under `request.out_dir`. `load(path)`
    returns an object with `__nytro_manifest__()` and the kernel as an attribute; without it the binary
    is imported as a Python extension module. The manifest's `backend` must equal `name`.
    """

    name: str
    compile: Callable[[CompileRequest], Any]
    load: Optional[Callable[[str], Any]] = None
    api_version: int = PLUGIN_API_VERSION


@dataclass(frozen=True)
class PackKernel:
    """One pack kernel: its expected PyVIR hash and exactly one way to obtain it.

    `factory` returns a function compiled by `@nytro.verified`; `bundle` is the path of a
    `.nytro-bundle.json` for `nytro.load_verified_bundle`.
    """

    pyvir_sha256: str
    factory: Optional[Callable[[], Any]] = None
    bundle: Optional[str] = None


@dataclass(frozen=True)
class StdlibPack:
    """Descriptor of an external stdlib pack. `kernels` maps each kernel's function name to a `PackKernel`."""

    name: str
    kernels: Mapping[str, PackKernel]
    api_version: int = PLUGIN_API_VERSION


@dataclass(frozen=True)
class PluginInfo:
    name: str
    group: str
    value: str
    distribution: str
    error: Optional[str] = None


# --------------------------------------------------------------------------- discovery


def _entry_points(group: str) -> List[Any]:
    eps = importlib.metadata.entry_points()
    if hasattr(eps, "select"):
        return list(eps.select(group=group))
    return list(eps.get(group, ()))  # Python 3.9


def _discover(group: str) -> List[Any]:
    """`(PluginInfo, entry point)` pairs; a rejected registration carries its reason in `error`."""
    seen: Dict[Any, Any] = {}
    for ep in _entry_points(group):
        dist = getattr(getattr(ep, "dist", None), "name", None) or ""
        # The same distribution found twice on sys.path is one registration, not a conflict.
        seen.setdefault((ep.name, ep.value, dist), ep)
    names = [key[0].lower().replace("-", "_") for key in seen]
    found = []
    for (name, value, dist), ep in seen.items():
        error = None
        if not _NAME.match(name):
            error = "malformed name (expected [a-z][a-z0-9_-]*)"
        elif group == BACKEND_GROUP and name in _BUILTIN_BACKENDS:
            error = "name is reserved for a built-in backend"
        elif names.count(name.replace("-", "_")) > 1:
            error = "duplicate name registered by more than one entry point"
        found.append((PluginInfo(name, group, value, dist, error), ep))
    return sorted(found, key=lambda pair: (pair[0].name, pair[0].value))


def list_plugins() -> List[PluginInfo]:
    """All registered plugins, without importing them. `error` is set on those that cannot be loaded."""
    return [info for group in (BACKEND_GROUP, PACK_GROUP) for info, _ in _discover(group)]


def _load_descriptor(group: str, name: str, cls: type) -> Any:
    matches = [(info, ep) for info, ep in _discover(group) if info.name == name]
    if not matches:
        raise PluginError(f"no `{group}` plugin named {name!r}", "PLUGIN_NOT_FOUND")
    info, ep = matches[0]
    if info.error:
        raise PluginError(f"`{group}` plugin {name!r}: {info.error}", "PLUGIN_BAD_REGISTRATION")
    try:
        desc = ep.load()
    except Exception as exc:
        raise PluginError(f"plugin {name!r} failed to import: {exc!r}", "PLUGIN_IMPORT_FAILED") from exc
    if not isinstance(desc, cls):
        raise PluginError(f"plugin {name!r} must be a {cls.__name__}, got {type(desc).__name__}", "PLUGIN_MALFORMED")
    if desc.name != name:
        raise PluginError(f"plugin {name!r} describes itself as {desc.name!r}", "PLUGIN_MALFORMED")
    if type(desc.api_version) is not int or desc.api_version != PLUGIN_API_VERSION:
        raise PluginError(
            f"plugin {name!r} has api_version {desc.api_version!r}, need {PLUGIN_API_VERSION}", "PLUGIN_API_VERSION"
        )
    return desc


# --------------------------------------------------------------------------- verification


def _embedded_ptx(blob: bytes) -> List[bytes]:
    """PTX modules stored as NUL-terminated text in `blob`."""
    return [m for m in blob.split(b"\0") if b".entry" in m and b".version" in m]


def _audit_ptx(binary: str, what: str) -> None:
    with open(binary, "rb") as f:
        modules = _embedded_ptx(f.read())
    for ptx in modules:
        # The first directive starts the module; anything before it is unrelated binary data.
        text = ptx[ptx.index(b".version"):]
        with tempfile.TemporaryDirectory(prefix="nytro_ptx_") as td:
            path = os.path.join(td, "kernel.ptx")
            with open(path, "wb") as f:
                f.write(text)
            proc = subprocess.run([nytro._bin_path("nytro"), "ptx-audit", path], capture_output=True, text=True)
        if proc.returncode != 0 or "zero_local_stack_proved=true" not in proc.stdout:
            raise PluginError(f"{what}: PTX audit failed: {proc.stderr.strip()}", "PLUGIN_PTX_AUDIT")


def _same(a: Any, b: str) -> bool:
    return isinstance(a, str) and hmac.compare_digest(a.encode(), b.encode())


def _check_proof(cert_path: str, pyvir_path: str, smt2_path: Optional[str], sha: str, what: str) -> None:
    """Replay the certificate and bind it to `sha`."""
    if not _same(nytro._sha256_file(pyvir_path), sha):
        raise PluginError(f"{what}: PyVIR does not match the declared pyvir_sha256", "PLUGIN_HASH_MISMATCH")
    verdict = nytro._verify_cert_before_load(cert_path, pyvir_path, smt2_path, fn_name=what)
    if "witnesses_bound=true" not in verdict:
        raise PluginError(f"{what}: certificate witnesses are not bound: {verdict}", "PLUGIN_UNVERIFIED")
    with open(cert_path, "r", encoding="utf-8") as f:
        if f"PYVIR_SHA256 {sha}" not in f.read().splitlines():
            raise PluginError(f"{what}: certificate is for a different PyVIR", "PLUGIN_HASH_MISMATCH")


def _manifest_of(mod: Any, what: str) -> Dict[str, Any]:
    try:
        return dict(mod.__nytro_manifest__())
    except Exception as exc:
        raise PluginError(f"{what}: no usable `__nytro_manifest__()`: {exc!r}", "PLUGIN_UNVERIFIED") from exc


def _kernel_from_factory(factory: Callable[[], Any], name: str, sha: str, what: str) -> Any:
    try:
        fn = factory()
        rec = nytro.manifest(fn)
    except (KeyError, TypeError) as exc:
        raise PluginError(f"{what}: factory did not return a `@nytro.verified` function", "PLUGIN_UNVERIFIED") from exc
    mod, so_path = rec["mod"], rec["so_path"]
    # Trust the extension module on disk, not the registry entry, which any Python code could have written.
    loader = getattr(getattr(mod, "__spec__", None), "loader", None)
    if (
        not isinstance(loader, importlib.machinery.ExtensionFileLoader)
        or os.path.realpath(mod.__file__) != os.path.realpath(so_path)
        or getattr(mod, name, None) is not fn
    ):
        raise PluginError(f"{what}: not a native Nytro kernel named {name!r}", "PLUGIN_UNVERIFIED")
    if not _same(_manifest_of(mod, what).get("pyvir_sha256"), sha):
        raise PluginError(f"{what}: binary does not match the declared pyvir_sha256", "PLUGIN_HASH_MISMATCH")
    _check_proof(rec["cert_path"], rec["pyvir_path"], rec.get("smt2_path"), sha, what)
    _audit_ptx(so_path, what)
    return fn


def _kernel_from_bundle(bundle: str, name: str, sha: str, what: str) -> Any:
    mod = nytro.load_verified_bundle(bundle)
    if not _same(_manifest_of(mod, what).get("pyvir_sha256"), sha):
        raise PluginError(f"{what}: bundle does not match the declared pyvir_sha256", "PLUGIN_HASH_MISMATCH")
    _audit_ptx(mod.__file__, what)
    fn = getattr(mod, name, None)
    if not callable(fn):
        raise PluginError(f"{what}: bundle has no kernel named {name!r}", "PLUGIN_MALFORMED")
    return fn


# --------------------------------------------------------------------------- loading


@dataclass(frozen=True)
class LoadedPack:
    """Verified kernels of a pack, by name (`pack.kernels["f"]`)."""

    name: str
    kernels: Mapping[str, Any]


def load_stdlib_pack(name: str) -> LoadedPack:
    """Import the pack registered as `name` and verify all of its kernels. One bad kernel rejects the pack."""
    desc = _load_descriptor(PACK_GROUP, name, StdlibPack)
    if not isinstance(desc.kernels, Mapping) or not desc.kernels:
        raise PluginError(f"pack {name!r} declares no kernels", "PLUGIN_MALFORMED")
    for key, k in desc.kernels.items():
        if (
            not (isinstance(key, str) and key.isidentifier() and isinstance(k, PackKernel))
            or not (isinstance(k.pyvir_sha256, str) and _SHA256.match(k.pyvir_sha256))
            or (k.factory is None) == (k.bundle is None)
        ):
            raise PluginError(
                f"pack {name!r}, kernel {key!r}: need a PackKernel with a lowercase hex pyvir_sha256 and "
                "exactly one of factory / bundle",
                "PLUGIN_MALFORMED",
            )
    loaded: Dict[str, Any] = {}
    for key, k in desc.kernels.items():
        what = f"{name}.{key}"
        if k.factory is not None:
            loaded[key] = _kernel_from_factory(k.factory, key, k.pyvir_sha256, what)
        else:
            loaded[key] = _kernel_from_bundle(str(k.bundle), key, k.pyvir_sha256, what)
    return LoadedPack(name, MappingProxyType(loaded))


def _import_extension(path: str) -> Any:
    spec = importlib.util.spec_from_file_location(os.path.basename(path).split(".")[0], path)
    if spec is None or spec.loader is None:
        raise ImportError(f"not an extension module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass(frozen=True)
class LoadedBackend:
    """An external backend. `compile(fn)` is `@nytro.verified` with the plugin's code generator."""

    plugin: BackendPlugin

    @property
    def name(self) -> str:
        return self.plugin.name

    def compile(self, fn: Callable[..., Any]) -> Any:
        """Verify `fn` with core Nytro, have the plugin compile its PyVIR, then check and load the binary."""
        name = fn.__name__
        what = f"{self.name}:{name}"
        ref = nytro.manifest(nytro.verified(fn, backend="c"))
        sha = ref["pyvir_sha256"]
        _check_proof(ref["cert_path"], ref["pyvir_path"], ref.get("smt2_path"), sha, what)
        with open(ref["pyvir_path"], "r", encoding="utf-8") as f:
            pyvir = f.read()

        cache = nytro._default_cache_dir()
        os.makedirs(cache, mode=0o700, exist_ok=True)
        out_dir = tempfile.mkdtemp(prefix=f"plugin_{self.name}_{name}_", dir=cache)
        try:
            path = os.path.realpath(os.fspath(self.plugin.compile(CompileRequest(name, pyvir, sha, out_dir))))
        except Exception as exc:
            raise PluginError(f"{what}: compile hook failed: {exc!r}", "PLUGIN_COMPILE_FAILED") from exc
        if os.path.commonpath([path, os.path.realpath(out_dir)]) != os.path.realpath(out_dir) or not os.path.isfile(path):
            raise PluginError(f"{what}: compile hook must return a file inside out_dir, got {path!r}", "PLUGIN_MALFORMED")

        _audit_ptx(path, what)
        try:
            mod = (self.plugin.load or _import_extension)(path)
        except Exception as exc:
            raise PluginError(f"{what}: load hook failed: {exc!r}", "PLUGIN_LOAD_FAILED") from exc
        mf = _manifest_of(mod, what)
        if not _same(mf.get("pyvir_sha256"), sha):
            raise PluginError(f"{what}: binary was not built from the verified PyVIR", "PLUGIN_HASH_MISMATCH")
        if mf.get("backend") != self.name:
            raise PluginError(f"{what}: manifest backend is {mf.get('backend')!r}, expected {self.name!r}", "PLUGIN_MALFORMED")
        kernel = getattr(mod, name, None)
        if not callable(kernel) or kernel in nytro._REGISTRY:
            raise PluginError(f"{what}: binary has no kernel of its own named {name!r}", "PLUGIN_MALFORMED")
        nytro._REGISTRY[kernel] = {
            **ref,
            "module": f"{self.name}.{name}",
            "mod": mod,
            "backend": self.name,
            "so_path": path,
            "cache_hit": False,
            "prebuilt_hit": False,
        }
        return kernel


def load_backend_plugin(name: str) -> LoadedBackend:
    """Import the backend registered as `name`. Kernels are verified by `LoadedBackend.compile`."""
    desc = _load_descriptor(BACKEND_GROUP, name, BackendPlugin)
    if not callable(desc.compile) or not (desc.load is None or callable(desc.load)):
        raise PluginError(f"backend {name!r}: compile / load must be callable", "PLUGIN_MALFORMED")
    return LoadedBackend(desc)
