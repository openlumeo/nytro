"""Agent-native skill, rule & plugin installer (`nytro install`).

Generates native rules, manifests, and MCP configurations for AI coding agents
(Claude Code, Codex, Cursor, Gemini CLI / Antigravity, VS Code) from ONE single
canonical rule template so agent instructions never drift across platforms.

Uses out-of-repo cross-platform file locks (`fcntl` on POSIX, `msvcrt` on Windows)
under `~/.cache/nytro/install-locks/` and atomic temp-file renames.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Dict, Iterator, List, Optional, Sequence

if sys.platform == "win32":
    import msvcrt

    _fcntl = None
else:
    import fcntl as _fcntl

    msvcrt = None

from nytro import __version__ as _NYTRO_VERSION
from nytro.mcp_setup import _resolve_mcp_command, run_install as _mcp_install

SUPPORTED_AGENTS = ("claude", "codex", "cursor", "gemini", "antigravity", "vscode", "all")

CANONICAL_NYTRO_RULE = """# Nytro Formally Verified Kernel Assistant

When optimizing hot Python, NumPy, SciPy, PIL, or eager PyTorch loops:
1. Run `nytro audit .` first to locate shared choke points (god nodes), hidden CUDA sync bubbles (`.item()`/`.cpu()` in loops), and unfused multi-op chains.
2. Check `nytro.stdlib.catalog()` for an existing pre-verified AOT kernel before writing a custom kernel.
3. For custom hot paths, write a `@nytro.verified` kernel with explicit `requires(...)` / `ensures(...)` contracts and verify via `nytro verify` + independent `nytro-check` (No Proof, No Run).
4. After editing any verified module or helper, run `nytro affected <changed_file>` to incrementally re-verify impacted downstream kernels.
5. Preserve exact numerical and rounding contracts (never substitute non-cryptographic hashes for SHA-256 or alpha-dropping RGB casts for alpha-over-white compositing).
"""

_MARKER_BEGIN = "<!-- nytro:begin -->"
_MARKER_END = "<!-- nytro:end -->"


def _lock_path_for(target: Path) -> Path:
    try:
        real = target.resolve()
    except OSError:
        real = target.absolute()
    digest = hashlib.sha256(os.path.normcase(str(real)).encode("utf-8")).hexdigest()[:16]
    base = Path(os.environ.get("NYTRO_CACHE_DIR") or (Path.home() / ".cache" / "nytro"))
    return base / "install-locks" / f"{digest}.lock"


@contextlib.contextmanager
def _cross_platform_lock(target: Path) -> Iterator[None]:
    lp = _lock_path_for(target)
    try:
        lp.parent.mkdir(parents=True, exist_ok=True)
        fh = open(lp, "a+b")
    except OSError:
        lp = Path(tempfile.gettempdir()) / "nytro-install-locks" / lp.name
        lp.parent.mkdir(parents=True, exist_ok=True)
        fh = open(lp, "a+b")
    with fh:
        if _fcntl is not None:
            _fcntl.flock(fh.fileno(), _fcntl.LOCK_EX)
        elif msvcrt is not None:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            if _fcntl is not None:
                _fcntl.flock(fh.fileno(), _fcntl.LOCK_UN)
            elif msvcrt is not None:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


def _write_atomic(dst: Path, text: str) -> None:
    if dst.is_symlink():
        raise RuntimeError(f"Refusing to overwrite symlink path: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with _cross_platform_lock(dst):
        fd, tmp = tempfile.mkstemp(prefix=".nytro_inst_", suffix=".tmp", dir=str(dst.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
            os.replace(tmp, dst)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


def _merge_marked_section(dst: Path, block: str) -> str:
    wrapped = f"{_MARKER_BEGIN}\n{block.strip()}\n{_MARKER_END}\n"
    if not dst.is_file():
        return wrapped
    cur = dst.read_text(encoding="utf-8")
    if _MARKER_BEGIN in cur and _MARKER_END in cur:
        pre = cur.split(_MARKER_BEGIN, 1)[0]
        post = cur.split(_MARKER_END, 1)[1].lstrip("\n")
        return f"{pre}{wrapped}{post}"
    sep = "\n" if cur.endswith("\n") else "\n\n"
    return f"{cur}{sep}{wrapped}"


def _safe_mcp_command() -> str:
    try:
        return _resolve_mcp_command()
    except FileNotFoundError:
        return "nytro-mcp"


def render_agent_artifacts(agent: str, project_root: Path) -> Dict[Path, str]:
    """Generates exact target files for `agent` from the single canonical template."""
    cmd = _safe_mcp_command()
    out: Dict[Path, str] = {}
    if agent == "claude":
        out[project_root / ".claude" / "rules" / "nytro.md"] = CANONICAL_NYTRO_RULE
        out[project_root / ".claude-plugin" / "plugin.json"] = (
            json.dumps(
                {
                    "name": "nytro",
                    "version": _NYTRO_VERSION,
                    "description": "Formally verified zero-nvcc Python-to-C11/Metal/PTX 8.0 compiler, repo hotspot auditor, and MCP server.",
                    "mcpServers": {"nytro": {"command": cmd, "args": []}},
                },
                indent=2,
            )
            + "\n"
        )
    elif agent == "codex":
        out[project_root / ".codex-plugin" / "plugin.json"] = (
            json.dumps(
                {
                    "name": "nytro",
                    "version": _NYTRO_VERSION,
                    "description": "Formally verified Python compiler, hotspot auditor, and MCP server.",
                    "mcpServers": {"nytro": {"command": cmd, "args": []}},
                },
                indent=2,
            )
            + "\n"
        )
        agents_md = project_root / "AGENTS.md"
        out[agents_md] = _merge_marked_section(agents_md, CANONICAL_NYTRO_RULE)
    elif agent == "cursor":
        mdc = (
            "---\n"
            "description: Use Nytro verified kernels, `nytro audit`, and `nytro affected` for hot Python/GPU loops.\n"
            "alwaysApply: true\n"
            "---\n\n"
            + CANONICAL_NYTRO_RULE
        )
        out[project_root / ".cursor" / "rules" / "nytro.mdc"] = mdc
    elif agent == "gemini":
        out[project_root / "gemini-extension.json"] = (
            json.dumps(
                {
                    "name": "nytro",
                    "version": _NYTRO_VERSION,
                    "description": "Formally verified Python-to-C11/Metal/PTX 8.0 compiler & hotspot auditor.",
                    "mcpServers": {"nytro": {"command": cmd, "args": []}},
                },
                indent=2,
            )
            + "\n"
        )
        g_md = project_root / "GEMINI.md"
        out[g_md] = _merge_marked_section(g_md, CANONICAL_NYTRO_RULE)
    elif agent == "antigravity":
        ag_rule = (
            "---\n"
            "trigger: always_on\n"
            "description: Use Nytro formally verified kernels, `nytro audit`, and `nytro-check` for hot Python/GPU code.\n"
            "---\n\n"
            + CANONICAL_NYTRO_RULE
        )
        out[project_root / ".agent" / "rules" / "nytro.md"] = ag_rule
    elif agent == "vscode":
        cop = project_root / ".github" / "copilot-instructions.md"
        out[cop] = _merge_marked_section(cop, CANONICAL_NYTRO_RULE)
    return out


def install_agent_integration(
    agent: str,
    *,
    project_root: Path,
    dry_run: bool = False,
    with_mcp: bool = False,
) -> List[str]:
    targets = ("claude", "codex", "cursor", "gemini", "antigravity", "vscode") if agent == "all" else (agent,)
    written: List[str] = []
    for ag in targets:
        artifacts = render_agent_artifacts(ag, project_root)
        for path, content in artifacts.items():
            written.append(str(path))
            if not dry_run:
                _write_atomic(path, content)
        if with_mcp and ag in ("cursor", "vscode"):
            _mcp_install(ag, dry_run=dry_run, project_root=project_root)
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="nytro install",
        description="Install Nytro skills, always-on rules, and plugin manifests for AI coding agents.",
    )
    ap.add_argument(
        "--agent",
        choices=SUPPORTED_AGENTS,
        default="claude",
        help="Target AI coding agent (or 'all').",
    )
    ap.add_argument("--project", default=".", help="Project root directory (default: .)")
    ap.add_argument("--with-mcp", action="store_true", help="Also merge MCP config where file-based")
    ap.add_argument("--dry-run", action="store_true", help="Show files that would be written without modifying disk")
    ns = ap.parse_args(argv)

    root = Path(ns.project).resolve()
    files = install_agent_integration(
        ns.agent,
        project_root=root,
        dry_run=ns.dry_run,
        with_mcp=ns.with_mcp,
    )
    verb = "Would write" if ns.dry_run else "Installed"
    for f in files:
        print(f"  {verb}: {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
