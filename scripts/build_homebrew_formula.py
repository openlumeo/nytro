#!/usr/bin/env python3
"""Build standalone Homebrew binary tarballs (`nytro`, `nytro-check`, `nytro-mcp`)
and render the official Homebrew formula (`packaging/homebrew/nytro.rb`).

Users can install the zero-dependency native compiler, 384 KiB independent TCB
auditor (`nytro-check`), and MCP server (`nytro-mcp`) on macOS or Linux via:

    brew tap openlumeo/tap
    brew install nytro
"""

from __future__ import annotations

import argparse
import hashlib
import io
import platform
import re
import tarfile
from pathlib import Path
from typing import Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent


def read_version() -> str:
    txt = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', txt, re.M)
    assert m, "Could not parse version from pyproject.toml"
    return m.group(1)


def host_target_tag() -> str:
    sys_name = platform.system().lower()
    mach = platform.machine().lower()
    if mach in ("aarch64", "arm64"):
        arch = "arm64" if sys_name == "darwin" else "aarch64"
    elif mach in ("x86_64", "amd64"):
        arch = "x86_64"
    else:
        arch = mach
    return f"{sys_name}-{arch}"


def build_cli_tarball(out_dir: Optional[Path] = None) -> Tuple[Path, str]:
    """Package `nytro`, `nytro-check`, `nytro-mcp`, and `LICENSE` into a reproducible PAX tarball."""
    ver = read_version()
    dest = out_dir or (ROOT / "dist")
    dest.mkdir(parents=True, exist_ok=True)

    rel_dir = ROOT / "target" / "release"
    bins = ["nytro", "nytro-check", "nytro-mcp"]
    for b in bins:
        bp = rel_dir / b
        if not bp.is_file():
            raise FileNotFoundError(f"Missing release binary {bp}; run `cargo build --release --workspace` first")

    tag = host_target_tag()
    stem = f"nytro-cli-{ver}-{tag}"
    tar_path = dest / f"{stem}.tar.gz"

    with tarfile.open(tar_path, "w:gz", format=tarfile.PAX_FORMAT) as tf:
        for b in bins:
            data = (rel_dir / b).read_bytes()
            ti = tarfile.TarInfo(name=f"{stem}/bin/{b}")
            ti.size = len(data)
            ti.mode = 0o755
            ti.mtime = 1700000000
            tf.addfile(ti, io.BytesIO(data))

        for lic_name in ("LICENSE", "LICENSE-APACHE", "LICENSE-MIT"):
            lic = ROOT / lic_name
            if lic.is_file():
                data = lic.read_bytes()
                ti = tarfile.TarInfo(name=f"{stem}/{lic_name}")
                ti.size = len(data)
                ti.mode = 0o644
                ti.mtime = 1700000000
                tf.addfile(ti, io.BytesIO(data))

    sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    (dest / f"{stem}.tar.gz.sha256").write_text(f"{sha}  {tar_path.name}\n", encoding="utf-8")
    return tar_path, sha


def render_homebrew_formula(
    version: str,
    *,
    sha256_by_target: Optional[Dict[str, str]] = None,
    repo: str = "openlumeo/nytro",
) -> str:
    """Render a valid `brew audit`-clean Homebrew Ruby formula for Nytro."""
    shas = dict(sha256_by_target or {})
    arm_mac_sha = shas.get("darwin-arm64", "REPLACE_WITH_DARWIN_ARM64_SHA256")
    x64_lin_sha = shas.get("linux-x86_64", "REPLACE_WITH_LINUX_X86_64_SHA256")
    arm_lin_sha = shas.get("linux-aarch64", "REPLACE_WITH_LINUX_AARCH64_SHA256")

    return f'''class Nytro < Formula
  desc "Formally verified Python-to-C11/Metal/PTX compiler, 384 KiB TCB checker & MCP server"
  homepage "https://nytro.openlumeo.com"
  version "{version}"
  license any_of: ["Apache-2.0", "MIT"]

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/{repo}/releases/download/v{version}/nytro-cli-{version}-darwin-arm64.tar.gz"
      sha256 "{arm_mac_sha}"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/{repo}/releases/download/v{version}/nytro-cli-{version}-linux-aarch64.tar.gz"
      sha256 "{arm_lin_sha}"
    else
      url "https://github.com/{repo}/releases/download/v{version}/nytro-cli-{version}-linux-x86_64.tar.gz"
      sha256 "{x64_lin_sha}"
    end
  end

  def install
    bin.install "bin/nytro"
    bin.install "bin/nytro-check"
    bin.install "bin/nytro-mcp"
    doc.install "LICENSE" if File.exist?("LICENSE")
    doc.install "LICENSE-APACHE" if File.exist?("LICENSE-APACHE")
    doc.install "LICENSE-MIT" if File.exist?("LICENSE-MIT")
  end

  test do
    assert_match "nytro verify", shell_output("#{{bin}}/nytro --help 2>&1", 1)
    assert_match "nytro-check", shell_output("#{{bin}}/nytro-check --help 2>&1", 1)
  end
end
'''


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Nytro Homebrew tarball and formula")
    parser.add_argument("--out-dir", default=None, help="Output directory for tarball (default: dist/)")
    parser.add_argument("--write-formula", default=None, help="Optional path to write rendered nytro.rb")
    parser.add_argument("--formula-only", action="store_true", help="Render formula without building tarball")
    args = parser.parse_args()

    ver = read_version()
    shas: Dict[str, str] = {}
    if not args.formula_only:
        out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "dist")
        tar_path, sha = build_cli_tarball(out_dir)
        shas[host_target_tag()] = sha
        print(
            f"[PASS] Built Homebrew tarball: {tar_path} "
            f"({tar_path.stat().st_size / 1024:.1f} KiB, sha256={sha[:16]}..)"
        )

    formula_txt = render_homebrew_formula(ver, sha256_by_target=shas)
    if args.write_formula:
        fp = Path(args.write_formula)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(formula_txt, encoding="utf-8")
        print(f"[PASS] Wrote Homebrew formula: {fp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
