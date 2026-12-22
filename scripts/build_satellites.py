#!/usr/bin/env python3
"""Zero-dependency PEP 427 wheel & PEP 625 sdist builder for PyRattle satellite packages.

Builds reproducible pure-Python `py3-none-any` wheels and `.tar.gz` sdists for:
  - `packages/pyrattle-vllm` (`pyrattle_vllm`)
  - `packages/langchain-pyrattle` (`langchain_pyrattle`)

Outputs into `dist/` and updates `dist/SHA256SUMS.txt`.
"""

from __future__ import annotations

import base64
import hashlib
import io
import re
import tarfile
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"
FIXED_MTIME = 1767225600  # 2026-01-01T00:00:00Z
FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)

SATELLITES = [
    {
        "dir": ROOT / "packages" / "pyrattle-vllm",
        "dist_name": "pyrattle-vllm",
        "pkg_name": "pyrattle_vllm",
        "entry_points": "[vllm.general_plugins]\npyrattle_verified_ops = pyrattle_vllm:register\n",
    },
    {
        "dir": ROOT / "packages" / "langchain-pyrattle",
        "dist_name": "langchain-pyrattle",
        "pkg_name": "langchain_pyrattle",
        "entry_points": "",
    },
]


def _parse_meta(pyproject_path: Path) -> Dict[str, str]:
    txt = pyproject_path.read_text(encoding="utf-8")
    def grab(key: str) -> str:
        m = re.search(rf'^{key}\s*=\s*"([^"]+)"', txt, re.M)
        return m.group(1) if m else ""
    deps = re.findall(r'dependencies\s*=\s*\[([^\]]+)\]', txt)
    dep_list = [d.strip().strip('"').strip("'") for d in deps[0].split(",")] if deps else []
    return {
        "name": grab("name"),
        "version": grab("version"),
        "description": grab("description"),
        "requires_python": grab("requires-python") or ">=3.9",
        "dependencies": "\n".join(f"Requires-Dist: {d}" for d in dep_list if d),
    }


def _render_metadata(meta: Dict[str, str], readme: str) -> bytes:
    lines = [
        "Metadata-Version: 2.1",
        f"Name: {meta['name']}",
        f"Version: {meta['version']}",
        f"Summary: {meta['description']}",
        "License: Apache-2.0 OR MIT",
        f"Requires-Python: {meta['requires_python']}",
    ]
    if meta["dependencies"]:
        lines.append(meta["dependencies"])
    lines.append("Description-Content-Type: text/markdown")
    lines.append("")
    lines.append(readme)
    return "\n".join(lines).encode("utf-8")


def _record_line(arcname: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={digest},{len(data)}"


def _zip_write(zf: zipfile.ZipFile, arcname: str, data: bytes) -> str:
    zi = zipfile.ZipInfo(arcname, date_time=FIXED_ZIP_TIME)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.external_attr = 0o644 << 16
    zf.writestr(zi, data)
    return _record_line(arcname, data)


def build_satellite(spec: Dict[str, object], out_dir: Path) -> Tuple[Path, Path]:
    sdir = Path(spec["dir"])  # type: ignore[arg-type]
    pkg = str(spec["pkg_name"])
    meta = _parse_meta(sdir / "pyproject.toml")
    ver = meta["version"]
    readme = (sdir / "README.md").read_text(encoding="utf-8") if (sdir / "README.md").is_file() else ""
    metadata_bytes = _render_metadata(meta, readme)
    dist_info = f"{pkg}-{ver}.dist-info"

    # 1. PEP 427 pure-Python wheel
    whl_path = out_dir / f"{pkg}-{ver}-py3-none-any.whl"
    records: List[str] = []
    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted((sdir / pkg).rglob("*.py")):
            rel = p.relative_to(sdir).as_posix()
            records.append(_zip_write(zf, rel, p.read_bytes()))
        records.append(_zip_write(zf, f"{dist_info}/METADATA", metadata_bytes))
        wheel_meta = (
            "Wheel-Version: 1.0\n"
            "Generator: pyrattle-build-satellites\n"
            "Root-Is-Purelib: true\n"
            "Tag: py3-none-any\n"
        ).encode("utf-8")
        records.append(_zip_write(zf, f"{dist_info}/WHEEL", wheel_meta))
        records.append(_zip_write(zf, f"{dist_info}/top_level.txt", f"{pkg}\n".encode("utf-8")))
        for lic_name in ("LICENSE", "LICENSE-APACHE", "LICENSE-MIT"):
            lic_p = ROOT / lic_name
            if lic_p.is_file():
                lic_b = lic_p.read_bytes()
                records.append(_zip_write(zf, f"{dist_info}/licenses/{lic_name}", lic_b))
        ep = str(spec["entry_points"])
        if ep:
            records.append(_zip_write(zf, f"{dist_info}/entry_points.txt", ep.encode("utf-8")))
        records.append(f"{dist_info}/RECORD,,")
        _zip_write(zf, f"{dist_info}/RECORD", ("\n".join(records) + "\n").encode("utf-8"))

    # 2. PEP 625 sdist
    stem = f"{pkg}-{ver}"
    sdist_path = out_dir / f"{stem}.tar.gz"
    with tarfile.open(sdist_path, "w:gz", format=tarfile.PAX_FORMAT) as tf:
        def add_bytes(name: str, data: bytes) -> None:
            ti = tarfile.TarInfo(name=name)
            ti.size = len(data)
            ti.mtime = FIXED_MTIME
            ti.mode = 0o644
            ti.uid = 0
            ti.gid = 0
            tf.addfile(ti, io.BytesIO(data))

        add_bytes(f"{stem}/PKG-INFO", metadata_bytes)
        for fname in ("pyproject.toml", "README.md"):
            fp = sdir / fname
            if fp.is_file():
                add_bytes(f"{stem}/{fname}", fp.read_bytes())
        for lic_name in ("LICENSE", "LICENSE-APACHE", "LICENSE-MIT"):
            lic_p = ROOT / lic_name
            if lic_p.is_file():
                add_bytes(f"{stem}/{lic_name}", lic_p.read_bytes())
        for p in sorted((sdir / pkg).rglob("*.py")):
            rel = p.relative_to(sdir).as_posix()
            add_bytes(f"{stem}/{rel}", p.read_bytes())

    return whl_path, sdist_path


def main() -> int:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    built: List[Path] = []
    for spec in SATELLITES:
        whl, sdist = build_satellite(spec, DIST_DIR)
        built.extend([whl, sdist])
        for p in (whl, sdist):
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            print(f"[BUILT] {p.name} ({p.stat().st_size} B, sha256={sha[:16]}..)")

    # Refresh SHA256SUMS.txt across all release artifacts in dist/
    sums_path = DIST_DIR / "SHA256SUMS.txt"
    entries = []
    for p in sorted(DIST_DIR.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS.txt" and p.suffix in (".whl", ".gz"):
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            entries.append(f"{sha}  {p.name}")
    sums_path.write_text("\n".join(entries) + "\n", encoding="utf-8")
    print(f"[UPDATED] {sums_path} ({len(entries)} artifacts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
