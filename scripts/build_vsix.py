#!/usr/bin/env python3
"""Zero-dependency OPC-compliant VS Code `.vsix` extension packager (`scripts/build_vsix.py`).

Packages `editors/vscode/` (`pyrattle-vscode`) into a publishable `dist/pyrattle-vscode-<ver>.vsix`
ready for `code --install-extension` or VS Code Marketplace upload without requiring `npm`/`vsce`.
"""

from __future__ import annotations

import hashlib
import json
import xml.sax.saxutils as xml_esc
import zipfile
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
VSCODE_DIR = ROOT / "editors" / "vscode"
DIST_DIR = ROOT / "dist"
FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)

CONTENT_TYPES_XML = """<?xml version="1.0" encoding="utf-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension=".json" ContentType="application/json"/>
  <Default Extension=".js" ContentType="application/javascript"/>
  <Default Extension=".md" ContentType="text/markdown"/>
  <Default Extension=".vsixmanifest" ContentType="text/xml"/>
</Types>
"""


def _render_manifest(pkg: dict) -> str:
    pub = xml_esc.escape(str(pkg["publisher"]))
    name = xml_esc.escape(str(pkg["name"]))
    ver = xml_esc.escape(str(pkg["version"]))
    disp = xml_esc.escape(str(pkg["displayName"]))
    desc = xml_esc.escape(str(pkg["description"]))
    engine = xml_esc.escape(str(pkg.get("engines", {}).get("vscode", "^1.85.0")))
    return f"""<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011" xmlns:d="http://schemas.microsoft.com/developer/vsx-schema-design/2011">
  <Metadata>
    <Identity Language="en-US" Id="{name}" Version="{ver}" Publisher="{pub}"/>
    <DisplayName>{disp}</DisplayName>
    <Description xml:space="preserve">{desc}</Description>
    <Categories>Programming Languages,Linters</Categories>
    <Properties>
      <Property Id="Microsoft.VisualStudio.Code.Engine" Value="{engine}"/>
    </Properties>
  </Metadata>
  <Installation>
    <InstallationTarget Id="Microsoft.VisualStudio.Code"/>
  </Installation>
  <Dependencies/>
  <Assets>
    <Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true"/>
    <Asset Type="Microsoft.VisualStudio.Services.Content.Details" Path="extension/README.md" Addressable="true"/>
  </Assets>
</PackageManifest>
"""


def _zip_write(zf: zipfile.ZipFile, arcname: str, data: bytes) -> None:
    zi = zipfile.ZipInfo(arcname, date_time=FIXED_ZIP_TIME)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.external_attr = 0o644 << 16
    zf.writestr(zi, data)


def build_vsix(out_dir: Path = DIST_DIR) -> Path:
    pkg = json.loads((VSCODE_DIR / "package.json").read_text(encoding="utf-8"))
    ver = pkg["version"]
    out_dir.mkdir(parents=True, exist_ok=True)
    vsix_path = out_dir / f"{pkg['name']}-{ver}.vsix"

    with zipfile.ZipFile(vsix_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        _zip_write(zf, "[Content_Types].xml", CONTENT_TYPES_XML.encode("utf-8"))
        _zip_write(zf, "extension.vsixmanifest", _render_manifest(pkg).encode("utf-8"))
        for fname in ("package.json", "extension.js", "README.md"):
            fp = VSCODE_DIR / fname
            assert fp.is_file(), f"Missing VS Code extension file: {fp}"
            _zip_write(zf, f"extension/{fname}", fp.read_bytes())
        for lic_name in ("LICENSE", "LICENSE-APACHE", "LICENSE-MIT"):
            lic_p = ROOT / lic_name
            if lic_p.is_file():
                _zip_write(zf, f"extension/{lic_name}", lic_p.read_bytes())

    sha = hashlib.sha256(vsix_path.read_bytes()).hexdigest()
    print(f"[BUILT] {vsix_path.name} ({vsix_path.stat().st_size} B, sha256={sha[:16]}..)")
    return vsix_path


def main() -> int:
    build_vsix(DIST_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
