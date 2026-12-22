"""Zero-dependency PEP 517 build backend for PyRattle (`scripts/_build_backend.py`).

Enables `pip install pyrattle-<version>.tar.gz` (sdist source builds) to compile the
native Rust (`pyrattle`, `pyrattle-check`, `pyrattle-mcp`) and C11 (`libpyrattle_runtime.a`)
artifacts via `scripts/build_wheel.py` with zero external Python build dependencies.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def get_requires_for_build_wheel(config_settings: Optional[Dict[str, Any]] = None) -> List[str]:
    return []


def get_requires_for_build_sdist(config_settings: Optional[Dict[str, Any]] = None) -> List[str]:
    return []


def build_wheel(
    wheel_directory: str,
    config_settings: Optional[Dict[str, Any]] = None,
    metadata_directory: Optional[str] = None,
) -> str:
    if shutil.which("cargo") is None:
        raise RuntimeError(
            "Building PyRattle from source (sdist) requires Rust/Cargo (`cargo` not found on PATH) "
            "and a C11 compiler (`cc`/`clang`). Install a prebuilt platform wheel or install Rust "
            "from https://rustup.rs."
        )
    import build_wheel as bw

    out_dir = Path(wheel_directory)
    whl_path = bw.build_wheel(out_dir=out_dir, skip_cargo=False, portable=True)
    return whl_path.name


def build_sdist(
    sdist_directory: str,
    config_settings: Optional[Dict[str, Any]] = None,
) -> str:
    import build_sdist as bs

    out_dir = Path(sdist_directory)
    sdist_path = bs.build_sdist(out_dir=out_dir)
    return sdist_path.name
