"""Console script entrypoints forwarding to native Rust PyRattle binaries."""

from __future__ import annotations

import os
import sys

from pyrattle import _bin_path


def _exec_bin(name: str) -> None:
    bin_file = _bin_path(name)
    os.execv(bin_file, [bin_file, *sys.argv[1:]])


def main_cli() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "doctor":
        from pyrattle.doctor import main as doctor_main

        raise SystemExit(doctor_main(sys.argv[2:]))
    if len(sys.argv) >= 2 and sys.argv[1] == "diff-proofs":
        from pyrattle.ci_tools import main as diff_main

        raise SystemExit(diff_main(sys.argv[2:]))
    if len(sys.argv) >= 2 and sys.argv[1] == "fix":
        from pyrattle.fix import main as fix_main

        raise SystemExit(fix_main(sys.argv[2:]))
    if len(sys.argv) >= 2 and sys.argv[1] == "audit-report":
        from pyrattle.audit_report import main as audit_main

        raise SystemExit(audit_main(sys.argv[2:]))
    _exec_bin("pyrattle")


def main_check() -> None:
    _exec_bin("pyrattle-check")


def main_mcp() -> None:
    _exec_bin("pyrattle-mcp")
