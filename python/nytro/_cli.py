"""Console script entrypoints forwarding to native Rust Nytro binaries."""

from __future__ import annotations

import os
import sys

from nytro import _bin_path


def _exec_bin(name: str) -> None:
    bin_file = _bin_path(name)
    os.execv(bin_file, [bin_file, *sys.argv[1:]])


def main_cli() -> None:
    if sys.argv[1:2] == ["optimize"]:
        from nytro.optimizer import main

        raise SystemExit(main(sys.argv[2:]))
    if len(sys.argv) >= 2 and sys.argv[1] == "doctor":
        from nytro.doctor import main as doctor_main

        raise SystemExit(doctor_main(sys.argv[2:]))
    if len(sys.argv) >= 2 and sys.argv[1] == "demo":
        from nytro.demo import main as demo_main

        raise SystemExit(demo_main(sys.argv[2:]))
    if len(sys.argv) >= 2 and sys.argv[1] == "diff-proofs":
        from nytro.ci_tools import main as diff_main

        raise SystemExit(diff_main(sys.argv[2:]))
    if len(sys.argv) >= 2 and sys.argv[1] == "fix":
        from nytro.fix import main as fix_main

        raise SystemExit(fix_main(sys.argv[2:]))
    if len(sys.argv) >= 2 and sys.argv[1] == "audit-report":
        from nytro.audit_report import main as audit_main

        raise SystemExit(audit_main(sys.argv[2:]))
    if len(sys.argv) >= 2 and sys.argv[1] == "mcp":
        from nytro.mcp_setup import main as mcp_main

        raise SystemExit(mcp_main(sys.argv[2:]))
    if len(sys.argv) >= 2 and sys.argv[1] == "export":
        from nytro.llm.gguf_export import main as export_main

        raise SystemExit(export_main(sys.argv[2:]))
    if len(sys.argv) >= 2 and sys.argv[1] == "bench-rt":
        from nytro.bench_rt import main as bench_rt_main

        raise SystemExit(bench_rt_main(sys.argv[2:]))
    if len(sys.argv) >= 2 and sys.argv[1] == "audit":
        from nytro.repo_graph import main as repo_audit_main

        raise SystemExit(repo_audit_main(sys.argv[2:]))
    if len(sys.argv) >= 2 and sys.argv[1] == "affected":
        from nytro.affected import main as affected_main

        raise SystemExit(affected_main(sys.argv[2:]))
    if len(sys.argv) >= 2 and sys.argv[1] == "install":
        from nytro.agent_install import main as install_main

        raise SystemExit(install_main(sys.argv[2:]))
    if len(sys.argv) >= 2 and sys.argv[1] == "ledger":
        from nytro.ledger import main as ledger_main

        raise SystemExit(ledger_main(sys.argv[2:]))
    _exec_bin("nytro")


def main_check() -> None:
    _exec_bin("nytro-check")


def main_mcp() -> None:
    _exec_bin("nytro-mcp")
