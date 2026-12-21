#!/usr/bin/env python3
"""Test that Prometheus label injection is blocked via proper escaping.

MEDIUM-4: Prometheus Metrics Label Injection
Verifies that malicious manifest values cannot break Prometheus exposition format
through label value injection attacks.

Runnable directly (`python3 test_prometheus_label_injection_blocked.py`) so it can
be registered in the CI gate, which invokes suites as `python3 <script>`.
"""

from __future__ import annotations

import os
import sys

# This test lives in python/tests/, so the dir containing the `pyrattle`
# package is the parent of this file's directory.
PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PKG_PARENT)

from pyrattle.serve import escape_prometheus_label  # noqa: E402


def test_escape_unit() -> None:
    """escape_prometheus_label() escapes backslash, quote, newline; passes others."""
    # Backslash
    assert escape_prometheus_label("abc\\def") == "abc\\\\def"
    assert escape_prometheus_label("\\") == "\\\\"
    # Double quote
    assert escape_prometheus_label('abc"def') == 'abc\\"def'
    assert escape_prometheus_label('"') == '\\"'
    # Newline
    assert escape_prometheus_label("abc\ndef") == "abc\\ndef"
    assert escape_prometheus_label("\n") == "\\n"
    # Comma is not special in Prometheus label values -> unchanged
    assert escape_prometheus_label("abc,bar") == "abc,bar"
    # Empty / normal values pass through
    assert escape_prometheus_label("") == ""
    sha = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert escape_prometheus_label(sha) == sha
    assert escape_prometheus_label("c11") == "c11"
    # Escape-order: backslash first, then quote, then newline
    assert escape_prometheus_label('line1\nkey"val\\ue') == 'line1\\nkey\\"val\\\\ue'
    print("  ✓ escape_prometheus_label unit checks pass")


def test_combined_injection() -> None:
    """A label-breakout attempt stays inside its quoted value after escaping."""
    malicious = 'abc,bar="xyz'
    escaped = escape_prometheus_label(malicious)
    assert escaped == 'abc,bar=\\"xyz'
    metric_line = f'pyrattle_proof_verified{{sha256="{escaped}"}} 1'
    assert metric_line == 'pyrattle_proof_verified{sha256="abc,bar=\\"xyz"} 1'
    print("  ✓ injection attempt neutralized inside quoted label value")


def test_metrics_integration() -> None:
    """Tampered manifest values cannot break the live metrics exposition."""
    from unittest.mock import MagicMock

    from pyrattle.serve import VerifiedLLMServer

    proof_meta = {
        "pyvir_sha256": 'abc",backend="injected"',  # attempt to break out of label
        "backend": 'c11",obligations="999',          # attempt to inject a label
        "obligations": 123,
        "cert_verified": True,
    }
    srv = VerifiedLLMServer(
        MagicMock(), MagicMock(), proof_meta, model_id="test-model",
    )
    out = srv.format_prometheus_metrics()
    lines = out.strip().split("\n")
    assert lines, "metrics output must not be empty"

    proof_lines = [l for l in lines if l.startswith("pyrattle_proof_verified{")]
    assert len(proof_lines) == 1, f"expected exactly one proof_verified line, got {proof_lines}"
    proof_line = proof_lines[0]
    # Braces must stay balanced (injection did not spawn extra label blocks)
    assert proof_line.count("{") == 1 and proof_line.count("}") == 1, f"broken syntax: {proof_line}"
    # The raw unescaped breakout sequence must NOT appear verbatim
    assert 'backend="injected"' not in proof_line, f"label breakout not escaped: {proof_line}"
    print("  ✓ live format_prometheus_metrics() resists manifest injection")


def main() -> None:
    print("=" * 70)
    print("Security Test: MEDIUM-4 Prometheus Label Injection Blocked")
    print("=" * 70)
    try:
        test_escape_unit()
        test_combined_injection()
        test_metrics_integration()
    except AssertionError as e:
        print(f"\n[FAIL] {e}")
        sys.exit(1)
    except Exception as e:  # noqa: BLE001
        import traceback
        print(f"\n[ERROR] {e}")
        traceback.print_exc()
        sys.exit(1)
    print("\nAll Prometheus label-injection checks PASSED!")


if __name__ == "__main__":
    main()
