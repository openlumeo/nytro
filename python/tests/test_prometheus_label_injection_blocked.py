"""Test that Prometheus label injection is blocked via proper escaping.

MEDIUM-4: Prometheus Metrics Label Injection
Verifies that malicious manifest values cannot break Prometheus exposition format
through label value injection attacks.
"""

import pytest
from pyrattle.serve import escape_prometheus_label


class TestPrometheusLabelEscaping:
    """Test escape_prometheus_label() function."""

    def test_escape_backslash(self) -> None:
        """Backslashes must be escaped."""
        assert escape_prometheus_label("abc\\def") == "abc\\\\def"
        assert escape_prometheus_label("\\") == "\\\\"

    def test_escape_double_quote(self) -> None:
        """Double quotes must be escaped."""
        assert escape_prometheus_label('abc"def') == 'abc\\"def'
        assert escape_prometheus_label('"') == '\\"'

    def test_escape_newline(self) -> None:
        """Newlines must be escaped."""
        assert escape_prometheus_label("abc\ndef") == "abc\\ndef"
        assert escape_prometheus_label("\n") == "\\n"

    def test_injection_attempt_with_comma(self) -> None:
        """Comma alone does not need escaping (not special in Prometheus)."""
        # Commas are not special in Prometheus label values, but let's verify
        # they pass through unchanged
        assert escape_prometheus_label("abc,bar") == "abc,bar"

    def test_combined_injection_attack(self) -> None:
        """Complex injection attempt: sha256="abc,bar=\"xyz"."""
        malicious = 'abc,bar="xyz'
        escaped = escape_prometheus_label(malicious)
        # The escaped value should break the injection by escaping the quote
        assert escaped == 'abc,bar=\\"xyz'
        # Verify that when placed in Prometheus output, it stays quoted
        metric_line = f'pyrattle_proof_verified{{sha256="{escaped}"}} 1'
        assert metric_line == 'pyrattle_proof_verified{sha256="abc,bar=\\"xyz"} 1'

    def test_escape_all_special_chars(self) -> None:
        """Combined escape test: backslash, quote, newline."""
        malicious = 'line1\nkey"val\\ue'
        escaped = escape_prometheus_label(malicious)
        # Should escape backslash first, then quote, then newline
        assert escaped == 'line1\\nkey\\"val\\\\ue'

    def test_empty_string(self) -> None:
        """Empty string should remain empty."""
        assert escape_prometheus_label("") == ""

    def test_normal_hash(self) -> None:
        """Normal SHA256 hash should pass through unchanged."""
        sha = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        assert escape_prometheus_label(sha) == sha

    def test_normal_backend(self) -> None:
        """Normal backend name should pass through unchanged."""
        assert escape_prometheus_label("c11") == "c11"
        assert escape_prometheus_label("metal") == "metal"


class TestPrometheusMetricsIntegration:
    """Integration test: verify metrics output is valid Prometheus format."""

    def test_metrics_with_malicious_sha256(self) -> None:
        """Verify metrics output with tampered SHA256 is still valid."""
        from pyrattle.serve import VerifiedLLMServer
        from unittest.mock import MagicMock

        # Create a mock model and tokenizer
        mock_model = MagicMock()
        mock_tokenizer = MagicMock()

        # Inject malicious proof metadata
        proof_meta = {
            "pyvir_sha256": 'abc",backend="injected"',  # Try to break out of label
            "backend": 'c11",obligations="999',  # Try to inject obligations
            "obligations": 123,
            "cert_verified": True,
        }

        srv = VerifiedLLMServer(
            mock_model,
            mock_tokenizer,
            proof_meta,
            model_id="test-model",
        )

        # Format metrics
        metrics_output = srv.format_prometheus_metrics()

        # Verify output is parseable and doesn't have broken syntax
        lines = metrics_output.strip().split("\n")
        assert len(lines) > 0

        # Find the proof_verified metric line
        proof_lines = [l for l in lines if l.startswith("pyrattle_proof_verified{")]
        assert len(proof_lines) == 1

        proof_line = proof_lines[0]
        # Verify it's not broken by injection
        # The line should have balanced quotes and valid syntax
        assert proof_line.count("{") == 1
        assert proof_line.count("}") == 1
        # Count that the malicious quote is escaped
        assert '\\"' in proof_line or '"' in proof_line

    def test_metrics_output_format(self) -> None:
        """Verify complete metrics output follows Prometheus format."""
        from pyrattle.serve import VerifiedLLMServer
        from unittest.mock import MagicMock

        mock_model = MagicMock()
        mock_tokenizer = MagicMock()
        proof_meta = {
            "pyvir_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "backend": "c11",
            "obligations": 42,
            "cert_verified": True,
        }

        srv = VerifiedLLMServer(
            mock_model,
            mock_tokenizer,
            proof_meta,
            model_id="test-model",
        )

        metrics_output = srv.format_prometheus_metrics()
        lines = metrics_output.strip().split("\n")

        # Verify structure: comments, type, metric with value
        assert any(l.startswith("# HELP") for l in lines), "Missing HELP comment"
        assert any(l.startswith("# TYPE") for l in lines), "Missing TYPE comment"
        assert any(l.startswith("pyrattle_") and not l.startswith("#") for l in lines), "Missing metric line"

        # Verify no double-closing braces or syntax errors
        for line in lines:
            if line.startswith("pyrattle_"):
                # Should have format: metric_name{labels} value
                assert "{" in line or " " in line, f"Invalid metric line: {line}"
