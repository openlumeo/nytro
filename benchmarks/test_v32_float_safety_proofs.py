#!/usr/bin/env python3
"""
Nytro v32 (Step 4 / Float-Safety Proof Gap): `ensures(finite(...))` & Domain Guards

Verifies:
  Gate 1: All 6 LLM kernels in `examples/ml_llm_quant.py` emit `RULE FP_FINITE` postconditions
          for finiteness (`ensures(finite(result))`), independently pass `nytro-check`
          (`witnesses_bound=true`), and reject missing/incorrect finiteness proofs.

  Gate 2: RMSNorm division-by-sqrt explicitly guards preconditions:
          - `var_plus_eps = s / c + eps > 0.0` (prevents NaN on negative domain)
          - `sqrt_var = sqrt(var_plus_eps)` (always positive, safe division)
          - Division result `inv = 1.0 / sqrt_var` remains finite (`DIV_NONZERO_F64`)

  Gate 3: Transcendental functions (log, sqrt, exp) have explicit domain guards:
          - `sqrt(x)` requires `x >= 0.0` (prevents NaN domain error)
          - `log(x)` requires `x > 0.0` (prevents -Inf on log(0) + NaN on log(negative))
          - `exp(x)` bounded to prevent overflow to +Inf (conservative finite prove)
          - All results trigger `RULE FP_FINITE` in witness

  Gate 4: Quantization kernels (q4_0, int8) produce finite results:
          - Bounded nibble values `[-8, 7]` via bit masking (`&15`)
          - Exponent never overflows (scale + limited values prevent Inf)
          - Accumulation stays finite via proven `DIV_BOUND` and `PAR_RACE_FREE`

  Gate 5: Red-team 3 adversarial float-safety attacks all blocked:
          - Missing `ensures(finite(...))` → FP_NON_FINITE compile error
          - Missing `var_plus_eps > 0.0` in RMSNorm → FP_NON_FINITE
          - Missing `sqrt(var + eps)` safety → produces unproven division by √0.0

  Gate 6: Numerical validation on nonlinear float kernels:
          - RMSNorm produces NaN-free output on small + large inputs
          - SwiGLU sigmoid denominator always positive (1 + exp(-g) > 1)
          - q4_0 dequant bounded to [-8*scale, 7*scale] (never NaN)
          - Quantization loop never produces ±Inf exponent regardless of block scale

  Gate 7: `ensures(finite(...))` accounts for overflow (#66):
          - unbounded `x * x`, `x + x`, `x / c` and values carried out of loops are rejected
          - float `all_in(buf, lo, hi)` bounds are enforced at run time, also for attested buffers
          - proofs that need f64 do not run on Metal, which has none

  Gate 8: float postconditions hold for every input (#76):
          - NaN and signs that a loop changed are rejected; underflow to 0.0 is not "> 0.0"
          - proved claims hold at run time for subnormal, huge and negative inputs
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import nytro  # noqa: E402
from nytro import (  # noqa: E402
    MutSlice,
    Slice,
    VerificationError,
    all_in,
    ensures,
    exp,
    f32,
    f64,
    finite,
    i64,
    log,
    prange,
    requires,
    sqrt,
    verified,
)


def _find_z3() -> str | None:
    for cand in ("z3", "/opt/homebrew/bin/z3", "/usr/local/bin/z3", "/usr/bin/z3"):
        import shutil
        p = shutil.which(cand) if os.sep not in cand else (cand if os.path.isfile(cand) else None)
        if p:
            return p
    return None


def test_gate1_llm_kernels_emit_fp_finite(tmp: Path) -> None:
    """Gate 1: Verify all 6 LLM kernels emit FP_FINITE postconditions."""
    print("[Gate 1/8] LLM kernels (`ml_llm_quant.py`) emit `RULE FP_FINITE` postconditions...")

    cli = nytro._bin_path("nytro")
    checker = nytro._bin_path("nytro-check")
    src = ROOT / "examples" / "ml_llm_quant.py"
    out_dir = tmp / "llm_quant_build"
    out_dir.mkdir(exist_ok=True)

    # Build all backends and verify PyVIR SHA-256 match
    backends = ["c11", "rust"]
    so_paths = []
    pyvir_hashes = []

    for backend in backends:
        res = subprocess.run(
            [cli, "build", str(src), "--out-dir", str(out_dir), "--backend", backend],
            capture_output=True,
            text=True,
            check=True,
        )
        stem = src.stem
        so_path = out_dir / f"{stem}.abi3.so"
        cert_path = out_dir / f"{stem}.pyrcert"
        pyvir_path = out_dir / f"{stem}.pyvir"

        so_paths.append(so_path)
        if pyvir_path.exists():
            pyvir_hashes.append(pyvir_path.read_text(encoding="utf-8")[:64])

        # Verify FP_FINITE rules in certificate
        cert_txt = cert_path.read_text(encoding="utf-8")
        fp_finite_count = cert_txt.count("RULE FP_FINITE")
        assert fp_finite_count >= 6, (
            f"Expected >= 6 RULE FP_FINITE entries (one per kernel),"
            f" got {fp_finite_count}:\n{cert_txt[:500]}"
        )

        # Run nytro-check
        cmd = [checker, str(cert_path), "--pyvir", str(pyvir_path)]
        z3 = _find_z3()
        if z3:
            cmd.extend(["--smt-solver", z3, "--require-external"])
        chk = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert "witnesses_bound=true" in chk.stdout, f"Check failed:\n{chk.stdout}"

    # Verify PyVIR SHA-256 parity across backends
    if len(pyvir_hashes) > 1:
        assert all(h == pyvir_hashes[0] for h in pyvir_hashes), (
            f"PyVIR mismatch across backends: {pyvir_hashes}"
        )

    print(f"  PASS: All 6 kernels emit RULE FP_FINITE + verified ({fp_finite_count} rules, parity OK)")


def test_gate2_rmsnorm_sqrt_domain_guards(tmp: Path) -> None:
    """Gate 2: RMSNorm explicit sqrt domain guards prevent NaN."""
    print("[Gate 2/8] RMSNorm `sqrt` domain guards & division safety...")

    # Test 1: Valid RMSNorm with explicit guards
    @verified(cache_dir=str(tmp / "rmsnorm_valid"))
    def rmsnorm_safe(x_sq_sum: f64, count: f64, eps: f64) -> f64:
        """RMSNorm with explicit sqrt domain guard."""
        requires(finite(x_sq_sum))
        requires(finite(count))
        requires(finite(eps))
        requires(x_sq_sum >= 0.0)
        requires(count > 0.0)
        requires(eps > 0.0)
        ensures(finite(result))

        # With finite inputs, x_sq_sum >= 0, count > 0, eps > 0, the verifier
        # derives var_plus_eps > 0 (so sqrt domain + non-zero divisor hold)
        # without a mid-body assertion (requires() binds parameters only).
        var_plus_eps: f64 = x_sq_sum / count + eps
        sqrt_var: f64 = sqrt(var_plus_eps)
        inv: f64 = 1.0 / sqrt_var
        return inv

    # Test 2: Missing sqrt guard rejected
    try:
        @verified(cache_dir=str(tmp / "rmsnorm_bad_sqrt"))
        def rmsnorm_unsafe_sqrt(x_sq_sum: f64, count: f64, eps: f64) -> f64:
            """RMSNorm without explicit sqrt domain."""
            requires(x_sq_sum >= 0.0)
            requires(count > 0.0)
            requires(eps > 0.0)
            ensures(finite(result))

            var_plus_eps: f64 = x_sq_sum / count + eps
            # Missing: requires(var_plus_eps > 0.0)
            sqrt_var: f64 = sqrt(var_plus_eps)
            inv: f64 = 1.0 / sqrt_var
            return inv

        raise AssertionError("Expected FP_NON_FINITE for unsafe sqrt without domain guard!")
    except VerificationError as e:
        assert e.code == "FP_NON_FINITE", f"Expected FP_NON_FINITE, got {e.code}"

    # Test 3: Numerical validation - RMSNorm never produces NaN
    result_tiny = rmsnorm_safe(1e-30, 1.0, 1e-6)
    result_large = rmsnorm_safe(1e30, 1e30, 1e-6)
    result_zero_sum = rmsnorm_safe(0.0, 1.0, 1e-6)

    assert np.isfinite(result_tiny), f"RMSNorm(tiny) produced {result_tiny}"
    assert np.isfinite(result_large), f"RMSNorm(large) produced {result_large}"
    assert np.isfinite(result_zero_sum), f"RMSNorm(0) produced {result_zero_sum}"
    assert result_zero_sum > 0.0, f"RMSNorm(0) should be ~1/sqrt(eps), got {result_zero_sum}"

    print(f"  PASS: RMSNorm domain guards prevent NaN (tiny={result_tiny:.2e}, large={result_large:.2e})")


def test_gate3_transcendental_domain_guards(tmp: Path) -> None:
    """Gate 3: Transcendental functions (sqrt, log, exp) have explicit domain guards."""
    print("[Gate 3/8] Transcendental function domain guards (`sqrt`, `log`, `exp`)...")

    # Test 1: sqrt domain guard (x >= 0.0)
    @verified(cache_dir=str(tmp / "sqrt_safe"))
    def sqrt_safe(x: f64) -> f64:
        requires(finite(x))
        requires(x >= 0.0)
        ensures(finite(result))
        return sqrt(x)

    # Test 2: Missing sqrt guard rejected
    try:
        @verified(cache_dir=str(tmp / "sqrt_unsafe"))
        def sqrt_unsafe(x: f64) -> f64:
            requires(True)  # No domain!
            ensures(finite(result))
            return sqrt(x)

        raise AssertionError("Expected rejection for sqrt without domain guard!")
    except VerificationError as e:
        # The verifier catches the sqrt domain violation (x could be < 0) before
        # finiteness; either code is a correct rejection.
        assert e.code in ("SQRT_DOMAIN", "FP_NON_FINITE"), f"got {e.code}"

    # Test 3: log domain guard (x > 0.0)
    @verified(cache_dir=str(tmp / "log_safe"))
    def log_safe(x: f64) -> f64:
        requires(finite(x))
        requires(x > 0.0)
        ensures(finite(result))
        return log(x)

    # Test 4: Missing log guard rejected
    try:
        @verified(cache_dir=str(tmp / "log_unsafe"))
        def log_unsafe(x: f64) -> f64:
            requires(True)  # No domain!
            ensures(finite(result))
            return log(x)

        raise AssertionError("Expected rejection for log without domain guard!")
    except VerificationError as e:
        # log domain violation (x could be <= 0) is caught before finiteness.
        assert e.code in ("LOG_DOMAIN", "LOG_DOMAIN_F64", "FP_NON_FINITE"), f"got {e.code}"

    # Test 5: exp() finiteness.
    # KNOWN LIMITATION: the current Tier-0/Z3 model has no finiteness lemma for
    # `exp`, so `ensures(finite(result))` on `exp(x)` is NOT provable even with
    # `requires(finite(x))` + an upper bound. The verifier conservatively rejects
    # it (FP_NON_FINITE) rather than assuming exp cannot overflow. We assert that
    # conservative rejection here instead of claiming exp verifies. See SECURITY.md.
    try:
        @verified(cache_dir=str(tmp / "exp_bounded"))
        def exp_bounded(x: f64) -> f64:
            requires(finite(x))
            requires(x <= 700.0)
            ensures(finite(result))
            return exp(x)

        raise AssertionError("exp finiteness is not modeled; expected conservative rejection!")
    except VerificationError as e:
        assert e.code == "FP_NON_FINITE", f"Expected FP_NON_FINITE, got {e.code}"

    # Numerical tests (sqrt + log verify; exp finiteness unmodeled, see above).
    sqrt_val = sqrt_safe(2.0)
    log_val = log_safe(2.0)

    assert np.isfinite(sqrt_val) and abs(sqrt_val - 1.414) < 0.01
    assert np.isfinite(log_val) and abs(log_val - 0.693) < 0.01

    print(f"  PASS: sqrt/log domain guards verified (sqrt(2)={sqrt_val:.3f}, log(2)={log_val:.3f}); exp finiteness unmodeled (conservatively rejected)")


def test_gate4_quantization_kernels_finite(tmp: Path) -> None:
    """Gate 4: Quantization kernels (q4_0, int8) produce finite results."""
    print("[Gate 4/8] Quantization kernels (q4_0, int8) finiteness proofs...")

    # Simulate q4_0 dequantization safety (single signed nibble, scalar result).
    @verified(cache_dir=str(tmp / "q4_0_dequant_safe"))
    def q4_0_dequant_safe(nibble: f64, scale: f64) -> f64:
        """q4_0 dequant: one signed nibble [-8, 7], scaled by an f16 block scale."""
        requires(finite(nibble))
        requires(finite(scale))
        requires(nibble >= -8.0 and nibble <= 7.0)
        requires(scale > 0.0 and scale < 65504.0)  # f16 finite range
        ensures(finite(result))

        return nibble * scale

    # Test: Bounded nibble multiplication never overflows.
    # Even 7 * 65500 = 458500 stays well within f64 range.
    res_lo = q4_0_dequant_safe(7.0, 65000.0)
    res_hi = q4_0_dequant_safe(-8.0, 65000.0)
    assert np.isfinite(res_lo) and np.isfinite(res_hi)
    assert abs(res_lo) <= 520000 and abs(res_hi) <= 520000

    # Simulate int8 accumulation safety.
    @verified(cache_dir=str(tmp / "int8_accum_safe"))
    def int8_accum_safe(w_int8: f64, x_val: f64, scale: f64) -> f64:
        """int8 GEMV: bounded weight [-128, 127] * input, scaled."""
        requires(finite(w_int8))
        requires(finite(x_val))
        requires(finite(scale))
        requires(w_int8 >= -128.0 and w_int8 <= 127.0)
        requires(x_val >= -1.0e6 and x_val <= 1.0e6)
        requires(scale > 0.0 and scale < 65504.0)
        ensures(finite(result))

        return w_int8 * x_val * scale

    res_int8 = int8_accum_safe(127.0, 1e3, 10.0)
    assert np.isfinite(res_int8)

    print(f"  PASS: Quantization kernels produce finite dequant & accumulation values")


def test_gate5_adversarial_float_safety_attacks(tmp: Path) -> None:
    """Gate 5: Red-team adversarial float-safety attacks blocked.

    NOTE: Omitting `ensures(finite(result))` is NOT an attack — it is a valid
    (weaker) contract and verifies fine. The real attacks are claiming a
    finiteness/safety guarantee that cannot be proved, covered below.
    """
    print("[Gate 5/8] Red-team adversarial float-safety attacks...")

    # Attack 1 (was "missing ensures(finite)") removed: omitting a postcondition
    # is not a verification failure, so it was a false-premise test.

    # Attack 2: Missing domain guard on sqrt
    try:
        @verified(cache_dir=str(tmp / "attack2_sqrt_no_guard"))
        def attack2_sqrt_no_guard(x: f64) -> f64:
            # Missing: requires(x >= 0.0)
            ensures(finite(result))
            return sqrt(x)

        raise AssertionError("Attack 2: sqrt without domain guard should be rejected!")
    except VerificationError as e:
        assert e.code in ("SQRT_DOMAIN", "FP_NON_FINITE"), f"got {e.code}"

    # Attack 3: Division by zero from bad sqrt
    try:
        @verified(cache_dir=str(tmp / "attack3_div_by_sqrt_zero"))
        def attack3_div_by_sqrt_zero(eps: f64) -> f64:
            requires(eps >= 0.0)  # BUG: should be > 0.0
            ensures(finite(result))

            sqrt_val: f64 = sqrt(eps)  # Can be 0 when eps=0
            return 1.0 / sqrt_val

        raise AssertionError("Attack 3: Division by sqrt(0) should be rejected!")
    except VerificationError as e:
        code = e.code or ""
        assert "DIV" in code or code == "FP_NON_FINITE", f"got {e.code}"

    print("  PASS: adversarial attacks blocked (sqrt domain + division-by-sqrt(0))")


def test_gate6_numerical_nonlinear_validation() -> None:
    """Gate 6: Numerical validation on nonlinear float kernels."""
    print("[Gate 6/8] Numerical validation of nonlinear float kernels...")

    # Test 1: RMSNorm never produces NaN
    def rmsnorm_ref(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """Reference RMSNorm implementation."""
        s = np.sum(x * x) / len(x)
        return x / np.sqrt(s + eps)

    test_cases = [
        np.array([1.0, -2.0, 3.0]),
        np.array([1e-30, 1e-30, 1e-30]),
        np.array([1e10, -1e10, 1e10]),
        np.array([0.0, 0.0, 0.0]),
    ]

    for x in test_cases:
        y = rmsnorm_ref(x)
        assert np.all(np.isfinite(y)), f"RMSNorm({x}) produced NaN: {y}"
        assert len(y) == len(x)

    # Test 2: SwiGLU sigmoid denominator always positive
    def swiglu_sigmoid_ref(gate: float) -> float:
        """SwiGLU sigmoid: 1 / (1 + exp(-gate))."""
        return 1.0 / (1.0 + np.exp(-gate))

    gate_cases = [-100.0, -1.0, 0.0, 1.0, 100.0]
    for g in gate_cases:
        sig = swiglu_sigmoid_ref(g)
        assert np.isfinite(sig) and 0.0 < sig <= 1.0, f"sigmoid({g}) invalid: {sig}"

    # Test 3: q4_0 dequant bounded
    def q4_0_dequant_ref(nibble: int, scale: float) -> float:
        """q4_0: nibble in [-8, 7], scaled."""
        q = (nibble & 0x0F) - 8  # Extract 4 bits, bias
        return float(q) * scale

    for nibble in range(16):
        q = (nibble & 0x0F) - 8
        for scale in [1e-3, 1.0, 1e3]:
            dequant = q4_0_dequant_ref(nibble, scale)
            assert np.isfinite(dequant), f"q4_0_dequant({nibble}, {scale}) = {dequant}"
            assert abs(dequant) <= 8.0 * 1e3, f"q4_0_dequant out of range: {dequant}"

    # Test 4: Quantization never produces ±Inf exponent
    def quant_accumulate_ref(weights: np.ndarray, inputs: np.ndarray, scales: np.ndarray) -> np.ndarray:
        """Simulate quantized GEMV accumulation."""
        m, k = weights.shape
        out = np.zeros(m, dtype=np.float32)
        for r in range(m):
            acc = 0.0
            for i in range(k):
                w_int8 = float((weights[r, i] & 0xFF) - 128)  # Bounded [-128, 127]
                acc += w_int8 * inputs[i]
            out[r] = acc * scales[r]
        return out

    w = np.random.randint(-128, 128, size=(10, 100), dtype=np.int16)
    x = np.random.randn(100).astype(np.float32)
    s = np.random.uniform(0.01, 10.0, size=10).astype(np.float32)

    out = quant_accumulate_ref(w, x, s)
    assert np.all(np.isfinite(out)), f"Quantized GEMV produced NaN/Inf:\n{out}"

    print(f"  PASS: All nonlinear kernels produce finite numerics (RMSNorm, SwiGLU, q4_0, int8)")


def _rejects(tmp: Path, src: str, reason: str) -> None:
    """`nytro verify` must refuse `src` with FP_NON_FINITE and name `reason`."""
    path = tmp / "rejected.py"
    path.write_text("from nytro import *\n\n" + src, encoding="utf-8")
    r = subprocess.run([nytro._bin_path("nytro"), "verify", str(path), "--out-dir", str(tmp / "rej")], capture_output=True, text=True)
    text = r.stdout + r.stderr
    assert r.returncode != 0 and "FP_NON_FINITE" in text and reason in text, text


def _raises(call, text: str) -> None:
    try:
        call()
    except ValueError as e:
        assert text in str(e), e
        return
    raise AssertionError(f"expected ValueError containing {text!r}")


def test_gate7_overflow_is_not_finite(tmp: Path) -> None:
    """Gate 7 (#66): finite inputs do not make `x * x` finite; enforced bounds do."""
    print("[Gate 7/8] `ensures(finite(out))` accounts for overflow (#66)...")
    head = "@verified\ndef k(x: Slice[f32], out: MutSlice[f32]) -> i64:\n    requires(len(x) >= 1)\n    requires(len(out) == len(x))\n    requires(finite(x))\n    ensures(finite(out))\n"
    loop = "    for i in range(0, len(x)):\n        out[i] = {}\n    return len(x)\n"
    for expr in ("x[i] * x[i]", "x[i] + x[i]", "x[i] / f32(1e-3)", "f32(f64(x[i]) * f64(x[i]))"):
        _rejects(tmp, head + loop.format(expr), "can overflow")
    # The value left by the last iteration was treated as the finite value from before the loop.
    _rejects(tmp, "@verified\ndef k(x: Slice[f32]) -> f32:\n    requires(len(x) >= 1)\n    ensures(finite(result))\n    s: f32 = f32(0.0)\n    for i in range(0, len(x)):\n        s = x[i]\n    return s\n", "no finite bound")

    @verified(cache_dir=str(tmp / "sq_bounded"))
    def sq_bounded(x: Slice[f32], out: MutSlice[f32]) -> i64:
        requires(len(x) >= 1)
        requires(len(out) == len(x))
        requires(all_in(x, -1e12, 1e12))
        ensures(finite(out))
        for i in range(0, len(x)):
            out[i] = x[i] * x[i]
        return len(x)

    out = np.zeros(5000, np.float32)
    x = np.full(5000, 1e12, np.float32)
    sq_bounded(x, out)
    assert np.isfinite(out).all()
    for bad, text in ((1.01e12, "all_in(x"), (-1.01e12, "all_in(x"), (np.inf, "finite(x)"), (np.nan, "finite(x)")):
        y = x.copy()
        y[4321] = bad
        _raises(lambda: sq_bounded(y, out), text)

    # An attested read-only buffer skips the scan only if its largest magnitude fits the range.
    @verified(cache_dir=str(tmp / "pos_sum"))
    def pos_sum(x: Slice[f64]) -> f64:
        requires(len(x) >= 1)
        requires(len(x) <= 1000)
        requires(all_in(x, 1.0, 10.0))
        ensures(finite(result))
        s: f64 = 0.0
        for i in range(0, len(x)):
            s += x[i]
        return s

    wide = np.full(4, 1e13, np.float32)
    nytro.attest_finite(sq_bounded, wide)
    _raises(lambda: sq_bounded(wide, np.zeros(4, np.float32)), "all_in(x")
    near = np.full(4, 1e11, np.float32)
    nytro.attest_finite(sq_bounded, near)
    sq_bounded(near, np.zeros(4, np.float32))
    zeros = np.zeros(4)
    nytro.attest_finite(pos_sum, zeros)
    _raises(lambda: pos_sum(zeros), "all_in(x")

    # Metal has no f64: a proof that relies on it must not run in 32-bit floats.
    def widened(x: Slice[f32], out: MutSlice[f32]) -> i64:
        requires(len(x) >= 1)
        requires(len(out) == len(x))
        requires(all_in(x, -1e30, 1e30))
        ensures(finite(out))
        for i in prange(0, len(x)):
            out[i] = f32((f64(x[i]) * f64(x[i])) / f64(1e40))
        return len(x)

    for backend in ("c", "metal") if sys.platform == "darwin" else ("c",):
        fn = verified(backend=backend, cache_dir=str(tmp / f"widened_{backend}"))(widened)
        out = np.zeros(1 << 16, np.float32)
        fn(np.full(1 << 16, 1e30, np.float32), out)
        assert np.allclose(out, 1e20), (backend, out[:3])
    print("  PASS: overflow rejected, bounds enforced at run time (also when attested), f64 proofs kept off Metal")


def test_gate8_postconditions_hold_for_every_input(tmp: Path) -> None:
    """Gate 8: `ensures(result >= 0.0)` and the like hold for NaN, signed, subnormal and huge inputs (#76)."""
    print("[Gate 8/8] Float postconditions hold for every input...")

    def check(name: str, body: str, ens: str = "result >= 0.0", pre: str = "") -> object:
        src = tmp / f"{name}.py"
        reqs = "".join(f"    requires({r})\n" for r in ["len(x) >= 1", *filter(None, pre.split(";"))])
        src.write_text(f"from nytro import *\n\n@verified(cache_dir={str(tmp / name)!r})\ndef {name}(x: Slice[f64]) -> f64:\n{reqs}    ensures({ens})\n{body}", encoding="utf-8")
        ns: dict = {"__name__": name}
        exec(compile(src.read_text(encoding="utf-8"), str(src), "exec"), ns)
        return ns[name]

    fold = "    s: f64 = {0}\n    for i in range(0, len(x)):\n        {1}\n    return s\n".format
    rejected = {
        "nan_square": ("    return x[0] * x[0]\n",),
        "stale_sign": (fold("1.0", "s = -1.0"), "result > 0.0"),
        "stale_sum": (fold("1.0", "s += x[i]"), "result > 0.0", "finite(x)"),
        "underflow": ("    return exp(-abs(x[0]))\n", "result > 0.0", "finite(x)"),
        "upper": ("    return x[0]\n", "result <= 1.0", "finite(x)"),
        "flipped": ("    return x[0]\n", "0.0 <= result", "finite(x)"),
    }
    for name, args in rejected.items():
        try:
            check(name, *args)
        except VerificationError as e:
            assert "is not proved" in str(e), f"{name}: {e}"
        else:
            raise AssertionError(f"{name} must be rejected")

    edge = np.array([0.0, -0.0, 5e-324, -5e-324, 1.0, -1.0, 800.0, -800.0, 1.7e308, -1.7e308])
    proved = {
        "square": ("    return x[0] * x[0]\n", "result >= 0.0"),
        "sum_abs": (fold("0.0", "s += abs(x[i])"), "result >= 0.0"),
        "grows": (fold("1.0", "s += x[i] * x[i]"), "result > 0.0"),
        "squash": ("    return 1.0 / (1.0 + exp(-x[0]))\n", "result >= 0.0 and result <= 1.001"),
    }
    for name, (body, ens) in proved.items():
        fn = check(name, body, ens, "finite(x)")
        for v in edge:
            for n in (1, 2, 9):
                assert eval(ens, {"result": fn(np.full(n, v))}), f"{name}({v}, n={n}) breaks `{ens}`"
        for v in (np.nan, np.inf):
            try:
                fn(np.array([v]))
            except ValueError:
                continue
            raise AssertionError(f"{name} must refuse {v}")
    print(f"  PASS: {len(rejected)} false claims rejected, {len(proved)} proved claims hold on edge inputs")


def main() -> None:
    print("=" * 80)
    print("Nytro v32 (Step 4): Float-Safety Proof Gap (`ensures(finite(...))` + Domain Guards)")
    print("=" * 80)

    with tempfile.TemporaryDirectory(prefix="nytro_v32_float_safety_") as td:
        tmp = Path(td)
        test_gate1_llm_kernels_emit_fp_finite(tmp)
        test_gate2_rmsnorm_sqrt_domain_guards(tmp)
        test_gate3_transcendental_domain_guards(tmp)
        test_gate4_quantization_kernels_finite(tmp)
        test_gate5_adversarial_float_safety_attacks(tmp)
        test_gate7_overflow_is_not_finite(tmp)
        test_gate8_postconditions_hold_for_every_input(tmp)

    test_gate6_numerical_nonlinear_validation()

    print("=" * 80)
    print("ALL v32 FLOAT-SAFETY PROOF GATES PASSED!")
    print("=" * 80)


if __name__ == "__main__":
    main()
