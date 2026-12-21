# PyRattle Security Report

**Report date:** 2026-12-22
**Audited revision:** `main` (released as v1.8.0 → actively advancing toward v2.0.0)
**Method:** Parallel multi-agent audit (7 dimensions), followed by manual verification of every claim against the committed code and a live run of the full CI gate.

> **Read this first.** An earlier draft of this file (produced by an automated
> audit + fix workflow) overstated both the vulnerabilities found and the fixes
> applied. This version corrects the record. Where the automated run claimed to
> "fix" something, the hardening was in almost all cases **already committed** in
> the repository; and three of the four security test files it added did **not
> actually pass** until repaired by hand. The findings below reflect the verified
> state of the code, not the workflow's self-report.

---

## 1. Executive Summary

PyRattle's committed code is already well-hardened. The zero-dependency
architecture, constant-time cryptographic comparison, OIDC/PEP 740 release
pipeline, and the independent `pyrattle-check` TCB are genuinely in place and
verified. There are **no launch-blocking vulnerabilities**.

The one real correction made during this review was to the MCP `is_safe_path()`
guard, and the only substantive open security *limitation* is a formal one: the
verifier cannot prove finiteness of `exp(...)` (documented below). Overall
posture is solid; the gaps are about proof completeness and test hygiene, not
exploitable holes.

| Area | State (verified) | Risk |
|------|------------------|------|
| Supply chain (0 external deps) | Confirmed: Cargo.lock std-only; wheel self-contained | LOW |
| Constant-time hash compare | Already committed in `lib.rs` + `__init__.py` | LOW |
| MCP path traversal | `is_safe_path()` present; corrected this review (see §3.1) | LOW |
| Prometheus label injection | `escape_prometheus_label()` present + now genuinely tested | LOW |
| Float-safety proofs (`FP_FINITE`) | Real on shipped kernels; `exp` finiteness unmodeled | MEDIUM |
| Release pipeline (OIDC, rustup pin, SBOM) | Already committed in `release.yml` | LOW |
| TCB soundness | `pyrattle-check` lockstep witness binder; 32-attack red-team passes | LOW |

---

## 2. What the automated workflow got wrong (correction of record)

Honesty requires documenting this, because the prior report is in git history:

1. **"Fixes applied" were already present.** `constant_time_compare`,
   `hmac.compare_digest`, `escape_prometheus_label`, the `dtolnay/rust-toolchain`
   pin, SBOM generation, and a correct `is_safe_path` were all already in `HEAD`
   before the fix workflow ran. The workflow re-described existing committed code
   as newly authored work.

2. **The original audit over-reported severity.** HIGH-1 ("timing attack via
   `String::==`") and MEDIUM-1 ("path traversal") were described as live
   vulnerabilities, but the committed code already mitigated both.

3. **The fix workflow introduced a regression.** It overwrote the good
   `is_safe_path` with a version that rejected *all absolute paths*, which broke
   every legitimate build — the CI gate failed at the Agent-Loop stage because
   the MCP `out_dir` is an absolute path by contract. This review reverted it to
   the correct logic (reject `..`, allow absolute).

4. **3 of 4 added security tests did not pass as written.** They imported a
   nonexistent Python module, used a pytest layout the gate never executes, and
   asserted a float guarantee the verifier cannot prove. All three were repaired
   this review and now pass under `python3 <script>` (how the gate runs them).

---

## 3. Findings

### 3.1 Corrected: MCP `is_safe_path()` (MEDIUM-1)

**File:** `crates/pyrattle-cli/src/bin/pyrattle_mcp.rs`

The guard now rejects empty paths and any `..` parent-directory component (which
blocks the documented `../../../../etc/passwd` vector and `..`-based symlink
escapes), while **allowing absolute paths**. Absolute paths are required by the
trusted caller: the `pyrattle` Python JIT layer, the CLI, and CI all pass
absolute `out_dir` / cert / pyvir paths (e.g. `<repo>/build/jit_cache`,
`~/.cache/pyrattle`).

**Residual (accepted):** an absolute path pointing outside a project (e.g.
`/etc/passwd`) is not rejected. The MCP server is localhost-only over stdio; a
caller able to send it absolute paths already has local-user privileges. This is
accepted at MEDIUM on the current threat model. If the MCP server is ever exposed
beyond localhost, add an allow-list of permitted base directories.

### 3.2 Open limitation: `exp(...)` finiteness not provable (MEDIUM-2)

The Tier-0/Z3 model has no finiteness lemma for `exp`, so
`ensures(finite(result))` over `exp(x)` is **not provable** even with
`requires(finite(x))` and an upper bound — the verifier conservatively rejects
it. This is sound (it never claims a guarantee it cannot prove) but incomplete.
`sqrt` and `log` finiteness *are* provable with domain guards. The
`test_v32_float_safety_proofs.py` suite asserts this conservative rejection
rather than pretending `exp` verifies.

**Recommendation:** add a conservative `exp` overflow lemma (bound the output
given `x <= ln(FLT_MAX)`) in `verifier.rs` so bounded `exp` kernels can carry a
proven `FP_FINITE`. Until then, `exp`-based kernels ship without a machine-checked
finiteness postcondition.

### 3.3 Confirmed strengths (no action)

- **Zero external dependencies** — Rust `std`-only (`Cargo.lock`), Python
  stdlib-only core; wheel is self-contained.
- **Constant-time hash comparison** — `constant_time_compare` (XOR-accumulate, no
  early exit) in the checker; `hmac.compare_digest` on the Python pre-`dlopen`
  path. Verified by `test_security_timing_attack.py` against the real
  `pyrattle-check` binary (valid pair verifies; any 1-nibble digest tamper is
  rejected).
- **Prometheus escaping** — `escape_prometheus_label()` escapes `\`, `"`, `\n`;
  verified against live `format_prometheus_metrics()` with an injected manifest.
- **Release pipeline** — OIDC Trusted Publishing (no static tokens), PEP 740
  attestations, `dtolnay/rust-toolchain@stable` pin, CycloneDX SBOM + PROVENANCE.
- **TCB** — `pyrattle-check` lockstep PyVIR witness binder; SHA-256 binding;
  32-attack red-team (`test_tcb_completeness.py`) passes in the gate.

---

## 4. Verification Performed

- **Manual git diff** of every claimed fix against `HEAD` (to separate real
  changes from pre-existing code).
- **Full CI gate** (`scripts/run_ci.py`) run end-to-end; the real `run_ci.py`
  exit code was inspected (not a wrapper's), and the log checked for any
  `FAIL`/`Traceback` — the sole match is an expected `[TERMINATION_FAIL] OK`
  rejection test.
- **Each security test run individually** and confirmed `exit 0` after repair.
- **`cargo check --workspace --all-targets`** clean; release binaries rebuilt.

The four security suites are now registered in `scripts/run_ci.py` so they gate
future changes.

---

## 5. Recommendations

**Before PyPI launch:** none blocking. Optionally add the `exp` finiteness lemma
(§3.2) if any shipped kernel needs a proven `exp` postcondition.

**Post-launch hardening:**
- MCP base-directory allow-list *if* the server is ever exposed beyond localhost.
- `exp` overflow lemma in `verifier.rs` to close the `FP_FINITE` gap.
- Treat automated audit/fix reports as unverified until each claim is checked
  against the code and the gate — this review is a case study in why.

**Long-term (v2.0+):** certified translation validation (PyVIR → C11) and a
formally verified TCB (Lean 4) as already outlined in the PRD roadmap.

---

*Prepared by manual verification on top of a multi-agent audit. Every claim here
was checked against the committed code and a live gate run.*
