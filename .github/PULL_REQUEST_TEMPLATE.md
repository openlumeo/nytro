## Summary
Describe what changed and why.

## Verification Checklist
- [ ] `cargo test --workspace` passes with zero warnings
- [ ] `python3 scripts/run_ci.py` passes all stages
- [ ] `python3 benchmarks/test_v19_smt_cuda.py --require-smt` passes live Z3 `unsat`
- [ ] `python3 benchmarks/test_v27_security_hardening.py` passes all red-team security gates
- [ ] If TCB (`crates/pyrattle-checker` or `crates/pyrattle-runtime`) was touched, adversarial negative tests were added
