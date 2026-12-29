//! Triton-Inspired Formally-Verified GPU Compiler Passes (`v3.7.0` Phase 2).
//!
//! Three zero-dependency, mathematically verified GPU lowering analyses:
//! 1. `axis_info`: Static contiguity, divisibility, and constancy lattice analysis
//!    over verified `PyVIR` index expressions + `requires(...)` contracts, selecting
//!    provably-safe 128-bit vector loads/stores (`v4.f32`, `v4.u32` = 8x `bf16`/`f16`,
//!    `v2.f64`).
//! 2. `linear_layout`: GF(2) `LinearLayout` binary matrix algebra + exact 35-line
//!    `f2_rref_small` Gauss-Jordan solver + bank-conflict-free shared-memory XOR
//!    swizzle synthesis and bijectivity proof verification.
//! 3. `alloc_membar`: Shared-memory interval-graph `Allocation` (offset assignment +
//!    non-overlap proof) and minimal `bar.sync 0` (`Membar`) RAW/WAR/WAW cut solver
//!    with loop back-edge hazard verification.

pub mod alloc_membar;
pub mod axis_info;
pub mod linear_layout;
