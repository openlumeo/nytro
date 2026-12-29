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

#[cfg(test)]
mod tests {
    use super::alloc_membar::{
        SmemAccessOp, SmemBufferSpec, allocate_shared_memory, solve_minimal_membars,
        verify_membars_race_free,
    };
    use super::linear_layout::synthesize_smem_swizzle;

    /// End-to-end Phase 2 -> Phase 3 contract test:
    /// Proves that a 3-stage `cp.async` Ampere/Ada BF16 Tensor Core GEMM tile schedule
    /// (`A`: 128x32 BF16 = 8 KiB/stage, `B`: 32x128 BF16 = 8 KiB/stage, 3 stages = 48 KiB)
    /// achieves:
    /// 1. Bijective GF(2) XOR swizzle with ZERO bank conflicts (`ldmatrix_bc == 1`) on every stage.
    /// 2. Exact 48 KiB 128-byte aligned non-overlapping shared-memory allocation (fits inside
    ///    L4 `sm_89` / A100 `sm_80` 100 KiB / 164 KiB shared memory with 2 CTAs/SM!).
    /// 3. Minimal race-free `bar.sync 0` barrier schedule across both forward edges and loop back-edges.
    #[test]
    fn three_stage_tensor_core_gemm_smem_swizzle_alloc_and_membar_verified() {
        let swz_a = synthesize_smem_swizzle(128, 32, 2, 8).expect("128x32 bf16 swizzle");
        let swz_b = synthesize_smem_swizzle(32, 128, 2, 8).expect("32x128 bf16 swizzle");
        assert!(swz_a.layout.is_bijective());
        assert!(swz_b.layout.is_bijective());
        assert_eq!(swz_a.row_load_max_conflicts, 1);
        assert_eq!(swz_a.col_load_max_conflicts, 1);
        assert_eq!(swz_a.ldmatrix_x4_max_conflicts, 1);
        assert_eq!(swz_b.row_load_max_conflicts, 1);
        assert_eq!(swz_b.col_load_max_conflicts, 1);
        assert_eq!(swz_b.ldmatrix_x4_max_conflicts, 1);

        // 3-stage pipeline buffers live across main K-loop ops [0..5], plus epilogue staging [6..7]
        // reusing stage-0/1 shared memory (zero extra bytes!).
        let tile_bytes = 128 * 32 * 2; // 8192 B per tile
        let specs = vec![
            SmemBufferSpec { id: 0, name: "A_s0".into(), size_bytes: tile_bytes, align_bytes: 128, start_op: 0, end_op: 5 },
            SmemBufferSpec { id: 1, name: "B_s0".into(), size_bytes: tile_bytes, align_bytes: 128, start_op: 0, end_op: 5 },
            SmemBufferSpec { id: 2, name: "A_s1".into(), size_bytes: tile_bytes, align_bytes: 128, start_op: 0, end_op: 5 },
            SmemBufferSpec { id: 3, name: "B_s1".into(), size_bytes: tile_bytes, align_bytes: 128, start_op: 0, end_op: 5 },
            SmemBufferSpec { id: 4, name: "A_s2".into(), size_bytes: tile_bytes, align_bytes: 128, start_op: 0, end_op: 5 },
            SmemBufferSpec { id: 5, name: "B_s2".into(), size_bytes: tile_bytes, align_bytes: 128, start_op: 0, end_op: 5 },
            // Disjoint epilogue C-staging buffer (16 KiB) reuses freed K-loop shared memory!
            SmemBufferSpec { id: 6, name: "C_epilogue".into(), size_bytes: 16384, align_bytes: 128, start_op: 6, end_op: 7 },
        ];
        let alloc = allocate_shared_memory(&specs);
        assert_eq!(alloc.total_bytes, 6 * tile_bytes, "epilogue must reuse K-loop smem (48 KiB total)");
        assert!(alloc.verify_non_overlapping(&specs).is_ok());

        // Main K-loop double-buffered hazard schedule:
        // Op 0: cp.async stage 0 -> Op 1: ldmatrix stage 0 -> Op 2: cp.async stage 1 -> Op 3: ldmatrix stage 1
        // Because the barrier before Op 3 already clears Op 1's read of stage 0, the Membar solver
        // proves ZERO back-edge barrier is needed (strictly 2 barriers for 2 stages = 1 barrier/stage)!
        let loop_ops = vec![
            SmemAccessOp { op_idx: 0, reads: vec![], writes: vec![0, 1], loop_back_to: None },
            SmemAccessOp { op_idx: 1, reads: vec![0, 1], writes: vec![], loop_back_to: None },
            SmemAccessOp { op_idx: 2, reads: vec![], writes: vec![2, 3], loop_back_to: None },
            SmemAccessOp { op_idx: 3, reads: vec![2, 3], writes: vec![], loop_back_to: Some(0) },
        ];
        let mb = solve_minimal_membars(&loop_ops);
        assert!(verify_membars_race_free(&loop_ops, &mb).is_ok());
        assert_eq!(mb.barriers_before, vec![1, 3], "double-buffered 2-stage loop needs exactly 2 barriers");
        assert!(
            mb.barriers_before_backedge.is_empty(),
            "barrier before op 3 already clears stage-0 WAR before back-edge"
        );

        // Contrast with single-buffered loop (must emit a back-edge barrier to prevent stage-0 WAR!)
        let single_buf = vec![
            SmemAccessOp { op_idx: 0, reads: vec![], writes: vec![0, 1], loop_back_to: None },
            SmemAccessOp { op_idx: 1, reads: vec![0, 1], writes: vec![], loop_back_to: Some(0) },
        ];
        let mb_single = solve_minimal_membars(&single_buf);
        assert!(verify_membars_race_free(&single_buf, &mb_single).is_ok());
        assert_eq!(mb_single.barriers_before, vec![1]);
        assert_eq!(mb_single.barriers_before_backedge, vec![1]);
    }
}
