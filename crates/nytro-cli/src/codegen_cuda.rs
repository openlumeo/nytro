//! Zero-Dependency Dynamic `libcuda` (`--backend cuda`) PTX 8.0 Code Generator & Runtime (`v2.9.0`).
//!
//! Lowers formally-verified frozen `PyVIR` (`gpu_grid`, 1D/2D/3D `prange` race-free LLM kernels) into:
//! 1. **Strictly 7-bit ASCII NVIDIA PTX 8.0 (`sm_80`, forward-compatible with Ada `sm_89` / Hopper `sm_90`)**
//!    covering 13+ verified LLM & ML kernels:
//!    - `rmsnorm_2d_f32` (128-thread 4-warp shared-mem reduction + `rsqrt.approx.f32`)
//!    - `add_bias_2d_f32` (2D row-broadcast bias add)
//!    - `q4_0_gemv_f32` (128-thread vectorized `ld.global.u32` + `bfe.u32` + `ld.global.v4.f32`)
//!    - `q4_0_gemm_f32` (128-thread multi-token prefill/batched decode 4-bit GEMM)
//!    - `q4_0_gate_up_swiglu_gemv_f32` (128-thread fused Gate + Up + SwiGLU decode GEMV)
//!    - `q4_0_qkv_gemv_f32` (128-thread fused Q + K + V decode GEMV)
//!    - `q8_0_gemv_f32` (128-thread vectorized `ld.global.u32` + `bfe.s32` + `ld.global.v4.f32`)
//!    - `q6_k_gemv_f32` (128-thread bit-exact 6-bit `Q6_K` superblock GEMV)
//!    - `rope_3d_pos_f32` (position-offset NeoX half-split 3D RoPE)
//!    - `kv_cache_append_3d_f32` (zero-copy static 3D KV-cache append)
//!    - `flash_attn_gqa_decode_f32` (warp-parallel shared-mem online-softmax GQA FlashAttention-2 decode)
//!    - General 1D `f32`/`f64` kernels (`swiglu_f32`, `vec_add_scaled_f32`, `gpu_swiglu`, `gpu_axpy_relu`, etc.)
//! 2. **Zero-CUDA-SDK Dynamic `libcuda` Driver API C11 Runtime (`<dlfcn.h>`)** fused into the
//!    CPython `abi3` `.abi3.so` extension:
//!    - Probes `NYTRO_CUDA_LIB` -> `libcuda.so.1` -> `libcuda.so` at runtime.
//!    - Reuses active CUDA context via `cuCtxGetCurrent` (e.g. alongside PyTorch CUDA) or creates one.
//!    - Captures exact driver JIT error diagnostics via `CU_JIT_ERROR_LOG_BUFFER`.
//!    - Persistent VRAM buffer pinning (`__nytro_cuda_pin__`, `__nytro_cuda_pin_device__`,
//!      `__nytro_cuda_upload__`, `__nytro_cuda_readback__`, `__nytro_cuda_unpin_all__`)
//!      for zero per-token PCIe weight transfers, plus deferred-sync batching (`__nytro_cuda_batch_begin__` /
//!      `__nytro_cuda_batch_end__`) and cached `CUfunction` handles.
//!    - Falls back transparently to the identically-verified C11 CPU kernel (`nytro_cpu_fn_*`) on
//!      hosts without an NVIDIA GPU.

use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use nytro_checker::sha256::sha256_hex;

use crate::ptx_entry::{CudaTuning, PdlPatch};
use nytro_checker::ptx_audit::{PtxStackAudit, require_zero_local_stack};
use crate::pyvir::{BinOp, ElemTy, Expr, Function, Module, Stmt, Ty, UnaryOp};

#[path = "codegen_cuda_general.rs"]
mod general;
#[path = "codegen_cuda_tensorcore.rs"]
pub(crate) mod tensorcore;
#[path = "codegen_cuda_hopper.rs"]
pub(crate) mod hopper;
#[path = "codegen_cuda_fp8.rs"]
pub(crate) mod fp8;
#[path = "codegen_cuda_flashattn.rs"]
mod flashattn;
#[path = "codegen_cuda_flashattn_bwd.rs"]
mod flashattn_bwd;

#[derive(Clone, Debug)]
enum CudaKernelKind {
    Kernel1D,
    GeneralStructured(general::GeneralCudaPlan),
    TensorCoreGemm(tensorcore::TensorCoreGemmPlan),
    TensorCoreFlashAttn(flashattn::TensorCoreFlashAttnPlan),
    TensorCoreFlashAttnBwd(flashattn_bwd::TensorCoreFlashAttnBwdPlan),
    TensorCoreFp8Gemm(fp8::TensorCoreFp8GemmPlan),
    RmsNorm2D {
        x_buf: String,
        w_buf: String,
        out_buf: String,
        eps_var: String,
    },
    AddBias2D {
        x_buf: String,
        b_buf: String,
        out_buf: String,
    },
    RowSoftmax2D {
        x_buf: String,
        out_buf: String,
    },
    Q4_0Gemv {
        w_buf: String,
        scales_buf: String,
        x_buf: String,
        out_buf: String,
    },
    Q4_0Gemm {
        x_buf: String,
        w_buf: String,
        scales_buf: String,
        out_buf: String,
    },
    Q4_0GateUpSwigluGemv {
        wg_buf: String,
        sg_buf: String,
        wu_buf: String,
        su_buf: String,
        x_buf: String,
        out_buf: String,
    },
    Q4_0QkvGemv {
        wq_buf: String,
        sq_buf: String,
        wk_buf: String,
        sk_buf: String,
        wv_buf: String,
        sv_buf: String,
        x_buf: String,
        qo_buf: String,
        ko_buf: String,
        vo_buf: String,
    },
    Q4_0GateUpSwigluGemm {
        x_buf: String,
        wg_buf: String,
        sg_buf: String,
        wu_buf: String,
        su_buf: String,
        out_buf: String,
    },
    Q4_0QkvGemm {
        x_buf: String,
        wq_buf: String,
        sq_buf: String,
        wk_buf: String,
        sk_buf: String,
        wv_buf: String,
        sv_buf: String,
        qo_buf: String,
        ko_buf: String,
        vo_buf: String,
    },
    Q8_0Gemv {
        w_buf: String,
        scales_buf: String,
        x_buf: String,
        out_buf: String,
    },
    Q8_0Gemm {
        x_buf: String,
        w_buf: String,
        scales_buf: String,
        out_buf: String,
    },
    Q4KGemv {
        w_buf: String,
        scales_buf: String,
        mins_buf: String,
        x_buf: String,
        out_buf: String,
    },
    Q4KGemm {
        x_buf: String,
        w_buf: String,
        scales_buf: String,
        mins_buf: String,
        out_buf: String,
    },
    Q4KGateUpSwigluGemv {
        wg_buf: String,
        sg_buf: String,
        mg_buf: String,
        wu_buf: String,
        su_buf: String,
        mu_buf: String,
        x_buf: String,
        out_buf: String,
    },
    Q4KGateUpSwigluGemm {
        x_buf: String,
        wg_buf: String,
        sg_buf: String,
        mg_buf: String,
        wu_buf: String,
        su_buf: String,
        mu_buf: String,
        out_buf: String,
    },
    Q4KQkvGemv {
        wq_buf: String,
        sq_buf: String,
        mq_buf: String,
        wk_buf: String,
        sk_buf: String,
        mk_buf: String,
        wv_buf: String,
        sv_buf: String,
        mv_buf: String,
        x_buf: String,
        qo_buf: String,
        ko_buf: String,
        vo_buf: String,
    },
    Q4KQkvGemm {
        x_buf: String,
        wq_buf: String,
        sq_buf: String,
        mq_buf: String,
        wk_buf: String,
        sk_buf: String,
        mk_buf: String,
        wv_buf: String,
        sv_buf: String,
        mv_buf: String,
        qo_buf: String,
        ko_buf: String,
        vo_buf: String,
    },
    Q6KGemv {
        wql_buf: String,
        wqh_buf: String,
        scales_buf: String,
        x_buf: String,
        out_buf: String,
    },
    Q6KGemm {
        x_buf: String,
        wql_buf: String,
        wqh_buf: String,
        scales_buf: String,
        out_buf: String,
    },
    BatchedRopeKvAppend {
        q_buf: String,
        k_buf: String,
        v_buf: String,
        cos_buf: String,
        sin_buf: String,
        sids_buf: String,
        pos_buf: String,
        qrot_buf: String,
        kpool_buf: String,
        vpool_buf: String,
        nh_var: String,
        nkvh_var: String,
        hd_var: String,
        maxslots_var: String,
    },
    BatchedFlashAttnGqaDecode {
        q_buf: String,
        kpool_buf: String,
        vpool_buf: String,
        sids_buf: String,
        pos_buf: String,
        att_buf: String,
        nh_var: String,
        nkvh_var: String,
        kvg_var: String,
        hd_var: String,
        maxslots_var: String,
        scale_var: String,
    },
    FlashAttnGqaTreeKvCache {
        q_buf: String,
        k_buf: String,
        v_buf: String,
        mask_buf: String,
        out_buf: String,
        kv_groups_var: String,
        past_len_var: String,
        scale_var: String,
    },
    KvCacheAppendQ8_0_3D {
        src_buf: String,
        dst_q8_buf: String,
        dst_s_buf: String,
        past_var: String,
    },
    FlashAttnGqaDecodeQ8_0 {
        q_buf: String,
        kq8_buf: String,
        ks_buf: String,
        vq8_buf: String,
        vs_buf: String,
        out_buf: String,
        kv_groups_var: String,
        cache_len_var: String,
        scale_var: String,
    },
    Rope3DPos {
        q_buf: String,
        cos_buf: String,
        sin_buf: String,
        out_buf: String,
        past_var: String,
    },
    KvCacheAppend3D {
        src_buf: String,
        cache_buf: String,
        past_var: String,
    },
    FlashAttnGqaDecode {
        q_buf: String,
        k_buf: String,
        v_buf: String,
        out_buf: String,
        kv_groups_var: String,
        cache_len_var: String,
        scale_var: String,
    },
    FlashAttnGqaKvCache {
        q_buf: String,
        k_buf: String,
        v_buf: String,
        out_buf: String,
        kv_groups_var: String,
        past_len_var: String,
        scale_var: String,
    },
    Transpose01_3D {
        x_buf: String,
        out_buf: String,
    },
    BlackScholesChainF64 {
        spots_buf: String,
        strikes_buf: String,
        rates_buf: String,
        times_buf: String,
        sigmas_buf: String,
        out_price_buf: String,
        out_delta_buf: String,
    },
    MonteCarloGbmF64 {
        out_losses_buf: String,
        s0_var: String,
        mu_var: String,
        sigma_var: String,
        horizon_var: String,
        seed_var: String,
    },
    CutCrossEntropyFwd {
        hidden_buf: String,
        weight_buf: String,
        targets_buf: String,
        losses_buf: String,
        lse_buf: String,
        ignore_var: String,
    },
    CutCrossEntropyBwdDh {
        hidden_buf: String,
        weight_buf: String,
        targets_buf: String,
        lse_buf: String,
        dloss_buf: String,
        d_hidden_buf: String,
        ignore_var: String,
    },
    CutCrossEntropyBwdDw {
        hidden_buf: String,
        weight_buf: String,
        targets_buf: String,
        lse_buf: String,
        dloss_buf: String,
        d_weight_buf: String,
        ignore_var: String,
    },
    RelL1ReduceF32 {
        elem: ElemTy,
        cur_buf: String,
        prev_buf: String,
        out_buf: String,
    },
    CosineL2ReduceF32 {
        a_buf: String,
        b_buf: String,
        out_buf: String,
    },
    MeanVarReduceF32 {
        x_buf: String,
        out_buf: String,
    },
    RowLogSumExpMaxF32 {
        x_buf: String,
        lse_buf: String,
        max_buf: String,
    },
    CfgCombineRescaleF32 {
        cond_buf: String,
        uncond_buf: String,
        gs_var: String,
        rf_var: String,
        out_buf: String,
    },
    PrefixScanI32 {
        x_buf: String,
        out_buf: String,
    },
    ScatterMinI32 {
        idx_buf: String,
        val_buf: String,
        out_buf: String,
    },
    VideoBcthwToBthwcU8 {
        elem: ElemTy,
        src_buf: String,
        low_var: String,
        scale_var: String,
        out_buf: String,
    },
    Snake1d {
        elem: ElemTy,
        x_buf: String,
        alpha_buf: String,
        beta_buf: Option<String>,
        t_dim_var: String,
        eps_var: String,
        out_buf: String,
    },
    Seedvr2SrgbToLabF32 {
        src_buf: String,
        out_buf: String,
    },
    Seedvr2LabToSrgbU8HwcF32 {
        src_buf: String,
        out_buf: String,
    },
    Seedvr2AtrousLowpass121F32 {
        src_buf: String,
        radius_var: String,
        out_buf: String,
    },
}

#[derive(Clone, Debug)]
pub struct CudaBundle {
    pub ptx_src: String,
    pub ptx_sha256: String,
    pub hopper_ptx_src: Option<String>,
    pub ada_ptx_src: Option<String>,
    pub c_runtime_and_dispatch: String,
    pub gpu_kernel_names: Vec<String>,
    /// True iff `nytro_checker::ptx_audit` found no `.local` / ABI-stack use in any emitted PTX.
    pub zero_local_stack_proved: bool,
}

/// Untuned bundle for unit tests.
#[cfg(test)]
pub fn emit_cuda_bundle(
    module: &Module,
    fn_var_types: &HashMap<String, HashMap<String, Ty>>,
    pyvir_sha256: &str,
) -> CudaBundle {
    emit_cuda_bundle_tuned(module, fn_var_types, pyvir_sha256, &CudaTuning::default()).expect("PTX audit")
}

fn declares_local_array(body: &[Stmt]) -> bool {
    body.iter().any(|s| match s {
        Stmt::LocalArray { .. } => true,
        Stmt::ForRange { body, .. } | Stmt::While { body, .. } => declares_local_array(body),
        Stmt::If { then_body, else_body, .. } => {
            declares_local_array(then_body) || declares_local_array(else_body)
        }
        _ => false,
    })
}

/// Emits the CUDA bundle, failing closed if any PTX entry uses `.local` memory. The only opt-out
/// is a source-level `LocalArray` declaration in that same kernel.
pub fn emit_cuda_bundle_tuned(
    module: &Module,
    fn_var_types: &HashMap<String, HashMap<String, Ty>>,
    pyvir_sha256: &str,
    tuning: &CudaTuning,
) -> Result<CudaBundle, String> {
    let mut ptx = String::new();
    let _ = writeln!(
        &mut ptx,
        "// Auto-generated by Nytro v3.0.0 - Formally Verified Race-Free NVIDIA PTX"
    );
    let _ = writeln!(&mut ptx, "// Module: {} | PyVIR SHA-256: {}", module.name, pyvir_sha256);
    let _ = writeln!(&mut ptx, ".version 8.0\n.target sm_80\n.address_size 64\n");

    let mut gpu_kernel_names = Vec::new();
    let mut gpu_kinds: HashMap<String, CudaKernelKind> = HashMap::new();
    let mut hopper_ptx_entries = String::new();
    let mut ada_ptx_entries = String::new();
    let empty = HashMap::new();

    for func in &module.functions {
        let vt = fn_var_types.get(&func.name).unwrap_or(&empty);
        if let Some(kind) = detect_cuda_llm_kernel(func) {
            match &kind {
                CudaKernelKind::RmsNorm2D { .. } => emit_ptx_rmsnorm_2d(&mut ptx, func),
                CudaKernelKind::AddBias2D { .. } => emit_ptx_add_bias_2d(&mut ptx, func),
                CudaKernelKind::RowSoftmax2D { .. } => emit_ptx_row_softmax_2d(&mut ptx, func),
                CudaKernelKind::Q4_0Gemv { .. } => emit_ptx_q4_0_gemv(&mut ptx, func),
                CudaKernelKind::Q4_0Gemm { .. } => emit_ptx_q4_0_gemm(&mut ptx, func),
                CudaKernelKind::Q4_0GateUpSwigluGemv { .. } => {
                    emit_ptx_q4_0_gate_up_swiglu_gemv(&mut ptx, func)
                }
                CudaKernelKind::Q4_0QkvGemv { .. } => emit_ptx_q4_0_qkv_gemv(&mut ptx, func),
                CudaKernelKind::Q4_0GateUpSwigluGemm { .. } => {
                    emit_ptx_q4_0_gate_up_swiglu_gemm(&mut ptx, func)
                }
                CudaKernelKind::Q4_0QkvGemm { .. } => emit_ptx_q4_0_qkv_gemm(&mut ptx, func),
                CudaKernelKind::Q8_0Gemv { .. } => emit_ptx_q8_0_gemv(&mut ptx, func),
                CudaKernelKind::Q8_0Gemm { .. } => emit_ptx_q8_0_gemm(&mut ptx, func),
                CudaKernelKind::Q4KGemv { .. } => emit_ptx_q4_k_gemv(&mut ptx, func),
                CudaKernelKind::Q4KGemm { .. } => emit_ptx_q4_k_gemm(&mut ptx, func),
                CudaKernelKind::Q4KGateUpSwigluGemv { .. } => {
                    emit_ptx_q4_k_gate_up_swiglu_gemv(&mut ptx, func)
                }
                CudaKernelKind::Q4KGateUpSwigluGemm { .. } => {
                    emit_ptx_q4_k_gate_up_swiglu_gemm(&mut ptx, func)
                }
                CudaKernelKind::Q4KQkvGemv { .. } => emit_ptx_q4_k_qkv_gemv(&mut ptx, func),
                CudaKernelKind::Q4KQkvGemm { .. } => emit_ptx_q4_k_qkv_gemm(&mut ptx, func),
                CudaKernelKind::Q6KGemv { .. } => emit_ptx_q6_k_gemv(&mut ptx, func),
                CudaKernelKind::Q6KGemm { .. } => emit_ptx_q6_k_gemm(&mut ptx, func),
                CudaKernelKind::BatchedRopeKvAppend { .. } => {
                    emit_ptx_batched_rope_kv_append(&mut ptx, func)
                }
                CudaKernelKind::BatchedFlashAttnGqaDecode { .. } => {
                    emit_ptx_batched_flash_attn_gqa_decode(&mut ptx, func)
                }
                CudaKernelKind::FlashAttnGqaTreeKvCache { .. } => {
                    emit_ptx_flash_attn_gqa_tree(&mut ptx, func)
                }
                CudaKernelKind::KvCacheAppendQ8_0_3D { .. } => {
                    emit_ptx_kv_cache_append_q8_0_3d(&mut ptx, func)
                }
                CudaKernelKind::FlashAttnGqaDecodeQ8_0 { .. } => {
                    emit_ptx_flash_attn_gqa_decode_q8_0(&mut ptx, func)
                }
                CudaKernelKind::Rope3DPos { .. } => emit_ptx_rope_3d_pos(&mut ptx, func),
                CudaKernelKind::KvCacheAppend3D { .. } => emit_ptx_kv_cache_append_3d(&mut ptx, func),
                CudaKernelKind::FlashAttnGqaDecode { .. } => {
                    emit_ptx_flash_attn_gqa(&mut ptx, func, false)
                }
                CudaKernelKind::FlashAttnGqaKvCache { .. } => {
                    emit_ptx_flash_attn_gqa(&mut ptx, func, true)
                }
                CudaKernelKind::Transpose01_3D { .. } => emit_ptx_transpose_01_3d(&mut ptx, func),
                CudaKernelKind::BlackScholesChainF64 { .. } => {
                    emit_ptx_black_scholes_chain_f64(&mut ptx, func)
                }
                CudaKernelKind::MonteCarloGbmF64 { .. } => {
                    emit_ptx_monte_carlo_gbm_f64(&mut ptx, func)
                }
                CudaKernelKind::CutCrossEntropyFwd { .. } => {
                    emit_ptx_cut_cross_entropy_fwd(&mut ptx, func)
                }
                CudaKernelKind::CutCrossEntropyBwdDh { .. } => {
                    emit_ptx_cut_cross_entropy_bwd_dh(&mut ptx, func)
                }
                CudaKernelKind::CutCrossEntropyBwdDw { .. } => {
                    emit_ptx_cut_cross_entropy_bwd_dw(&mut ptx, func)
                }
                CudaKernelKind::RelL1ReduceF32 { elem, .. } => {
                    emit_ptx_rel_l1_reduce(&mut ptx, func, *elem)
                }
                CudaKernelKind::CosineL2ReduceF32 { .. } => {
                    emit_ptx_cosine_l2_reduce_f32(&mut ptx, func)
                }
                CudaKernelKind::MeanVarReduceF32 { .. } => {
                    emit_ptx_mean_var_reduce_f32(&mut ptx, func)
                }
                CudaKernelKind::RowLogSumExpMaxF32 { .. } => {
                    emit_ptx_row_logsumexp_max_f32(&mut ptx, func)
                }
                CudaKernelKind::CfgCombineRescaleF32 { .. } => {
                    emit_ptx_cfg_combine_rescale_f32(&mut ptx, func)
                }
                CudaKernelKind::PrefixScanI32 { .. } => {
                    emit_ptx_prefix_scan_i32(&mut ptx, func)
                }
                CudaKernelKind::ScatterMinI32 { .. } => {
                    emit_ptx_scatter_min_i32(&mut ptx, func)
                }
                CudaKernelKind::VideoBcthwToBthwcU8 { elem, .. } => {
                    emit_ptx_video_bcthw_to_bthwc_u8(&mut ptx, func, *elem)
                }
                CudaKernelKind::Snake1d { elem, beta_buf, .. } => {
                    emit_ptx_snake1d(&mut ptx, func, *elem, beta_buf.is_some())
                }
                CudaKernelKind::Seedvr2SrgbToLabF32 { .. } => {
                    emit_ptx_seedvr2_srgb_to_lab_f32(&mut ptx, func)
                }
                CudaKernelKind::Seedvr2LabToSrgbU8HwcF32 { .. } => {
                    emit_ptx_seedvr2_lab_to_srgb_u8_hwc_f32(&mut ptx, func)
                }
                CudaKernelKind::Seedvr2AtrousLowpass121F32 { .. } => {
                    emit_ptx_seedvr2_atrous_lowpass_121_f32(&mut ptx, func)
                }
                CudaKernelKind::Kernel1D
                | CudaKernelKind::GeneralStructured(_)
                | CudaKernelKind::TensorCoreGemm(_)
                | CudaKernelKind::TensorCoreFlashAttn(_)
                | CudaKernelKind::TensorCoreFlashAttnBwd(_)
                | CudaKernelKind::TensorCoreFp8Gemm(_) => {}
            }
            gpu_kernel_names.push(func.name.clone());
            gpu_kinds.insert(func.name.clone(), kind);
        } else if let Some(plan) = tensorcore::detect_cuda_tensorcore_gemm(func, vt) {
            tensorcore::emit_ptx_tensorcore_gemm(&mut ptx, func, &plan, compute_ptx_reg_decls);
            hopper::emit_ptx_hopper_wgmma_entry(
                &mut hopper_ptx_entries,
                func,
                &plan,
                compute_ptx_reg_decls,
            );
            gpu_kernel_names.push(func.name.clone());
            gpu_kinds.insert(func.name.clone(), CudaKernelKind::TensorCoreGemm(plan));
        } else if let Some(plan) = flashattn::detect_cuda_tensorcore_flashattn(func, vt) {
            flashattn::emit_ptx_tensorcore_flashattn(&mut ptx, func, &plan, compute_ptx_reg_decls);
            gpu_kernel_names.push(func.name.clone());
            gpu_kinds.insert(func.name.clone(), CudaKernelKind::TensorCoreFlashAttn(plan));
        } else if let Some(plan) = flashattn_bwd::detect_cuda_tensorcore_flashattn_bwd(func, vt) {
            flashattn_bwd::emit_ptx_tensorcore_flashattn_bwd(&mut ptx, func, &plan, compute_ptx_reg_decls);
            gpu_kernel_names.push(func.name.clone());
            gpu_kinds.insert(func.name.clone(), CudaKernelKind::TensorCoreFlashAttnBwd(plan));
        } else if let Some(plan) = fp8::detect_cuda_fp8_tensorcore_gemm(func, vt) {
            fp8::emit_ptx_fp8_sm80_fallback(&mut ptx, func, &plan, compute_ptx_reg_decls);
            fp8::emit_ptx_fp8_sm89_entry(&mut ada_ptx_entries, func, &plan, compute_ptx_reg_decls);
            gpu_kernel_names.push(func.name.clone());
            gpu_kinds.insert(func.name.clone(), CudaKernelKind::TensorCoreFp8Gemm(plan));
        } else if let Some((pre_lets, tid_var, body, elem_ty)) = detect_cuda_1d_kernel(func, vt) {
            emit_ptx_1d_kernel(&mut ptx, func, &pre_lets, tid_var, body, elem_ty, vt);
            gpu_kernel_names.push(func.name.clone());
            gpu_kinds.insert(func.name.clone(), CudaKernelKind::Kernel1D);
        } else if let Some(plan) = general::detect_cuda_general_kernel(func, vt) {
            general::emit_ptx_general_kernel(&mut ptx, func, &plan, vt, compute_ptx_reg_decls);
            gpu_kernel_names.push(func.name.clone());
            gpu_kinds.insert(func.name.clone(), CudaKernelKind::GeneralStructured(plan));
        }
    }

    debug_assert!(
        ptx.is_ascii(),
        "Generated PTX must be strictly 7-bit ASCII for NVIDIA ptxas"
    );
    let hopper_ptx_src = if hopper_ptx_entries.is_empty() {
        None
    } else {
        let mut h = String::with_capacity(hopper_ptx_entries.len() + 256);
        let _ = writeln!(
            &mut h,
            "// Auto-generated by Nytro v4.0.0 Phase 4C - Verified Hopper sm_90a WGMMA + Mbarrier + Bulk Async"
        );
        let _ = writeln!(&mut h, "// Module: {} | PyVIR SHA-256: {}", module.name, pyvir_sha256);
        let _ = writeln!(&mut h, ".version 8.0\n.target sm_90a\n.address_size 64\n");
        h.push_str(&hopper_ptx_entries);
        debug_assert!(
            h.is_ascii(),
            "Generated Hopper sm_90a PTX must be strictly 7-bit ASCII for NVIDIA ptxas"
        );
        Some(h)
    };
    let ada_ptx_src = if ada_ptx_entries.is_empty() {
        None
    } else {
        let mut a = String::with_capacity(ada_ptx_entries.len() + 256);
        let _ = writeln!(
            &mut a,
            "// Auto-generated by Nytro v4.1.0 Phase 4.5A - Verified Ada sm_89 / Hopper sm_90 FP8 Tensor Core GEMM"
        );
        let _ = writeln!(&mut a, "// Module: {} | PyVIR SHA-256: {}", module.name, pyvir_sha256);
        let _ = writeln!(&mut a, ".version 8.4\n.target sm_89\n.address_size 64\n");
        a.push_str(&ada_ptx_entries);
        debug_assert!(
            a.is_ascii(),
            "Generated Ada sm_89 PTX must be strictly 7-bit ASCII for NVIDIA ptxas"
        );
        Some(a)
    };
    let ptx = tuning.annotate(&ptx)?;
    let hopper_ptx_src = hopper_ptx_src.map(|h| tuning.annotate(&h)).transpose()?;
    let ada_ptx_src = ada_ptx_src.map(|a| tuning.annotate(&a)).transpose()?;

    let opted_out: Vec<&str> = module
        .functions
        .iter()
        .filter(|f| declares_local_array(&f.body))
        .map(|f| f.name.as_str())
        .collect();
    let mut audits = Vec::new();
    for src in [Some(&ptx), hopper_ptx_src.as_ref(), ada_ptx_src.as_ref()] {
        audits.push(require_zero_local_stack(src.map_or("", |s| s.as_str()), &opted_out)?);
    }
    let zero_local_stack_proved = audits.iter().all(|a| a.local_entries.is_empty());

    let ptx_sha256 = sha256_hex(ptx.as_bytes());
    let mut c_rt = emit_cuda_launch_tables(
        [Some(ptx.as_str()), hopper_ptx_src.as_deref(), ada_ptx_src.as_deref()],
        &audits,
        zero_local_stack_proved,
        tuning.pdl,
    )?;
    c_rt.push_str(&emit_cuda_c_runtime(
        module,
        &ptx,
        &ptx_sha256,
        hopper_ptx_src.as_deref(),
        ada_ptx_src.as_deref(),
        &gpu_kernel_names,
        &gpu_kinds,
    ));

    Ok(CudaBundle {
        ptx_src: ptx,
        ptx_sha256,
        hopper_ptx_src,
        ada_ptx_src,
        c_runtime_and_dispatch: c_rt,
        gpu_kernel_names,
        zero_local_stack_proved,
    })
}

/// Constant tables consumed by the C runtime: PDL splice offsets and entry names per PTX module.
fn emit_cuda_launch_tables(
    ptx: [Option<&str>; 3],
    audits: &[PtxStackAudit],
    zero_local: bool,
    pdl_default: bool,
) -> Result<String, String> {
    let mut out = String::from(
        "#include <stddef.h>\ntypedef struct { const size_t *waits; size_t n; long target; const char *const *entries; } PyrPtxMeta;\n",
    );
    for ((tag, src), audit) in ["BASE", "SM90A", "SM89"].iter().zip(ptx).zip(audits) {
        let patch = src.map(PdlPatch::compute).transpose()?.unwrap_or_default();
        if patch.waits.len() != audit.entries.len() {
            return Err(format!("PTX_PDL: {} wait points for {} entries", patch.waits.len(), audit.entries.len()));
        }
        let offs: String = patch.waits.iter().map(|o| format!("{o}u, ")).collect();
        let names: String = audit.entries.iter().map(|e| format!("\"{e}\", ")).collect();
        let _ = writeln!(
            &mut out,
            "static const size_t PYR_PTX_{tag}_WAITS[] = {{ {offs}0u }};\n\
             static const char *const PYR_PTX_{tag}_ENTRIES[] = {{ {names}NULL }};\n\
             static const PyrPtxMeta PYR_PTX_{tag}_META = {{ PYR_PTX_{tag}_WAITS, {}u, {}L, PYR_PTX_{tag}_ENTRIES }};",
            patch.waits.len(),
            patch.target.map_or(-1, |t| t as i64)
        );
    }
    let _ = writeln!(
        &mut out,
        "#define PYR_PTX_ZERO_LOCAL_STACK_PROVED {}\n#define PYR_CUDA_PDL_DEFAULT {}",
        i32::from(zero_local),
        i32::from(pdl_default)
    );
    Ok(out)
}

#[derive(Default)]
struct BodySignature {
    reads_buf: HashSet<String>,
    writes_buf: HashSet<String>,
    reads_var: HashSet<String>,
    calls: HashSet<String>,
    binops: HashSet<&'static str>,
}

impl BodySignature {
    fn from_stmts(stmts: &[Stmt]) -> Self {
        let mut sig = Self::default();
        sig.visit_stmts(stmts);
        sig
    }

    fn visit_stmts(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            match s {
                Stmt::Let { value, .. } => self.visit_expr(value),
                Stmt::AugAssign { op, value, .. } => {
                    self.binops.insert(op.as_str());
                    self.visit_expr(value);
                }
                Stmt::IndexAssign { buf, index, value, .. } => {
                    self.writes_buf.insert(buf.clone());
                    self.visit_expr(index);
                    self.visit_expr(value);
                }
                Stmt::Index2DAssign { buf, row, col, value, .. } => {
                    self.writes_buf.insert(buf.clone());
                    self.visit_expr(row);
                    self.visit_expr(col);
                    self.visit_expr(value);
                }
                Stmt::Index3DAssign { buf, i0, i1, i2, value, .. } => {
                    self.writes_buf.insert(buf.clone());
                    self.visit_expr(i0);
                    self.visit_expr(i1);
                    self.visit_expr(i2);
                    self.visit_expr(value);
                }
                Stmt::ForRange { start, end, body, .. } => {
                    self.visit_expr(start);
                    self.visit_expr(end);
                    self.visit_stmts(body);
                }
                Stmt::While { cond, body, .. } => {
                    self.visit_expr(cond);
                    self.visit_stmts(body);
                }
                Stmt::If { cond, then_body, else_body, .. } => {
                    self.visit_expr(cond);
                    self.visit_stmts(then_body);
                    self.visit_stmts(else_body);
                }
                Stmt::Return(Some(e), _) => self.visit_expr(e),
                Stmt::ReturnTuple(es, _) => {
                    for e in es {
                        self.visit_expr(e);
                    }
                }
                Stmt::Requires(..)
                | Stmt::Ensures(..)
                | Stmt::LocalArray { .. }
                | Stmt::Break(_)
                | Stmt::Continue(_)
                | Stmt::Return(None, _) => {}
            }
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Var(v, _) => {
                self.reads_var.insert(v.clone());
            }
            Expr::Index { buf, index, .. } => {
                self.reads_buf.insert(buf.clone());
                self.visit_expr(index);
            }
            Expr::Index2D { buf, row, col, .. } => {
                self.reads_buf.insert(buf.clone());
                self.visit_expr(row);
                self.visit_expr(col);
            }
            Expr::Index3D { buf, i0, i1, i2, .. } => {
                self.reads_buf.insert(buf.clone());
                self.visit_expr(i0);
                self.visit_expr(i1);
                self.visit_expr(i2);
            }
            Expr::BinOp { op, lhs, rhs, .. } => {
                self.binops.insert(op.as_str());
                self.visit_expr(lhs);
                self.visit_expr(rhs);
            }
            Expr::UnaryOp { expr, .. } => self.visit_expr(expr),
            Expr::Call { name, args, .. } => {
                self.calls.insert(name.clone());
                for a in args {
                    self.visit_expr(a);
                }
            }
            Expr::Int(..)
            | Expr::Float(..)
            | Expr::Bool(..)
            | Expr::Len(..)
            | Expr::Rows(..)
            | Expr::Cols(..)
            | Expr::Dim0(..)
            | Expr::Dim1(..)
            | Expr::Dim2(..) => {}
        }
    }
}

/// Structural AST check for verified sequential inclusive prefix scan (`for i in range(...): acc += ...; out[i] = ...`).
fn has_sequential_prefix_scan_loop(stmts: &[Stmt], out_buf: &str) -> bool {
    fn loop_has_add_and_write(body: &[Stmt], out_buf: &str) -> (bool, bool) {
        let mut has_add = false;
        let mut has_write = false;
        for s in body {
            match s {
                Stmt::AugAssign { op: BinOp::Add, .. } => has_add = true,
                Stmt::Let { value: Expr::BinOp { op: BinOp::Add, .. }, .. } => has_add = true,
                Stmt::IndexAssign { buf, .. } if buf == out_buf => has_write = true,
                Stmt::If { then_body, else_body, .. } => {
                    let (a1, w1) = loop_has_add_and_write(then_body, out_buf);
                    let (a2, w2) = loop_has_add_and_write(else_body, out_buf);
                    has_add |= a1 || a2;
                    has_write |= w1 || w2;
                }
                _ => {}
            }
        }
        (has_add, has_write)
    }
    for s in stmts {
        if let Stmt::ForRange { parallel: false, body, .. } = s {
            let (has_add, has_write) = loop_has_add_and_write(body, out_buf);
            if has_add && has_write {
                return true;
            }
        }
    }
    false
}

/// Structural AST check for verified scatter-min (`for i in range(...): ... if v < out_min[idx]: out_min[idx] = v`).
fn has_scatter_min_loop(stmts: &[Stmt], out_buf: &str) -> bool {
    fn has_lt_guard_write(body: &[Stmt], out_buf: &str, under_lt: bool) -> bool {
        for s in body {
            match s {
                Stmt::IndexAssign { buf, .. } if under_lt && buf == out_buf => return true,
                Stmt::If { cond, then_body, else_body, .. } => {
                    let cond_has_lt = expr_has_lt(cond);
                    if has_lt_guard_write(then_body, out_buf, under_lt || cond_has_lt)
                        || has_lt_guard_write(else_body, out_buf, under_lt)
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }
    fn expr_has_lt(e: &Expr) -> bool {
        match e {
            Expr::BinOp { op: BinOp::Lt, .. } => true,
            Expr::BinOp { lhs, rhs, .. } => expr_has_lt(lhs) || expr_has_lt(rhs),
            Expr::UnaryOp { expr, .. } => expr_has_lt(expr),
            _ => false,
        }
    }
    for s in stmts {
        if let Stmt::ForRange { body, .. } = s {
            if has_lt_guard_write(body, out_buf, false) {
                return true;
            }
        }
    }
    false
}

/// Detects verified 2D/3D LLM `prange` kernels AND 1D/2D warp-shuffle reduction kernels
/// for warp/CTA-parallel PTX 8.0 (`sm_80`) lowering.
fn detect_cuda_llm_kernel(func: &Function) -> Option<CudaKernelKind> {
    let body_sig = BodySignature::from_stmts(&func.body);
    let p = &func.params;

    // 0a. rel_l1_reduce_{f32,bf16,f16}(cur: Slice[T], prev: Slice[T], out_stats: MutSlice[f32]) -> i64
    if p.len() == 3
        && matches!(
            p[0].ty,
            Ty::Slice(ElemTy::F32) | Ty::Slice(ElemTy::BF16) | Ty::Slice(ElemTy::F16)
        )
        && p[1].ty == p[0].ty
        && p[2].ty == Ty::MutSlice(ElemTy::F32)
        && func.name.contains("rel_l1")
        && body_sig.reads_buf.contains(&p[0].name)
        && body_sig.reads_buf.contains(&p[1].name)
        && body_sig.writes_buf.contains(&p[2].name)
        && body_sig.calls.contains("abs")
        && body_sig.binops.contains("-")
        && body_sig.binops.contains("+")
    {
        let elem = match p[0].ty {
            Ty::Slice(e) => e,
            _ => ElemTy::F32,
        };
        return Some(CudaKernelKind::RelL1ReduceF32 {
            elem,
            cur_buf: p[0].name.clone(),
            prev_buf: p[1].name.clone(),
            out_buf: p[2].name.clone(),
        });
    }
    // 0b. cosine_l2_reduce_f32(a: Slice[f32], b: Slice[f32], out_stats: MutSlice[f32]) -> i64
    if p.len() == 3
        && p[0].ty == Ty::Slice(ElemTy::F32)
        && p[1].ty == Ty::Slice(ElemTy::F32)
        && p[2].ty == Ty::MutSlice(ElemTy::F32)
        && func.name.contains("cosine_l2")
        && body_sig.reads_buf.contains(&p[0].name)
        && body_sig.reads_buf.contains(&p[1].name)
        && body_sig.writes_buf.contains(&p[2].name)
        && body_sig.binops.contains("*")
        && body_sig.binops.contains("+")
        && !body_sig.calls.contains("abs")
    {
        return Some(CudaKernelKind::CosineL2ReduceF32 {
            a_buf: p[0].name.clone(),
            b_buf: p[1].name.clone(),
            out_buf: p[2].name.clone(),
        });
    }
    // 0c. mean_var_reduce_f32(x: Slice[f32], out_stats: MutSlice[f32]) -> i64
    if p.len() == 2
        && p[0].ty == Ty::Slice(ElemTy::F32)
        && p[1].ty == Ty::MutSlice(ElemTy::F32)
        && func.name.contains("mean_var")
        && body_sig.reads_buf.contains(&p[0].name)
        && body_sig.writes_buf.contains(&p[1].name)
        && body_sig.binops.contains("*")
        && body_sig.binops.contains("+")
    {
        return Some(CudaKernelKind::MeanVarReduceF32 {
            x_buf: p[0].name.clone(),
            out_buf: p[1].name.clone(),
        });
    }
    // 0d. row_logsumexp_max_f32(x: Slice2D[f32], out_lse: MutSlice[f32], out_max: MutSlice[f32]) -> i64
    if p.len() == 3
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::MutSlice(ElemTy::F32)
        && p[2].ty == Ty::MutSlice(ElemTy::F32)
        && func.name.contains("logsumexp_max")
        && body_sig.reads_buf.contains(&p[0].name)
        && body_sig.writes_buf.contains(&p[1].name)
        && body_sig.writes_buf.contains(&p[2].name)
        && body_sig.calls.contains("exp")
        && body_sig.calls.contains("log")
    {
        return Some(CudaKernelKind::RowLogSumExpMaxF32 {
            x_buf: p[0].name.clone(),
            lse_buf: p[1].name.clone(),
            max_buf: p[2].name.clone(),
        });
    }
    // 0e. cfg_combine_rescale_f32(cond: Slice[f32], uncond: Slice[f32], guidance_scale: f32, rescale_factor: f32, out: MutSlice[f32]) -> i64
    if p.len() == 5
        && p[0].ty == Ty::Slice(ElemTy::F32)
        && p[1].ty == Ty::Slice(ElemTy::F32)
        && p[2].ty == Ty::F32
        && p[3].ty == Ty::F32
        && p[4].ty == Ty::MutSlice(ElemTy::F32)
        && func.name.contains("cfg_combine_rescale")
        && body_sig.reads_buf.contains(&p[0].name)
        && body_sig.reads_buf.contains(&p[1].name)
        && body_sig.reads_var.contains(&p[2].name)
        && body_sig.reads_var.contains(&p[3].name)
        && body_sig.writes_buf.contains(&p[4].name)
        && body_sig.calls.contains("sqrt")
        && body_sig.binops.contains("+")
        && body_sig.binops.contains("-")
        && body_sig.binops.contains("*")
        && body_sig.binops.contains("/")
    {
        return Some(CudaKernelKind::CfgCombineRescaleF32 {
            cond_buf: p[0].name.clone(),
            uncond_buf: p[1].name.clone(),
            gs_var: p[2].name.clone(),
            rf_var: p[3].name.clone(),
            out_buf: p[4].name.clone(),
        });
    }
    // 0f. prefix_scan_i32(x: Slice[i32], out: MutSlice[i32]) -> i64
    if p.len() == 2
        && p[0].ty == Ty::Slice(ElemTy::I32)
        && p[1].ty == Ty::MutSlice(ElemTy::I32)
        && func.name.contains("prefix_scan")
        && !func.has_parallel_loop()
        && body_sig.reads_buf.contains(&p[0].name)
        && body_sig.writes_buf.contains(&p[1].name)
        && body_sig.writes_buf.len() == 1
        && body_sig.binops.contains("+")
        && !["-", "*", "/", "//", "%"].iter().any(|op| body_sig.binops.contains(op))
        && has_sequential_prefix_scan_loop(&func.body, &p[1].name)
    {
        return Some(CudaKernelKind::PrefixScanI32 {
            x_buf: p[0].name.clone(),
            out_buf: p[1].name.clone(),
        });
    }
    // 0g. scatter_min_i32(indices: Slice[i32], values: Slice[i32], out_min: MutSlice[i32]) -> i64
    if p.len() == 3
        && p[0].ty == Ty::Slice(ElemTy::I32)
        && p[1].ty == Ty::Slice(ElemTy::I32)
        && p[2].ty == Ty::MutSlice(ElemTy::I32)
        && func.name.contains("scatter_min")
        && body_sig.reads_buf.contains(&p[0].name)
        && body_sig.reads_buf.contains(&p[1].name)
        && body_sig.reads_buf.contains(&p[2].name)
        && body_sig.writes_buf.contains(&p[2].name)
        && body_sig.writes_buf.len() == 1
        && body_sig.binops.contains("<")
        && !body_sig.binops.contains(">")
        && has_scatter_min_loop(&func.body, &p[2].name)
    {
        return Some(CudaKernelKind::ScatterMinI32 {
            idx_buf: p[0].name.clone(),
            val_buf: p[1].name.clone(),
            out_buf: p[2].name.clone(),
        });
    }

    if !func.has_parallel_loop() && func.name != "batched_rope_kv_append_f32" {
        return None;
    }
    // 0h. video_bcthw_{f32,bf16,f16}_to_bthwc_u8(src: Slice3D[T], low: f32, scale: f32, out: MutSlice2D[u8]) -> i64
    if p.len() == 4
        && matches!(
            p[0].ty,
            Ty::Slice3D(ElemTy::F32) | Ty::Slice3D(ElemTy::BF16) | Ty::Slice3D(ElemTy::F16)
        )
        && p[1].ty == Ty::F32
        && p[2].ty == Ty::F32
        && p[3].ty == Ty::MutSlice2D(ElemTy::U8)
        && func.name.starts_with("video_bcthw_")
        && func.name.ends_with("_to_bthwc_u8")
        && body_sig.reads_buf.contains(&p[0].name)
        && body_sig.writes_buf.contains(&p[3].name)
        && body_sig.reads_var.contains(&p[1].name)
        && body_sig.reads_var.contains(&p[2].name)
        && body_sig.calls.contains("isnan")
        && body_sig.binops.contains("-")
        && body_sig.binops.contains("*")
    {
        let elem = match p[0].ty {
            Ty::Slice3D(e) => e,
            _ => ElemTy::F32,
        };
        return Some(CudaKernelKind::VideoBcthwToBthwcU8 {
            elem,
            src_buf: p[0].name.clone(),
            low_var: p[1].name.clone(),
            scale_var: p[2].name.clone(),
            out_buf: p[3].name.clone(),
        });
    }
    // 0i. snake1d_{f32,bf16}(x: Slice[T], alpha: Slice[f32], t_dim: i64, eps: f32, out: MutSlice[T]) -> i64
    if p.len() == 5
        && matches!(p[0].ty, Ty::Slice(ElemTy::F32) | Ty::Slice(ElemTy::BF16))
        && p[1].ty == Ty::Slice(ElemTy::F32)
        && p[2].ty == Ty::I64
        && p[3].ty == Ty::F32
        && p[4].ty
            == match p[0].ty {
                Ty::Slice(e) => Ty::MutSlice(e),
                _ => Ty::Void,
            }
        && func.name.starts_with("snake1d_")
        && body_sig.reads_buf.contains(&p[0].name)
        && body_sig.reads_buf.contains(&p[1].name)
        && body_sig.writes_buf.contains(&p[4].name)
        && body_sig.calls.contains("sin")
        && body_sig.binops.contains("/")
        && body_sig.binops.contains("*")
        && body_sig.binops.contains("+")
    {
        let elem = match p[0].ty {
            Ty::Slice(e) => e,
            _ => ElemTy::F32,
        };
        return Some(CudaKernelKind::Snake1d {
            elem,
            x_buf: p[0].name.clone(),
            alpha_buf: p[1].name.clone(),
            beta_buf: None,
            t_dim_var: p[2].name.clone(),
            eps_var: p[3].name.clone(),
            out_buf: p[4].name.clone(),
        });
    }
    // 0j. snake_beta1d_{f32,bf16}(x: Slice[T], alpha: Slice[f32], beta: Slice[f32], t_dim: i64, eps: f32, out: MutSlice[T]) -> i64
    if p.len() == 6
        && matches!(p[0].ty, Ty::Slice(ElemTy::F32) | Ty::Slice(ElemTy::BF16))
        && p[1].ty == Ty::Slice(ElemTy::F32)
        && p[2].ty == Ty::Slice(ElemTy::F32)
        && p[3].ty == Ty::I64
        && p[4].ty == Ty::F32
        && p[5].ty
            == match p[0].ty {
                Ty::Slice(e) => Ty::MutSlice(e),
                _ => Ty::Void,
            }
        && func.name.starts_with("snake_beta1d_")
        && body_sig.reads_buf.contains(&p[0].name)
        && body_sig.reads_buf.contains(&p[1].name)
        && body_sig.reads_buf.contains(&p[2].name)
        && body_sig.writes_buf.contains(&p[5].name)
        && body_sig.calls.contains("sin")
        && body_sig.binops.contains("/")
        && body_sig.binops.contains("*")
        && body_sig.binops.contains("+")
    {
        let elem = match p[0].ty {
            Ty::Slice(e) => e,
            _ => ElemTy::F32,
        };
        return Some(CudaKernelKind::Snake1d {
            elem,
            x_buf: p[0].name.clone(),
            alpha_buf: p[1].name.clone(),
            beta_buf: Some(p[2].name.clone()),
            t_dim_var: p[3].name.clone(),
            eps_var: p[4].name.clone(),
            out_buf: p[5].name.clone(),
        });
    }
    // 0k. seedvr2_srgb_to_lab_f32(rgb_chw: Slice2D[f32], out_lab_chw: MutSlice2D[f32]) -> i64
    if p.len() == 2
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::MutSlice2D(ElemTy::F32)
        && func.name == "seedvr2_srgb_to_lab_f32"
        && body_sig.reads_buf.contains(&p[0].name)
        && body_sig.writes_buf.contains(&p[1].name)
        && body_sig.calls.contains("exp")
        && body_sig.calls.contains("log")
        && body_sig.binops.contains("/")
        && body_sig.binops.contains("*")
        && body_sig.binops.contains("+")
        && body_sig.binops.contains("-")
    {
        return Some(CudaKernelKind::Seedvr2SrgbToLabF32 {
            src_buf: p[0].name.clone(),
            out_buf: p[1].name.clone(),
        });
    }
    // 0l. seedvr2_lab_to_srgb_u8_hwc_f32(lab_chw: Slice2D[f32], out_hwc_u8: MutSlice2D[u8]) -> i64
    if p.len() == 2
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::MutSlice2D(ElemTy::U8)
        && func.name == "seedvr2_lab_to_srgb_u8_hwc_f32"
        && body_sig.reads_buf.contains(&p[0].name)
        && body_sig.writes_buf.contains(&p[1].name)
        && body_sig.calls.contains("exp")
        && body_sig.calls.contains("log")
        && body_sig.calls.contains("isnan")
        && body_sig.binops.contains("*")
        && body_sig.binops.contains("+")
        && body_sig.binops.contains("-")
    {
        return Some(CudaKernelKind::Seedvr2LabToSrgbU8HwcF32 {
            src_buf: p[0].name.clone(),
            out_buf: p[1].name.clone(),
        });
    }
    // 0m. seedvr2_atrous_lowpass_121_f32(src: Slice3D[f32], radius: i64, out: MutSlice[f32]) -> i64
    if p.len() == 3
        && p[0].ty == Ty::Slice3D(ElemTy::F32)
        && p[1].ty == Ty::I64
        && p[2].ty == Ty::MutSlice(ElemTy::F32)
        && func.name == "seedvr2_atrous_lowpass_121_f32"
        && body_sig.reads_buf.contains(&p[0].name)
        && body_sig.writes_buf.contains(&p[2].name)
        && body_sig.reads_var.contains(&p[1].name)
        && body_sig.binops.contains("*")
        && body_sig.binops.contains("+")
        && body_sig.binops.contains("-")
    {
        return Some(CudaKernelKind::Seedvr2AtrousLowpass121F32 {
            src_buf: p[0].name.clone(),
            radius_var: p[1].name.clone(),
            out_buf: p[2].name.clone(),
        });
    }
    // 1. rmsnorm_2d_f32
    if p.len() == 4
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::Slice(ElemTy::F32)
        && p[2].ty == Ty::MutSlice2D(ElemTy::F32)
        && p[3].ty == Ty::F32
        && func.name.contains("rmsnorm")
        && body_sig.writes_buf.contains(&p[2].name)
        && body_sig.reads_buf.contains(&p[0].name)
        && body_sig.reads_buf.contains(&p[1].name)
        && body_sig.reads_var.contains(&p[3].name)
        && (body_sig.calls.contains("sqrt") || body_sig.calls.contains("rsqrt"))
        && body_sig.binops.contains("*")
        && body_sig.binops.contains("+")
        && (body_sig.binops.contains("/") || body_sig.calls.contains("rsqrt"))
    {
        return Some(CudaKernelKind::RmsNorm2D {
            x_buf: p[0].name.clone(),
            w_buf: p[1].name.clone(),
            out_buf: p[2].name.clone(),
            eps_var: p[3].name.clone(),
        });
    }
    // 2. add_bias_2d_f32
    if p.len() == 3
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::Slice(ElemTy::F32)
        && p[2].ty == Ty::MutSlice2D(ElemTy::F32)
        && func.name.contains("add_bias")
        && body_sig.writes_buf.contains(&p[2].name)
        && body_sig.writes_buf.len() == 1
        && body_sig.reads_buf.contains(&p[0].name)
        && body_sig.reads_buf.contains(&p[1].name)
        && body_sig.binops.contains("+")
        && body_sig.calls.is_empty()
        && !["-", "*", "/", "//", "%"]
            .iter()
            .any(|op| body_sig.binops.contains(op))
    {
        return Some(CudaKernelKind::AddBias2D {
            x_buf: p[0].name.clone(),
            b_buf: p[1].name.clone(),
            out_buf: p[2].name.clone(),
        });
    }
    // 2b. row_softmax_2d_f32
    if p.len() == 2
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::MutSlice2D(ElemTy::F32)
        && func.name.contains("softmax")
        && body_sig.writes_buf.contains(&p[1].name)
        && body_sig.reads_buf.contains(&p[0].name)
        && body_sig.calls.contains("exp")
        && body_sig.binops.contains("/")
    {
        return Some(CudaKernelKind::RowSoftmax2D {
            x_buf: p[0].name.clone(),
            out_buf: p[1].name.clone(),
        });
    }
    // 3. q4_0_gemv_f32
    if p.len() == 4
        && p[0].ty == Ty::Slice2D(ElemTy::U8)
        && p[1].ty == Ty::Slice2D(ElemTy::F16)
        && p[2].ty == Ty::Slice(ElemTy::F32)
        && p[3].ty == Ty::MutSlice(ElemTy::F32)
        && func.name == "q4_0_gemv_f32"
    {
        return Some(CudaKernelKind::Q4_0Gemv {
            w_buf: p[0].name.clone(),
            scales_buf: p[1].name.clone(),
            x_buf: p[2].name.clone(),
            out_buf: p[3].name.clone(),
        });
    }
    // 4. q4_0_gemm_f32
    if p.len() == 4
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::Slice2D(ElemTy::U8)
        && p[2].ty == Ty::Slice2D(ElemTy::F16)
        && p[3].ty == Ty::MutSlice2D(ElemTy::F32)
        && func.name == "q4_0_gemm_f32"
    {
        return Some(CudaKernelKind::Q4_0Gemm {
            x_buf: p[0].name.clone(),
            w_buf: p[1].name.clone(),
            scales_buf: p[2].name.clone(),
            out_buf: p[3].name.clone(),
        });
    }
    // 5. q4_0_gate_up_swiglu_gemv_f32
    if p.len() == 6
        && p[0].ty == Ty::Slice2D(ElemTy::U8)
        && p[1].ty == Ty::Slice2D(ElemTy::F16)
        && p[2].ty == Ty::Slice2D(ElemTy::U8)
        && p[3].ty == Ty::Slice2D(ElemTy::F16)
        && p[4].ty == Ty::Slice(ElemTy::F32)
        && p[5].ty == Ty::MutSlice(ElemTy::F32)
        && func.name == "q4_0_gate_up_swiglu_gemv_f32"
    {
        return Some(CudaKernelKind::Q4_0GateUpSwigluGemv {
            wg_buf: p[0].name.clone(),
            sg_buf: p[1].name.clone(),
            wu_buf: p[2].name.clone(),
            su_buf: p[3].name.clone(),
            x_buf: p[4].name.clone(),
            out_buf: p[5].name.clone(),
        });
    }
    // 6. q4_0_qkv_gemv_f32
    if p.len() == 10
        && p[0].ty == Ty::Slice2D(ElemTy::U8)
        && p[1].ty == Ty::Slice2D(ElemTy::F16)
        && p[2].ty == Ty::Slice2D(ElemTy::U8)
        && p[3].ty == Ty::Slice2D(ElemTy::F16)
        && p[4].ty == Ty::Slice2D(ElemTy::U8)
        && p[5].ty == Ty::Slice2D(ElemTy::F16)
        && p[6].ty == Ty::Slice(ElemTy::F32)
        && p[7].ty == Ty::MutSlice(ElemTy::F32)
        && p[8].ty == Ty::MutSlice(ElemTy::F32)
        && p[9].ty == Ty::MutSlice(ElemTy::F32)
        && func.name == "q4_0_qkv_gemv_f32"
    {
        return Some(CudaKernelKind::Q4_0QkvGemv {
            wq_buf: p[0].name.clone(),
            sq_buf: p[1].name.clone(),
            wk_buf: p[2].name.clone(),
            sk_buf: p[3].name.clone(),
            wv_buf: p[4].name.clone(),
            sv_buf: p[5].name.clone(),
            x_buf: p[6].name.clone(),
            qo_buf: p[7].name.clone(),
            ko_buf: p[8].name.clone(),
            vo_buf: p[9].name.clone(),
        });
    }
    // 19b. q4_k_gate_up_swiglu_gemv_f32
    if p.len() == 8
        && p[0].ty == Ty::Slice2D(ElemTy::U8)
        && p[1].ty == Ty::Slice2D(ElemTy::F16)
        && p[2].ty == Ty::Slice2D(ElemTy::F16)
        && p[3].ty == Ty::Slice2D(ElemTy::U8)
        && p[4].ty == Ty::Slice2D(ElemTy::F16)
        && p[5].ty == Ty::Slice2D(ElemTy::F16)
        && p[6].ty == Ty::Slice(ElemTy::F32)
        && p[7].ty == Ty::MutSlice(ElemTy::F32)
        && func.name == "q4_k_gate_up_swiglu_gemv_f32"
    {
        return Some(CudaKernelKind::Q4KGateUpSwigluGemv {
            wg_buf: p[0].name.clone(),
            sg_buf: p[1].name.clone(),
            mg_buf: p[2].name.clone(),
            wu_buf: p[3].name.clone(),
            su_buf: p[4].name.clone(),
            mu_buf: p[5].name.clone(),
            x_buf: p[6].name.clone(),
            out_buf: p[7].name.clone(),
        });
    }
    // 19c. q4_k_gate_up_swiglu_gemm_f32
    if p.len() == 8
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::Slice2D(ElemTy::U8)
        && p[2].ty == Ty::Slice2D(ElemTy::F16)
        && p[3].ty == Ty::Slice2D(ElemTy::F16)
        && p[4].ty == Ty::Slice2D(ElemTy::U8)
        && p[5].ty == Ty::Slice2D(ElemTy::F16)
        && p[6].ty == Ty::Slice2D(ElemTy::F16)
        && p[7].ty == Ty::MutSlice2D(ElemTy::F32)
        && func.name == "q4_k_gate_up_swiglu_gemm_f32"
    {
        return Some(CudaKernelKind::Q4KGateUpSwigluGemm {
            x_buf: p[0].name.clone(),
            wg_buf: p[1].name.clone(),
            sg_buf: p[2].name.clone(),
            mg_buf: p[3].name.clone(),
            wu_buf: p[4].name.clone(),
            su_buf: p[5].name.clone(),
            mu_buf: p[6].name.clone(),
            out_buf: p[7].name.clone(),
        });
    }
    // 19d. q4_k_qkv_gemv_f32
    if p.len() == 13
        && p[0].ty == Ty::Slice2D(ElemTy::U8)
        && p[9].ty == Ty::Slice(ElemTy::F32)
        && p[10].ty == Ty::MutSlice(ElemTy::F32)
        && p[11].ty == Ty::MutSlice(ElemTy::F32)
        && p[12].ty == Ty::MutSlice(ElemTy::F32)
        && func.name == "q4_k_qkv_gemv_f32"
    {
        return Some(CudaKernelKind::Q4KQkvGemv {
            wq_buf: p[0].name.clone(),
            sq_buf: p[1].name.clone(),
            mq_buf: p[2].name.clone(),
            wk_buf: p[3].name.clone(),
            sk_buf: p[4].name.clone(),
            mk_buf: p[5].name.clone(),
            wv_buf: p[6].name.clone(),
            sv_buf: p[7].name.clone(),
            mv_buf: p[8].name.clone(),
            x_buf: p[9].name.clone(),
            qo_buf: p[10].name.clone(),
            ko_buf: p[11].name.clone(),
            vo_buf: p[12].name.clone(),
        });
    }
    // 19e. q4_k_qkv_gemm_f32
    if p.len() == 13
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::Slice2D(ElemTy::U8)
        && p[10].ty == Ty::MutSlice2D(ElemTy::F32)
        && p[11].ty == Ty::MutSlice2D(ElemTy::F32)
        && p[12].ty == Ty::MutSlice2D(ElemTy::F32)
        && func.name == "q4_k_qkv_gemm_f32"
    {
        return Some(CudaKernelKind::Q4KQkvGemm {
            x_buf: p[0].name.clone(),
            wq_buf: p[1].name.clone(),
            sq_buf: p[2].name.clone(),
            mq_buf: p[3].name.clone(),
            wk_buf: p[4].name.clone(),
            sk_buf: p[5].name.clone(),
            mk_buf: p[6].name.clone(),
            wv_buf: p[7].name.clone(),
            sv_buf: p[8].name.clone(),
            mv_buf: p[9].name.clone(),
            qo_buf: p[10].name.clone(),
            ko_buf: p[11].name.clone(),
            vo_buf: p[12].name.clone(),
        });
    }
    // 7. q8_0_gemv_f32
    if p.len() == 4
        && p[0].ty == Ty::Slice2D(ElemTy::I8)
        && p[1].ty == Ty::Slice2D(ElemTy::F16)
        && p[2].ty == Ty::Slice(ElemTy::F32)
        && p[3].ty == Ty::MutSlice(ElemTy::F32)
        && func.name == "q8_0_gemv_f32"
    {
        return Some(CudaKernelKind::Q8_0Gemv {
            w_buf: p[0].name.clone(),
            scales_buf: p[1].name.clone(),
            x_buf: p[2].name.clone(),
            out_buf: p[3].name.clone(),
        });
    }
    // 8. q6_k_gemv_f32
    if p.len() == 5
        && p[0].ty == Ty::Slice2D(ElemTy::U8)
        && p[1].ty == Ty::Slice2D(ElemTy::U8)
        && p[2].ty == Ty::Slice2D(ElemTy::F16)
        && p[3].ty == Ty::Slice(ElemTy::F32)
        && p[4].ty == Ty::MutSlice(ElemTy::F32)
        && func.name == "q6_k_gemv_f32"
    {
        return Some(CudaKernelKind::Q6KGemv {
            wql_buf: p[0].name.clone(),
            wqh_buf: p[1].name.clone(),
            scales_buf: p[2].name.clone(),
            x_buf: p[3].name.clone(),
            out_buf: p[4].name.clone(),
        });
    }
    // 9. rope_3d_pos_f32
    if p.len() == 5
        && p[0].ty == Ty::Slice3D(ElemTy::F32)
        && p[1].ty == Ty::Slice2D(ElemTy::F32)
        && p[2].ty == Ty::Slice2D(ElemTy::F32)
        && p[3].ty == Ty::MutSlice3D(ElemTy::F32)
        && p[4].ty == Ty::I64
        && func.name == "rope_3d_pos_f32"
    {
        return Some(CudaKernelKind::Rope3DPos {
            q_buf: p[0].name.clone(),
            cos_buf: p[1].name.clone(),
            sin_buf: p[2].name.clone(),
            out_buf: p[3].name.clone(),
            past_var: p[4].name.clone(),
        });
    }
    // 10. kv_cache_append_3d_f32
    if p.len() == 3
        && p[0].ty == Ty::Slice3D(ElemTy::F32)
        && p[1].ty == Ty::MutSlice3D(ElemTy::F32)
        && p[2].ty == Ty::I64
        && func.name == "kv_cache_append_3d_f32"
    {
        return Some(CudaKernelKind::KvCacheAppend3D {
            src_buf: p[0].name.clone(),
            cache_buf: p[1].name.clone(),
            past_var: p[2].name.clone(),
        });
    }
    // 11. flash_attn_gqa_decode_f32
    if p.len() == 7
        && p[0].ty == Ty::Slice3D(ElemTy::F32)
        && p[1].ty == Ty::Slice3D(ElemTy::F32)
        && p[2].ty == Ty::Slice3D(ElemTy::F32)
        && p[3].ty == Ty::MutSlice3D(ElemTy::F32)
        && p[4].ty == Ty::I64
        && p[5].ty == Ty::I64
        && p[6].ty == Ty::F32
        && func.name == "flash_attn_gqa_decode_f32"
    {
        return Some(CudaKernelKind::FlashAttnGqaDecode {
            q_buf: p[0].name.clone(),
            k_buf: p[1].name.clone(),
            v_buf: p[2].name.clone(),
            out_buf: p[3].name.clone(),
            kv_groups_var: p[4].name.clone(),
            cache_len_var: p[5].name.clone(),
            scale_var: p[6].name.clone(),
        });
    }
    // 12. flash_attn_gqa_kvcache_f32 (causal prefill + KV-offset)
    if p.len() == 7
        && p[0].ty == Ty::Slice3D(ElemTy::F32)
        && p[1].ty == Ty::Slice3D(ElemTy::F32)
        && p[2].ty == Ty::Slice3D(ElemTy::F32)
        && p[3].ty == Ty::MutSlice3D(ElemTy::F32)
        && p[4].ty == Ty::I64
        && p[5].ty == Ty::I64
        && p[6].ty == Ty::F32
        && func.name == "flash_attn_gqa_kvcache_f32"
    {
        return Some(CudaKernelKind::FlashAttnGqaKvCache {
            q_buf: p[0].name.clone(),
            k_buf: p[1].name.clone(),
            v_buf: p[2].name.clone(),
            out_buf: p[3].name.clone(),
            kv_groups_var: p[4].name.clone(),
            past_len_var: p[5].name.clone(),
            scale_var: p[6].name.clone(),
        });
    }
    // 13. transpose_01_3d_f32
    if p.len() == 2
        && p[0].ty == Ty::Slice3D(ElemTy::F32)
        && p[1].ty == Ty::MutSlice3D(ElemTy::F32)
        && func.name == "transpose_01_3d_f32"
    {
        return Some(CudaKernelKind::Transpose01_3D {
            x_buf: p[0].name.clone(),
            out_buf: p[1].name.clone(),
        });
    }
    // 14. q4_k_gemv_f32
    if p.len() == 5
        && p[0].ty == Ty::Slice2D(ElemTy::U8)
        && p[1].ty == Ty::Slice2D(ElemTy::F16)
        && p[2].ty == Ty::Slice2D(ElemTy::F16)
        && p[3].ty == Ty::Slice(ElemTy::F32)
        && p[4].ty == Ty::MutSlice(ElemTy::F32)
        && func.name == "q4_k_gemv_f32"
    {
        return Some(CudaKernelKind::Q4KGemv {
            w_buf: p[0].name.clone(),
            scales_buf: p[1].name.clone(),
            mins_buf: p[2].name.clone(),
            x_buf: p[3].name.clone(),
            out_buf: p[4].name.clone(),
        });
    }
    // 15. q4_k_gemm_f32
    if p.len() == 5
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::Slice2D(ElemTy::U8)
        && p[2].ty == Ty::Slice2D(ElemTy::F16)
        && p[3].ty == Ty::Slice2D(ElemTy::F16)
        && p[4].ty == Ty::MutSlice2D(ElemTy::F32)
        && func.name == "q4_k_gemm_f32"
    {
        return Some(CudaKernelKind::Q4KGemm {
            x_buf: p[0].name.clone(),
            w_buf: p[1].name.clone(),
            scales_buf: p[2].name.clone(),
            mins_buf: p[3].name.clone(),
            out_buf: p[4].name.clone(),
        });
    }
    // 16. q6_k_gemm_f32
    if p.len() == 5
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::Slice2D(ElemTy::U8)
        && p[2].ty == Ty::Slice2D(ElemTy::U8)
        && p[3].ty == Ty::Slice2D(ElemTy::F16)
        && p[4].ty == Ty::MutSlice2D(ElemTy::F32)
        && func.name == "q6_k_gemm_f32"
    {
        return Some(CudaKernelKind::Q6KGemm {
            x_buf: p[0].name.clone(),
            wql_buf: p[1].name.clone(),
            wqh_buf: p[2].name.clone(),
            scales_buf: p[3].name.clone(),
            out_buf: p[4].name.clone(),
        });
    }
    // 17. q8_0_gemm_f32
    if p.len() == 4
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::Slice2D(ElemTy::I8)
        && p[2].ty == Ty::Slice2D(ElemTy::F16)
        && p[3].ty == Ty::MutSlice2D(ElemTy::F32)
        && func.name == "q8_0_gemm_f32"
    {
        return Some(CudaKernelKind::Q8_0Gemm {
            x_buf: p[0].name.clone(),
            w_buf: p[1].name.clone(),
            scales_buf: p[2].name.clone(),
            out_buf: p[3].name.clone(),
        });
    }
    // 18. q4_0_gate_up_swiglu_gemm_f32
    if p.len() == 6
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::Slice2D(ElemTy::U8)
        && p[2].ty == Ty::Slice2D(ElemTy::F16)
        && p[3].ty == Ty::Slice2D(ElemTy::U8)
        && p[4].ty == Ty::Slice2D(ElemTy::F16)
        && p[5].ty == Ty::MutSlice2D(ElemTy::F32)
        && func.name == "q4_0_gate_up_swiglu_gemm_f32"
    {
        return Some(CudaKernelKind::Q4_0GateUpSwigluGemm {
            x_buf: p[0].name.clone(),
            wg_buf: p[1].name.clone(),
            sg_buf: p[2].name.clone(),
            wu_buf: p[3].name.clone(),
            su_buf: p[4].name.clone(),
            out_buf: p[5].name.clone(),
        });
    }
    // 19. q4_0_qkv_gemm_f32
    if p.len() == 10
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::Slice2D(ElemTy::U8)
        && p[2].ty == Ty::Slice2D(ElemTy::F16)
        && p[3].ty == Ty::Slice2D(ElemTy::U8)
        && p[4].ty == Ty::Slice2D(ElemTy::F16)
        && p[5].ty == Ty::Slice2D(ElemTy::U8)
        && p[6].ty == Ty::Slice2D(ElemTy::F16)
        && p[7].ty == Ty::MutSlice2D(ElemTy::F32)
        && p[8].ty == Ty::MutSlice2D(ElemTy::F32)
        && p[9].ty == Ty::MutSlice2D(ElemTy::F32)
        && func.name == "q4_0_qkv_gemm_f32"
    {
        return Some(CudaKernelKind::Q4_0QkvGemm {
            x_buf: p[0].name.clone(),
            wq_buf: p[1].name.clone(),
            sq_buf: p[2].name.clone(),
            wk_buf: p[3].name.clone(),
            sk_buf: p[4].name.clone(),
            wv_buf: p[5].name.clone(),
            sv_buf: p[6].name.clone(),
            qo_buf: p[7].name.clone(),
            ko_buf: p[8].name.clone(),
            vo_buf: p[9].name.clone(),
        });
    }
    // 19b. q4_k_gate_up_swiglu_gemv_f32
    if p.len() == 8
        && p[0].ty == Ty::Slice2D(ElemTy::U8)
        && p[1].ty == Ty::Slice2D(ElemTy::F16)
        && p[2].ty == Ty::Slice2D(ElemTy::F16)
        && p[3].ty == Ty::Slice2D(ElemTy::U8)
        && p[4].ty == Ty::Slice2D(ElemTy::F16)
        && p[5].ty == Ty::Slice2D(ElemTy::F16)
        && p[6].ty == Ty::Slice(ElemTy::F32)
        && p[7].ty == Ty::MutSlice(ElemTy::F32)
        && func.name == "q4_k_gate_up_swiglu_gemv_f32"
    {
        return Some(CudaKernelKind::Q4KGateUpSwigluGemv {
            wg_buf: p[0].name.clone(),
            sg_buf: p[1].name.clone(),
            mg_buf: p[2].name.clone(),
            wu_buf: p[3].name.clone(),
            su_buf: p[4].name.clone(),
            mu_buf: p[5].name.clone(),
            x_buf: p[6].name.clone(),
            out_buf: p[7].name.clone(),
        });
    }
    // 19c. q4_k_gate_up_swiglu_gemm_f32
    if p.len() == 8
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::Slice2D(ElemTy::U8)
        && p[2].ty == Ty::Slice2D(ElemTy::F16)
        && p[3].ty == Ty::Slice2D(ElemTy::F16)
        && p[4].ty == Ty::Slice2D(ElemTy::U8)
        && p[5].ty == Ty::Slice2D(ElemTy::F16)
        && p[6].ty == Ty::Slice2D(ElemTy::F16)
        && p[7].ty == Ty::MutSlice2D(ElemTy::F32)
        && func.name == "q4_k_gate_up_swiglu_gemm_f32"
    {
        return Some(CudaKernelKind::Q4KGateUpSwigluGemm {
            x_buf: p[0].name.clone(),
            wg_buf: p[1].name.clone(),
            sg_buf: p[2].name.clone(),
            mg_buf: p[3].name.clone(),
            wu_buf: p[4].name.clone(),
            su_buf: p[5].name.clone(),
            mu_buf: p[6].name.clone(),
            out_buf: p[7].name.clone(),
        });
    }
    // 19d. q4_k_qkv_gemv_f32
    if p.len() == 13
        && p[0].ty == Ty::Slice2D(ElemTy::U8)
        && p[9].ty == Ty::Slice(ElemTy::F32)
        && p[10].ty == Ty::MutSlice(ElemTy::F32)
        && p[11].ty == Ty::MutSlice(ElemTy::F32)
        && p[12].ty == Ty::MutSlice(ElemTy::F32)
        && func.name == "q4_k_qkv_gemv_f32"
    {
        return Some(CudaKernelKind::Q4KQkvGemv {
            wq_buf: p[0].name.clone(),
            sq_buf: p[1].name.clone(),
            mq_buf: p[2].name.clone(),
            wk_buf: p[3].name.clone(),
            sk_buf: p[4].name.clone(),
            mk_buf: p[5].name.clone(),
            wv_buf: p[6].name.clone(),
            sv_buf: p[7].name.clone(),
            mv_buf: p[8].name.clone(),
            x_buf: p[9].name.clone(),
            qo_buf: p[10].name.clone(),
            ko_buf: p[11].name.clone(),
            vo_buf: p[12].name.clone(),
        });
    }
    // 19e. q4_k_qkv_gemm_f32
    if p.len() == 13
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::Slice2D(ElemTy::U8)
        && p[10].ty == Ty::MutSlice2D(ElemTy::F32)
        && p[11].ty == Ty::MutSlice2D(ElemTy::F32)
        && p[12].ty == Ty::MutSlice2D(ElemTy::F32)
        && func.name == "q4_k_qkv_gemm_f32"
    {
        return Some(CudaKernelKind::Q4KQkvGemm {
            x_buf: p[0].name.clone(),
            wq_buf: p[1].name.clone(),
            sq_buf: p[2].name.clone(),
            mq_buf: p[3].name.clone(),
            wk_buf: p[4].name.clone(),
            sk_buf: p[5].name.clone(),
            mk_buf: p[6].name.clone(),
            wv_buf: p[7].name.clone(),
            sv_buf: p[8].name.clone(),
            mv_buf: p[9].name.clone(),
            qo_buf: p[10].name.clone(),
            ko_buf: p[11].name.clone(),
            vo_buf: p[12].name.clone(),
        });
    }
    // 20. batched_rope_kv_append_f32
    if p.len() == 14
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::Slice2D(ElemTy::F32)
        && p[2].ty == Ty::Slice2D(ElemTy::F32)
        && p[3].ty == Ty::Slice2D(ElemTy::F32)
        && p[4].ty == Ty::Slice2D(ElemTy::F32)
        && p[5].ty == Ty::Slice(ElemTy::I32)
        && p[6].ty == Ty::Slice(ElemTy::I32)
        && p[7].ty == Ty::MutSlice2D(ElemTy::F32)
        && p[8].ty == Ty::MutSlice3D(ElemTy::F32)
        && p[9].ty == Ty::MutSlice3D(ElemTy::F32)
        && func.name == "batched_rope_kv_append_f32"
    {
        return Some(CudaKernelKind::BatchedRopeKvAppend {
            q_buf: p[0].name.clone(),
            k_buf: p[1].name.clone(),
            v_buf: p[2].name.clone(),
            cos_buf: p[3].name.clone(),
            sin_buf: p[4].name.clone(),
            sids_buf: p[5].name.clone(),
            pos_buf: p[6].name.clone(),
            qrot_buf: p[7].name.clone(),
            kpool_buf: p[8].name.clone(),
            vpool_buf: p[9].name.clone(),
            nh_var: p[10].name.clone(),
            nkvh_var: p[11].name.clone(),
            hd_var: p[12].name.clone(),
            maxslots_var: p[13].name.clone(),
        });
    }
    // 21. batched_flash_attn_gqa_decode_f32
    if p.len() == 12
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::Slice3D(ElemTy::F32)
        && p[2].ty == Ty::Slice3D(ElemTy::F32)
        && p[3].ty == Ty::Slice(ElemTy::I32)
        && p[4].ty == Ty::Slice(ElemTy::I32)
        && p[5].ty == Ty::MutSlice2D(ElemTy::F32)
        && func.name == "batched_flash_attn_gqa_decode_f32"
    {
        return Some(CudaKernelKind::BatchedFlashAttnGqaDecode {
            q_buf: p[0].name.clone(),
            kpool_buf: p[1].name.clone(),
            vpool_buf: p[2].name.clone(),
            sids_buf: p[3].name.clone(),
            pos_buf: p[4].name.clone(),
            att_buf: p[5].name.clone(),
            nh_var: p[6].name.clone(),
            nkvh_var: p[7].name.clone(),
            kvg_var: p[8].name.clone(),
            hd_var: p[9].name.clone(),
            maxslots_var: p[10].name.clone(),
            scale_var: p[11].name.clone(),
        });
    }
    // 22. flash_attn_gqa_tree_kvcache_f32
    if p.len() == 8
        && p[0].ty == Ty::Slice3D(ElemTy::F32)
        && p[1].ty == Ty::Slice3D(ElemTy::F32)
        && p[2].ty == Ty::Slice3D(ElemTy::F32)
        && p[3].ty == Ty::Slice2D(ElemTy::I32)
        && p[4].ty == Ty::MutSlice3D(ElemTy::F32)
        && p[5].ty == Ty::I64
        && p[6].ty == Ty::I64
        && p[7].ty == Ty::F32
        && func.name == "flash_attn_gqa_tree_kvcache_f32"
    {
        return Some(CudaKernelKind::FlashAttnGqaTreeKvCache {
            q_buf: p[0].name.clone(),
            k_buf: p[1].name.clone(),
            v_buf: p[2].name.clone(),
            mask_buf: p[3].name.clone(),
            out_buf: p[4].name.clone(),
            kv_groups_var: p[5].name.clone(),
            past_len_var: p[6].name.clone(),
            scale_var: p[7].name.clone(),
        });
    }
    // 23. kv_cache_append_q8_0_3d
    if p.len() == 4
        && p[0].ty == Ty::Slice3D(ElemTy::F32)
        && p[1].ty == Ty::MutSlice3D(ElemTy::I8)
        && p[2].ty == Ty::MutSlice3D(ElemTy::F16)
        && p[3].ty == Ty::I64
        && func.name == "kv_cache_append_q8_0_3d"
    {
        return Some(CudaKernelKind::KvCacheAppendQ8_0_3D {
            src_buf: p[0].name.clone(),
            dst_q8_buf: p[1].name.clone(),
            dst_s_buf: p[2].name.clone(),
            past_var: p[3].name.clone(),
        });
    }
    // 24. flash_attn_gqa_decode_q8_0_f32
    if p.len() == 9
        && p[0].ty == Ty::Slice3D(ElemTy::F32)
        && p[1].ty == Ty::Slice3D(ElemTy::I8)
        && p[2].ty == Ty::Slice3D(ElemTy::F16)
        && p[3].ty == Ty::Slice3D(ElemTy::I8)
        && p[4].ty == Ty::Slice3D(ElemTy::F16)
        && p[5].ty == Ty::MutSlice3D(ElemTy::F32)
        && p[6].ty == Ty::I64
        && p[7].ty == Ty::I64
        && p[8].ty == Ty::F32
        && func.name == "flash_attn_gqa_decode_q8_0_f32"
    {
        return Some(CudaKernelKind::FlashAttnGqaDecodeQ8_0 {
            q_buf: p[0].name.clone(),
            kq8_buf: p[1].name.clone(),
            ks_buf: p[2].name.clone(),
            vq8_buf: p[3].name.clone(),
            vs_buf: p[4].name.clone(),
            out_buf: p[5].name.clone(),
            kv_groups_var: p[6].name.clone(),
            cache_len_var: p[7].name.clone(),
            scale_var: p[8].name.clone(),
        });
    }
    // 25. black_scholes_chain_prange_f64 (FP64 Quant Option Chain Pricer)
    if p.len() == 7
        && p[0].ty == Ty::Slice(ElemTy::F64)
        && p[1].ty == Ty::Slice(ElemTy::F64)
        && p[2].ty == Ty::Slice(ElemTy::F64)
        && p[3].ty == Ty::Slice(ElemTy::F64)
        && p[4].ty == Ty::Slice(ElemTy::F64)
        && p[5].ty == Ty::MutSlice(ElemTy::F64)
        && p[6].ty == Ty::MutSlice(ElemTy::F64)
        && func.name == "black_scholes_chain_prange_f64"
    {
        return Some(CudaKernelKind::BlackScholesChainF64 {
            spots_buf: p[0].name.clone(),
            strikes_buf: p[1].name.clone(),
            rates_buf: p[2].name.clone(),
            times_buf: p[3].name.clone(),
            sigmas_buf: p[4].name.clone(),
            out_price_buf: p[5].name.clone(),
            out_delta_buf: p[6].name.clone(),
        });
    }
    // 26. monte_carlo_gbm_losses_prange_f64 (FP64 Deterministic Monte Carlo VaR/CVaR Paths)
    if p.len() == 6
        && p[0].ty == Ty::MutSlice(ElemTy::F64)
        && p[1].ty == Ty::F64
        && p[2].ty == Ty::F64
        && p[3].ty == Ty::F64
        && p[4].ty == Ty::F64
        && p[5].ty == Ty::I64
        && func.name == "monte_carlo_gbm_losses_prange_f64"
    {
        return Some(CudaKernelKind::MonteCarloGbmF64 {
            out_losses_buf: p[0].name.clone(),
            s0_var: p[1].name.clone(),
            mu_var: p[2].name.clone(),
            sigma_var: p[3].name.clone(),
            horizon_var: p[4].name.clone(),
            seed_var: p[5].name.clone(),
        });
    }
    // 27. cut_cross_entropy_fwd_f32 (Zero-[N,V]-Logit Cut Cross-Entropy Forward)
    if p.len() == 6
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::Slice2D(ElemTy::F32)
        && p[2].ty == Ty::Slice(ElemTy::I64)
        && p[3].ty == Ty::MutSlice(ElemTy::F32)
        && p[4].ty == Ty::MutSlice(ElemTy::F32)
        && p[5].ty == Ty::I64
        && func.name == "cut_cross_entropy_fwd_f32"
    {
        return Some(CudaKernelKind::CutCrossEntropyFwd {
            hidden_buf: p[0].name.clone(),
            weight_buf: p[1].name.clone(),
            targets_buf: p[2].name.clone(),
            losses_buf: p[3].name.clone(),
            lse_buf: p[4].name.clone(),
            ignore_var: p[5].name.clone(),
        });
    }
    // 28. cut_cross_entropy_bwd_dh_f32 (Zero-[N,V]-Logit Cut Cross-Entropy Backward d_hidden)
    if p.len() == 7
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::Slice2D(ElemTy::F32)
        && p[2].ty == Ty::Slice(ElemTy::I64)
        && p[3].ty == Ty::Slice(ElemTy::F32)
        && p[4].ty == Ty::Slice(ElemTy::F32)
        && p[5].ty == Ty::MutSlice2D(ElemTy::F32)
        && p[6].ty == Ty::I64
        && func.name == "cut_cross_entropy_bwd_dh_f32"
    {
        return Some(CudaKernelKind::CutCrossEntropyBwdDh {
            hidden_buf: p[0].name.clone(),
            weight_buf: p[1].name.clone(),
            targets_buf: p[2].name.clone(),
            lse_buf: p[3].name.clone(),
            dloss_buf: p[4].name.clone(),
            d_hidden_buf: p[5].name.clone(),
            ignore_var: p[6].name.clone(),
        });
    }
    // 29. cut_cross_entropy_bwd_dw_f32 (Zero-[N,V]-Logit Cut Cross-Entropy Backward d_weight)
    if p.len() == 7
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::Slice2D(ElemTy::F32)
        && p[2].ty == Ty::Slice(ElemTy::I64)
        && p[3].ty == Ty::Slice(ElemTy::F32)
        && p[4].ty == Ty::Slice(ElemTy::F32)
        && p[5].ty == Ty::MutSlice2D(ElemTy::F32)
        && p[6].ty == Ty::I64
        && func.name == "cut_cross_entropy_bwd_dw_f32"
    {
        return Some(CudaKernelKind::CutCrossEntropyBwdDw {
            hidden_buf: p[0].name.clone(),
            weight_buf: p[1].name.clone(),
            targets_buf: p[2].name.clone(),
            lse_buf: p[3].name.clone(),
            dloss_buf: p[4].name.clone(),
            d_weight_buf: p[5].name.clone(),
            ignore_var: p[6].name.clone(),
        });
    }
    None
}

fn ptx_f64(v: f64) -> String {
    format!("0d{:016X}", v.to_bits())
}

/// Emits branchless FP64 Abramowitz-Stegun 7.1.26 Normal CDF `dst = Phi(x)` into PTX 8.0.
fn emit_ptx_norm_cdf_f64(out: &mut String, dst: &str, x: &str) {
    let c_inv_sqrt2 = ptx_f64(0.7071067811865475);
    let c_03275911 = ptx_f64(0.3275911);
    let c_1 = ptx_f64(1.0);
    let c_2 = ptx_f64(2.0);
    let c_half = ptx_f64(0.5);
    let c_zero = ptx_f64(0.0);
    let c_a5 = ptx_f64(1.061405429);
    let c_a4 = ptx_f64(1.453152027);
    let c_a3 = ptx_f64(1.421413741);
    let c_a2 = ptx_f64(0.284496736);
    let c_a1 = ptx_f64(0.254829592);
    let _ = writeln!(
        out,
        "    mul.f64 %fd_ax, {x}, {c_inv_sqrt2};\n\
         \x20   abs.f64 %fd_ax, %fd_ax;\n\
         \x20   mul.f64 %fd_t, %fd_ax, {c_03275911};\n\
         \x20   add.f64 %fd_t, %fd_t, {c_1};\n\
         \x20   div.rn.f64 %fd_t, {c_1}, %fd_t;\n\
         \x20   mul.f64 %fd_p, %fd_t, {c_a5}; sub.f64 %fd_p, %fd_p, {c_a4};\n\
         \x20   mul.f64 %fd_p, %fd_p, %fd_t; add.f64 %fd_p, %fd_p, {c_a3};\n\
         \x20   mul.f64 %fd_p, %fd_p, %fd_t; sub.f64 %fd_p, %fd_p, {c_a2};\n\
         \x20   mul.f64 %fd_p, %fd_p, %fd_t; add.f64 %fd_p, %fd_p, {c_a1};\n\
         \x20   mul.f64 %fd_p, %fd_p, %fd_t;\n\
         \x20   mul.f64 %fd_ex, %fd_ax, %fd_ax; neg.f64 %fd_ex, %fd_ex;\n\
         \x20   cvt.rn.f32.f64 %fs0, %fd_ex; mul.f32 %fs0, %fs0, 0f3FB8AA3B; ex2.approx.f32 %fs1, %fs0; cvt.f64.f32 %fd_ex, %fs1;\n\
         \x20   mul.f64 %fd_erfc, %fd_p, %fd_ex;\n\
         \x20   sub.f64 %fd_pos, {c_2}, %fd_erfc; mul.f64 %fd_pos, %fd_pos, {c_half};\n\
         \x20   mul.f64 %fd_neg, %fd_erfc, {c_half};\n\
         \x20   setp.ge.f64 %p_nc, {x}, {c_zero};\n\
         \x20   selp.f64 {dst}, %fd_pos, %fd_neg, %p_nc;"
    );
}

/// Emits 256-thread branchless FP64 PTX 8.0 (`sm_80`) Black-Scholes Option-Chain Pricer.
fn emit_ptx_black_scholes_chain_f64(out: &mut String, func: &Function) {
    let fname = &func.name;
    let c_zero = ptx_f64(0.0);
    let c_half = ptx_f64(0.5);
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_s,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_r,\n\
         \x20   .param .u64 p_t,\n\
         \x20   .param .u64 p_sig,\n\
         \x20   .param .u64 p_opx,\n\
         \x20   .param .u64 p_odl,\n\
         \x20   .param .u64 p_n\n\
         ) {{\n\
         \x20   .reg .pred %p<6>, %p_nc;\n\
         \x20   .reg .b32 %r<4>;\n\
         \x20   .reg .f32 %fs<2>;\n\
         \x20   .reg .b64 %rd<12>;\n\
         \x20   .reg .f64 %fd_s, %fd_k, %fd_r, %fd_tm, %fd_sig, %fd_sqt, %fd_vs, %fd_d1, %fd_d2, %fd_nd1, %fd_nd2, %fd_df, %fd_px, %fd_tmp;\n\
         \x20   .reg .f64 %fd_ax, %fd_t, %fd_p, %fd_ex, %fd_erfc, %fd_pos, %fd_neg;\n\
         \x20   ld.param.u64 %rd1, [p_s];\n\
         \x20   ld.param.u64 %rd2, [p_k];\n\
         \x20   ld.param.u64 %rd3, [p_r];\n\
         \x20   ld.param.u64 %rd4, [p_t];\n\
         \x20   ld.param.u64 %rd5, [p_sig];\n\
         \x20   ld.param.u64 %rd6, [p_opx];\n\
         \x20   ld.param.u64 %rd7, [p_odl];\n\
         \x20   ld.param.u64 %rd8, [p_n];\n\
         \x20   mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;\n\
         \x20   mad.lo.u32 %r1, %r1, %r2, %r3;\n\
         \x20   cvt.u64.u32 %rd9, %r1;\n\
         \x20   setp.ge.u64 %p1, %rd9, %rd8;\n\
         \x20   @%p1 bra L_BSC_DONE;\n\
         \x20   shl.b64 %rd10, %rd9, 3;\n\
         \x20   add.u64 %rd11, %rd1, %rd10; ld.global.f64 %fd_s, [%rd11];\n\
         \x20   add.u64 %rd11, %rd2, %rd10; ld.global.f64 %fd_k, [%rd11];\n\
         \x20   add.u64 %rd11, %rd3, %rd10; ld.global.f64 %fd_r, [%rd11];\n\
         \x20   add.u64 %rd11, %rd4, %rd10; ld.global.f64 %fd_tm, [%rd11];\n\
         \x20   add.u64 %rd11, %rd5, %rd10; ld.global.f64 %fd_sig, [%rd11];\n\
         \x20   setp.le.f64 %p2, %fd_s, {c_zero}; @%p2 bra L_BSC_ZERO;\n\
         \x20   setp.le.f64 %p2, %fd_k, {c_zero}; @%p2 bra L_BSC_ZERO;\n\
         \x20   setp.lt.f64 %p2, %fd_r, {c_zero}; @%p2 bra L_BSC_ZERO;\n\
         \x20   setp.le.f64 %p2, %fd_tm, {c_zero}; @%p2 bra L_BSC_ZERO;\n\
         \x20   setp.le.f64 %p2, %fd_sig, {c_zero}; @%p2 bra L_BSC_ZERO;\n\
         \x20   sqrt.rn.f64 %fd_sqt, %fd_tm;\n\
         \x20   mul.f64 %fd_vs, %fd_sig, %fd_sqt;\n\
         \x20   setp.le.f64 %p2, %fd_vs, {c_zero}; @%p2 bra L_BSC_ZERO;\n\
         \x20   div.rn.f64 %fd_tmp, %fd_s, %fd_k;\n\
         \x20   cvt.rn.f32.f64 %fs0, %fd_tmp; lg2.approx.f32 %fs1, %fs0; mul.f32 %fs1, %fs1, 0f3F317218; cvt.f64.f32 %fd_d1, %fs1;\n\
         \x20   mul.f64 %fd_tmp, %fd_sig, %fd_sig; mul.f64 %fd_tmp, %fd_tmp, {c_half}; add.f64 %fd_tmp, %fd_r, %fd_tmp;\n\
         \x20   mul.f64 %fd_tmp, %fd_tmp, %fd_tm; add.f64 %fd_d1, %fd_d1, %fd_tmp;\n\
         \x20   div.rn.f64 %fd_d1, %fd_d1, %fd_vs;\n\
         \x20   sub.f64 %fd_d2, %fd_d1, %fd_vs;"
    );
    emit_ptx_norm_cdf_f64(out, "%fd_nd1", "%fd_d1");
    emit_ptx_norm_cdf_f64(out, "%fd_nd2", "%fd_d2");
    let _ = writeln!(
        out,
        "    mul.f64 %fd_tmp, %fd_r, %fd_tm; neg.f64 %fd_tmp, %fd_tmp;\n\
         \x20   cvt.rn.f32.f64 %fs0, %fd_tmp; mul.f32 %fs0, %fs0, 0f3FB8AA3B; ex2.approx.f32 %fs1, %fs0; cvt.f64.f32 %fd_df, %fs1;\n\
         \x20   mul.f64 %fd_px, %fd_s, %fd_nd1;\n\
         \x20   mul.f64 %fd_tmp, %fd_k, %fd_df; mul.f64 %fd_tmp, %fd_tmp, %fd_nd2;\n\
         \x20   sub.f64 %fd_px, %fd_px, %fd_tmp;\n\
         \x20   max.f64 %fd_px, %fd_px, {c_zero};\n\
         \x20   add.u64 %rd11, %rd6, %rd10; st.global.f64 [%rd11], %fd_px;\n\
         \x20   add.u64 %rd11, %rd7, %rd10; st.global.f64 [%rd11], %fd_nd1;\n\
         \x20   bra L_BSC_DONE;\n\
         L_BSC_ZERO:\n\
         \x20   mov.f64 %fd_px, {c_zero};\n\
         \x20   add.u64 %rd11, %rd6, %rd10; st.global.f64 [%rd11], %fd_px;\n\
         \x20   add.u64 %rd11, %rd7, %rd10; st.global.f64 [%rd11], %fd_px;\n\
         L_BSC_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits 256-thread branchless FP64 PTX 8.0 (`sm_80`) Deterministic GBM Monte Carlo Loss Kernel.
fn emit_ptx_monte_carlo_gbm_f64(out: &mut String, func: &Function) {
    let fname = &func.name;
    let c_zero = ptx_f64(0.0);
    let c_half = ptx_f64(0.5);
    let c_one = ptx_f64(1.0);
    let c_neg1 = ptx_f64(-1.0);
    let c_neg2 = ptx_f64(-2.0);
    let c_lo_u = ptx_f64(1e-6);
    let c_hi_u = ptx_f64(0.999999);
    let c_div231 = ptx_f64(2147483648.0);
    let c_n2 = ptx_f64(0.010328);
    let c_n1 = ptx_f64(0.802853);
    let c_n0 = ptx_f64(2.515517);
    let c_d3 = ptx_f64(0.001308);
    let c_d2 = ptx_f64(0.189269);
    let c_d1 = ptx_f64(1.432788);
    let c_e20 = ptx_f64(20.0);
    let c_em20 = ptx_f64(-20.0);
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .f64 p_s0,\n\
         \x20   .param .f64 p_mu,\n\
         \x20   .param .f64 p_sig,\n\
         \x20   .param .f64 p_hor,\n\
         \x20   .param .s64 p_seed,\n\
         \x20   .param .u64 p_n\n\
         ) {{\n\
         \x20   .reg .pred %p<4>;\n\
         \x20   .reg .b32 %r<4>;\n\
         \x20   .reg .f32 %fs<2>;\n\
         \x20   .reg .b64 %rd<10>;\n\
         \x20   .reg .s64 %rs<6>;\n\
         \x20   .reg .f64 %fd_s0, %fd_mu, %fd_sig, %fd_hor, %fd_drift, %fd_volt, %fd_u, %fd_p, %fd_sgn, %fd_lp, %fd_tt, %fd_num, %fd_den, %fd_z, %fd_ex, %fd_val;\n\
         \x20   ld.param.u64 %rd1, [p_out];\n\
         \x20   ld.param.f64 %fd_s0, [p_s0];\n\
         \x20   ld.param.f64 %fd_mu, [p_mu];\n\
         \x20   ld.param.f64 %fd_sig, [p_sig];\n\
         \x20   ld.param.f64 %fd_hor, [p_hor];\n\
         \x20   ld.param.s64 %rs1, [p_seed];\n\
         \x20   ld.param.u64 %rd2, [p_n];\n\
         \x20   mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;\n\
         \x20   mad.lo.u32 %r1, %r1, %r2, %r3;\n\
         \x20   cvt.u64.u32 %rd3, %r1;\n\
         \x20   setp.ge.u64 %p1, %rd3, %rd2;\n\
         \x20   @%p1 bra L_MC_DONE;\n\
         \x20   sqrt.rn.f64 %fd_volt, %fd_hor; mul.f64 %fd_volt, %fd_sig, %fd_volt;\n\
         \x20   mul.f64 %fd_drift, %fd_sig, %fd_sig; mul.f64 %fd_drift, %fd_drift, {c_half};\n\
         \x20   sub.f64 %fd_drift, %fd_mu, %fd_drift; mul.f64 %fd_drift, %fd_drift, %fd_hor;\n\
         \x20   mov.b64 %rs2, %rd3; add.s64 %rs2, %rs2, %rs1; add.s64 %rs2, %rs2, 1;\n\
         \x20   mul.lo.s64 %rs2, %rs2, 1103515245; add.s64 %rs2, %rs2, 12345; and.b64 %rs2, %rs2, 2147483647;\n\
         \x20   mul.lo.s64 %rs2, %rs2, 1103515245; add.s64 %rs2, %rs2, 12345; and.b64 %rs2, %rs2, 2147483647;\n\
         \x20   mul.lo.s64 %rs2, %rs2, 1103515245; add.s64 %rs2, %rs2, 12345; and.b64 %rs2, %rs2, 2147483647;\n\
         \x20   cvt.rn.f64.s64 %fd_u, %rs2; add.f64 %fd_u, %fd_u, {c_half}; div.rn.f64 %fd_u, %fd_u, {c_div231};\n\
         \x20   max.f64 %fd_u, %fd_u, {c_lo_u}; min.f64 %fd_u, %fd_u, {c_hi_u};\n\
         \x20   setp.gt.f64 %p2, %fd_u, {c_half};\n\
         \x20   sub.f64 %fd_p, {c_one}, %fd_u;\n\
         \x20   selp.f64 %fd_p, %fd_p, %fd_u, %p2;\n\
         \x20   selp.f64 %fd_sgn, {c_one}, {c_neg1}, %p2;\n\
         \x20   max.f64 %fd_p, %fd_p, {c_lo_u};\n\
         \x20   cvt.rn.f32.f64 %fs0, %fd_p; lg2.approx.f32 %fs1, %fs0; mul.f32 %fs1, %fs1, 0f3F317218; cvt.f64.f32 %fd_lp, %fs1;\n\
         \x20   mul.f64 %fd_lp, %fd_lp, {c_neg2}; max.f64 %fd_lp, %fd_lp, {c_zero};\n\
         \x20   sqrt.rn.f64 %fd_tt, %fd_lp;\n\
         \x20   mul.f64 %fd_num, %fd_tt, {c_n2}; add.f64 %fd_num, %fd_num, {c_n1};\n\
         \x20   mul.f64 %fd_num, %fd_num, %fd_tt; add.f64 %fd_num, %fd_num, {c_n0};\n\
         \x20   mul.f64 %fd_den, %fd_tt, {c_d3}; add.f64 %fd_den, %fd_den, {c_d2};\n\
         \x20   mul.f64 %fd_den, %fd_den, %fd_tt; add.f64 %fd_den, %fd_den, {c_d1};\n\
         \x20   mul.f64 %fd_den, %fd_den, %fd_tt; add.f64 %fd_den, %fd_den, {c_one};\n\
         \x20   div.rn.f64 %fd_z, %fd_num, %fd_den; sub.f64 %fd_z, %fd_tt, %fd_z; mul.f64 %fd_z, %fd_sgn, %fd_z;\n\
         \x20   mul.f64 %fd_ex, %fd_volt, %fd_z; add.f64 %fd_ex, %fd_drift, %fd_ex;\n\
         \x20   min.f64 %fd_ex, %fd_ex, {c_e20}; max.f64 %fd_ex, %fd_ex, {c_em20};\n\
         \x20   cvt.rn.f32.f64 %fs0, %fd_ex; mul.f32 %fs0, %fs0, 0f3FB8AA3B; ex2.approx.f32 %fs1, %fs0; cvt.f64.f32 %fd_val, %fs1;\n\
         \x20   mul.f64 %fd_val, %fd_s0, %fd_val; sub.f64 %fd_val, %fd_s0, %fd_val;\n\
         \x20   shl.b64 %rd4, %rd3, 3; add.u64 %rd4, %rd1, %rd4;\n\
         \x20   st.global.f64 [%rd4], %fd_val;\n\
         L_MC_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits 128-thread (4-warp) shared-memory PTX 8.0 (`sm_80`) 2D RMSNorm.
/// Emits warp-parallel PTX 8.0 (`sm_80`) Cut Cross-Entropy forward kernel (zero `[N, V]` logit tensor).
/// 1 warp (32 lanes) per token `t`; computes online log-sum-exp over `V` in registers.
fn emit_ptx_cut_cross_entropy_fwd(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_h,\n\
         \x20   .param .u64 p_w,\n\
         \x20   .param .u64 p_t,\n\
         \x20   .param .u64 p_losses,\n\
         \x20   .param .u64 p_lse,\n\
         \x20   .param .s64 p_ignore,\n\
         \x20   .param .u64 p_n,\n\
         \x20   .param .u64 p_d,\n\
         \x20   .param .u64 p_v\n\
         ) {{\n\
         \x20   .reg .pred %p<13>;\n\
         \x20   .reg .b32 %r<4>;\n\
         \x20   .reg .b64 %rd<26>;\n\
         \x20   .reg .f32 %f<18>;\n\
         \x20   ld.param.u64 %rd1, [p_h];\n\
         \x20   ld.param.u64 %rd2, [p_w];\n\
         \x20   ld.param.u64 %rd3, [p_t];\n\
         \x20   ld.param.u64 %rd4, [p_losses];\n\
         \x20   ld.param.u64 %rd5, [p_lse];\n\
         \x20   ld.param.s64 %rd6, [p_ignore];\n\
         \x20   ld.param.u64 %rd7, [p_n];\n\
         \x20   ld.param.u64 %rd8, [p_d];\n\
         \x20   ld.param.u64 %rd9, [p_v];\n\
         \x20   mov.u32 %r1, %ctaid.x;\n\
         \x20   cvt.u64.u32 %rd10, %r1;\n\
         \x20   setp.ge.u64 %p1, %rd10, %rd7;\n\
         \x20   @%p1 bra L_CCE_FWD_DONE;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   mov.f32 %f0, 0f00000000;\n\
         \x20   shl.b64 %rd11, %rd10, 3;\n\
         \x20   add.u64 %rd12, %rd3, %rd11;\n\
         \x20   ld.global.s64 %rd13, [%rd12];\n\
         \x20   setp.eq.s64 %p2, %rd13, %rd6;\n\
         \x20   @%p2 bra L_CCE_FWD_IGN;\n\
         \x20   mul.lo.u64 %rd14, %rd10, %rd8;\n\
         \x20   shl.b64 %rd14, %rd14, 2;\n\
         \x20   add.u64 %rd14, %rd1, %rd14;\n\
         \x20   mov.u64 %rd15, 0;\n\
         \x20   mov.u32 %r3, 0;\n\
         \x20   mov.f32 %f4, 0f00000000;\n\
         \x20   mov.f32 %f5, 0f3F800000;\n\
         \x20   mov.f32 %f6, 0f00000000;\n\
         L_CCE_FWD_V:\n\
         \x20   setp.ge.u64 %p3, %rd15, %rd9;\n\
         \x20   @%p3 bra L_CCE_FWD_WRITE;\n\
         \x20   mul.lo.u64 %rd16, %rd15, %rd8;\n\
         \x20   shl.b64 %rd16, %rd16, 2;\n\
         \x20   add.u64 %rd16, %rd2, %rd16;\n\
         \x20   cvt.u64.u32 %rd17, %r2;\n\
         \x20   mov.f32 %f1, 0f00000000;\n\
         L_CCE_FWD_K:\n\
         \x20   setp.ge.u64 %p4, %rd17, %rd8;\n\
         \x20   @%p4 bra L_CCE_FWD_KDONE;\n\
         \x20   shl.b64 %rd18, %rd17, 2;\n\
         \x20   add.u64 %rd19, %rd14, %rd18;\n\
         \x20   ld.global.f32 %f2, [%rd19];\n\
         \x20   add.u64 %rd20, %rd16, %rd18;\n\
         \x20   ld.global.f32 %f3, [%rd20];\n\
         \x20   fma.rn.f32 %f1, %f2, %f3, %f1;\n\
         \x20   add.u64 %rd17, %rd17, 32;\n\
         \x20   bra L_CCE_FWD_K;\n\
         L_CCE_FWD_KDONE:\n\
         \x20   shfl.sync.bfly.b32 %f7, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f7;\n\
         \x20   setp.eq.s64 %p5, %rd15, %rd13;\n\
         \x20   @%p5 bra L_CCE_FWD_TGT;\n\
         \x20   setp.eq.u32 %p6, %r3, 0;\n\
         \x20   @%p6 bra L_CCE_FWD_OTH0;\n\
         \x20   max.f32 %f8, %f4, %f1;\n\
         \x20   sub.f32 %f9, %f4, %f8;\n\
         \x20   mul.f32 %f9, %f9, 0f3FB8AA3B;\n\
         \x20   ex2.approx.f32 %f9, %f9;\n\
         \x20   sub.f32 %f10, %f1, %f8;\n\
         \x20   mul.f32 %f10, %f10, 0f3FB8AA3B;\n\
         \x20   ex2.approx.f32 %f10, %f10;\n\
         \x20   fma.rn.f32 %f5, %f5, %f9, %f10;\n\
         \x20   mov.f32 %f4, %f8;\n\
         \x20   bra L_CCE_FWD_VNEXT;\n\
         L_CCE_FWD_OTH0:\n\
         \x20   mov.f32 %f4, %f1;\n\
         \x20   mov.f32 %f5, 0f3F800000;\n\
         \x20   mov.u32 %r3, 1;\n\
         \x20   bra L_CCE_FWD_VNEXT;\n\
         L_CCE_FWD_TGT:\n\
         \x20   mov.f32 %f6, %f1;\n\
         L_CCE_FWD_VNEXT:\n\
         \x20   add.u64 %rd15, %rd15, 1;\n\
         \x20   bra L_CCE_FWD_V;\n\
         L_CCE_FWD_WRITE:\n\
         \x20   setp.ne.u32 %p7, %r2, 0;\n\
         \x20   @%p7 bra L_CCE_FWD_DONE;\n\
         \x20   shl.b64 %rd21, %rd10, 2;\n\
         \x20   setp.lt.s64 %p8, %rd13, 0;\n\
         \x20   setp.ge.u64 %p9, %rd13, %rd9;\n\
         \x20   or.pred %p8, %p8, %p9;\n\
         \x20   @%p8 bra L_CCE_FWD_NO_TGT;\n\
         \x20   setp.eq.u32 %p10, %r3, 0;\n\
         \x20   @%p10 bra L_CCE_FWD_ONLY_TGT;\n\
         \x20   lg2.approx.f32 %f11, %f5;\n\
         \x20   mul.f32 %f11, %f11, 0f3F317218;\n\
         \x20   add.f32 %f11, %f4, %f11;\n\
         \x20   sub.f32 %f12, %f11, %f6;\n\
         \x20   setp.gt.f32 %p11, %f12, 0f00000000;\n\
         \x20   @%p11 bra L_CCE_SP_POS;\n\
         \x20   mul.f32 %f13, %f12, 0f3FB8AA3B;\n\
         \x20   ex2.approx.f32 %f13, %f13;\n\
         \x20   add.f32 %f14, %f13, 0f3F800000;\n\
         \x20   sub.f32 %f15, %f14, 0f3F800000;\n\
         \x20   setp.le.f32 %p12, %f15, 0f00000000;\n\
         \x20   @%p12 bra L_CCE_SP_NEG_TINY;\n\
         \x20   lg2.approx.f32 %f16, %f14;\n\
         \x20   mul.f32 %f16, %f16, 0f3F317218;\n\
         \x20   div.rn.f32 %f14, %f13, %f15;\n\
         \x20   mul.f32 %f16, %f16, %f14;\n\
         \x20   bra L_CCE_SP_STORE;\n\
         L_CCE_SP_NEG_TINY:\n\
         \x20   mov.f32 %f16, %f13;\n\
         \x20   bra L_CCE_SP_STORE;\n\
         L_CCE_SP_POS:\n\
         \x20   neg.f32 %f13, %f12;\n\
         \x20   mul.f32 %f13, %f13, 0f3FB8AA3B;\n\
         \x20   ex2.approx.f32 %f13, %f13;\n\
         \x20   add.f32 %f14, %f13, 0f3F800000;\n\
         \x20   sub.f32 %f15, %f14, 0f3F800000;\n\
         \x20   setp.le.f32 %p12, %f15, 0f00000000;\n\
         \x20   @%p12 bra L_CCE_SP_POS_TINY;\n\
         \x20   lg2.approx.f32 %f16, %f14;\n\
         \x20   mul.f32 %f16, %f16, 0f3F317218;\n\
         \x20   div.rn.f32 %f14, %f13, %f15;\n\
         \x20   fma.rn.f32 %f16, %f16, %f14, %f12;\n\
         \x20   bra L_CCE_SP_STORE;\n\
         L_CCE_SP_POS_TINY:\n\
         \x20   add.f32 %f16, %f12, %f13;\n\
         L_CCE_SP_STORE:\n\
         \x20   add.f32 %f17, %f6, %f16;\n\
         \x20   add.u64 %rd22, %rd5, %rd21;\n\
         \x20   st.global.f32 [%rd22], %f17;\n\
         \x20   add.u64 %rd23, %rd4, %rd21;\n\
         \x20   st.global.f32 [%rd23], %f16;\n\
         \x20   bra L_CCE_FWD_DONE;\n\
         L_CCE_FWD_ONLY_TGT:\n\
         \x20   add.u64 %rd22, %rd5, %rd21;\n\
         \x20   st.global.f32 [%rd22], %f6;\n\
         \x20   add.u64 %rd23, %rd4, %rd21;\n\
         \x20   st.global.f32 [%rd23], %f0;\n\
         \x20   bra L_CCE_FWD_DONE;\n\
         L_CCE_FWD_NO_TGT:\n\
         \x20   setp.eq.u32 %p10, %r3, 0;\n\
         \x20   @%p10 bra L_CCE_FWD_IGN;\n\
         \x20   lg2.approx.f32 %f11, %f5;\n\
         \x20   mul.f32 %f11, %f11, 0f3F317218;\n\
         \x20   add.f32 %f11, %f4, %f11;\n\
         \x20   add.u64 %rd22, %rd5, %rd21;\n\
         \x20   st.global.f32 [%rd22], %f11;\n\
         \x20   add.u64 %rd23, %rd4, %rd21;\n\
         \x20   st.global.f32 [%rd23], %f0;\n\
         \x20   bra L_CCE_FWD_DONE;\n\
         L_CCE_FWD_IGN:\n\
         \x20   setp.ne.u32 %p7, %r2, 0;\n\
         \x20   @%p7 bra L_CCE_FWD_DONE;\n\
         \x20   shl.b64 %rd21, %rd10, 2;\n\
         \x20   add.u64 %rd22, %rd4, %rd21;\n\
         \x20   st.global.f32 [%rd22], %f0;\n\
         \x20   add.u64 %rd23, %rd5, %rd21;\n\
         \x20   st.global.f32 [%rd23], %f0;\n\
         L_CCE_FWD_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits warp-parallel PTX 8.0 (`sm_80`) Cut Cross-Entropy backward `d_hidden` kernel (1 warp per token).
fn emit_ptx_cut_cross_entropy_bwd_dh(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_h,\n\
         \x20   .param .u64 p_w,\n\
         \x20   .param .u64 p_t,\n\
         \x20   .param .u64 p_lse,\n\
         \x20   .param .u64 p_dloss,\n\
         \x20   .param .u64 p_dh,\n\
         \x20   .param .s64 p_ignore,\n\
         \x20   .param .u64 p_n,\n\
         \x20   .param .u64 p_d,\n\
         \x20   .param .u64 p_v\n\
         ) {{\n\
         \x20   .reg .pred %p<9>;\n\
         \x20   .reg .b32 %r<4>;\n\
         \x20   .reg .b64 %rd<26>;\n\
         \x20   .reg .f32 %f<16>;\n\
         \x20   ld.param.u64 %rd1, [p_h];\n\
         \x20   ld.param.u64 %rd2, [p_w];\n\
         \x20   ld.param.u64 %rd3, [p_t];\n\
         \x20   ld.param.u64 %rd4, [p_lse];\n\
         \x20   ld.param.u64 %rd5, [p_dloss];\n\
         \x20   ld.param.u64 %rd6, [p_dh];\n\
         \x20   ld.param.s64 %rd7, [p_ignore];\n\
         \x20   ld.param.u64 %rd8, [p_n];\n\
         \x20   ld.param.u64 %rd9, [p_d];\n\
         \x20   ld.param.u64 %rd10, [p_v];\n\
         \x20   mov.u32 %r1, %ctaid.x;\n\
         \x20   cvt.u64.u32 %rd11, %r1;\n\
         \x20   setp.ge.u64 %p1, %rd11, %rd8;\n\
         \x20   @%p1 bra L_CCE_DH_DONE;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   mov.f32 %f0, 0f00000000;\n\
         \x20   mul.lo.u64 %rd12, %rd11, %rd9;\n\
         \x20   shl.b64 %rd12, %rd12, 2;\n\
         \x20   add.u64 %rd13, %rd1, %rd12;\n\
         \x20   add.u64 %rd14, %rd6, %rd12;\n\
         \x20   cvt.u64.u32 %rd15, %r2;\n\
         L_CCE_DH_ZERO:\n\
         \x20   setp.ge.u64 %p2, %rd15, %rd9;\n\
         \x20   @%p2 bra L_CCE_DH_ZDONE;\n\
         \x20   shl.b64 %rd16, %rd15, 2;\n\
         \x20   add.u64 %rd17, %rd14, %rd16;\n\
         \x20   st.global.f32 [%rd17], %f0;\n\
         \x20   add.u64 %rd15, %rd15, 32;\n\
         \x20   bra L_CCE_DH_ZERO;\n\
         L_CCE_DH_ZDONE:\n\
         \x20   shl.b64 %rd16, %rd11, 3;\n\
         \x20   add.u64 %rd17, %rd3, %rd16;\n\
         \x20   ld.global.s64 %rd18, [%rd17];\n\
         \x20   setp.eq.s64 %p3, %rd18, %rd7;\n\
         \x20   setp.lt.s64 %p4, %rd18, 0;\n\
         \x20   setp.ge.u64 %p5, %rd18, %rd10;\n\
         \x20   or.pred %p3, %p3, %p4;\n\
         \x20   or.pred %p3, %p3, %p5;\n\
         \x20   @%p3 bra L_CCE_DH_DONE;\n\
         \x20   shl.b64 %rd16, %rd11, 2;\n\
         \x20   add.u64 %rd17, %rd4, %rd16;\n\
         \x20   ld.global.f32 %f4, [%rd17];\n\
         \x20   add.u64 %rd17, %rd5, %rd16;\n\
         \x20   ld.global.f32 %f5, [%rd17];\n\
         \x20   mov.f32 %f12, 0f00000000;\n\
         \x20   mov.u64 %rd19, 0;\n\
         L_CCE_DH_V:\n\
         \x20   setp.ge.u64 %p6, %rd19, %rd10;\n\
         \x20   @%p6 bra L_CCE_DH_TGT;\n\
         \x20   setp.eq.s64 %p8, %rd19, %rd18;\n\
         \x20   @%p8 bra L_CCE_DH_VNEXT;\n\
         \x20   mul.lo.u64 %rd20, %rd19, %rd9;\n\
         \x20   shl.b64 %rd20, %rd20, 2;\n\
         \x20   add.u64 %rd20, %rd2, %rd20;\n\
         \x20   cvt.u64.u32 %rd15, %r2;\n\
         \x20   mov.f32 %f1, 0f00000000;\n\
         L_CCE_DH_DOT:\n\
         \x20   setp.ge.u64 %p7, %rd15, %rd9;\n\
         \x20   @%p7 bra L_CCE_DH_DOTDONE;\n\
         \x20   shl.b64 %rd21, %rd15, 2;\n\
         \x20   add.u64 %rd22, %rd13, %rd21;\n\
         \x20   ld.global.f32 %f2, [%rd22];\n\
         \x20   add.u64 %rd23, %rd20, %rd21;\n\
         \x20   ld.global.f32 %f3, [%rd23];\n\
         \x20   fma.rn.f32 %f1, %f2, %f3, %f1;\n\
         \x20   add.u64 %rd15, %rd15, 32;\n\
         \x20   bra L_CCE_DH_DOT;\n\
         L_CCE_DH_DOTDONE:\n\
         \x20   shfl.sync.bfly.b32 %f6, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f6;\n\
         \x20   shfl.sync.bfly.b32 %f6, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f6;\n\
         \x20   shfl.sync.bfly.b32 %f6, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f6;\n\
         \x20   shfl.sync.bfly.b32 %f6, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f6;\n\
         \x20   shfl.sync.bfly.b32 %f6, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f6;\n\
         \x20   sub.f32 %f7, %f1, %f4;\n\
         \x20   min.f32 %f7, %f7, %f0;\n\
         \x20   mul.f32 %f7, %f7, 0f3FB8AA3B;\n\
         \x20   ex2.approx.f32 %f7, %f7;\n\
         \x20   add.f32 %f12, %f12, %f7;\n\
         \x20   mul.f32 %f9, %f5, %f7;\n\
         \x20   cvt.u64.u32 %rd15, %r2;\n\
         L_CCE_DH_ACC:\n\
         \x20   setp.ge.u64 %p7, %rd15, %rd9;\n\
         \x20   @%p7 bra L_CCE_DH_VNEXT;\n\
         \x20   shl.b64 %rd21, %rd15, 2;\n\
         \x20   add.u64 %rd22, %rd14, %rd21;\n\
         \x20   ld.global.f32 %f10, [%rd22];\n\
         \x20   add.u64 %rd23, %rd20, %rd21;\n\
         \x20   ld.global.f32 %f11, [%rd23];\n\
         \x20   fma.rn.f32 %f10, %f9, %f11, %f10;\n\
         \x20   st.global.f32 [%rd22], %f10;\n\
         \x20   add.u64 %rd15, %rd15, 32;\n\
         \x20   bra L_CCE_DH_ACC;\n\
         L_CCE_DH_VNEXT:\n\
         \x20   add.u64 %rd19, %rd19, 1;\n\
         \x20   bra L_CCE_DH_V;\n\
         L_CCE_DH_TGT:\n\
         \x20   neg.f32 %f8, %f5;\n\
         \x20   mul.f32 %f9, %f8, %f12;\n\
         \x20   mul.lo.u64 %rd20, %rd18, %rd9;\n\
         \x20   shl.b64 %rd20, %rd20, 2;\n\
         \x20   add.u64 %rd20, %rd2, %rd20;\n\
         \x20   cvt.u64.u32 %rd15, %r2;\n\
         L_CCE_DH_TGT_ACC:\n\
         \x20   setp.ge.u64 %p7, %rd15, %rd9;\n\
         \x20   @%p7 bra L_CCE_DH_DONE;\n\
         \x20   shl.b64 %rd21, %rd15, 2;\n\
         \x20   add.u64 %rd22, %rd14, %rd21;\n\
         \x20   ld.global.f32 %f10, [%rd22];\n\
         \x20   add.u64 %rd23, %rd20, %rd21;\n\
         \x20   ld.global.f32 %f11, [%rd23];\n\
         \x20   fma.rn.f32 %f10, %f9, %f11, %f10;\n\
         \x20   st.global.f32 [%rd22], %f10;\n\
         \x20   add.u64 %rd15, %rd15, 32;\n\
         \x20   bra L_CCE_DH_TGT_ACC;\n\
         L_CCE_DH_DONE:\n\\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits warp-parallel PTX 8.0 (`sm_80`) Cut Cross-Entropy backward `d_weight` kernel (1 warp per vocab row).
fn emit_ptx_cut_cross_entropy_bwd_dw(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_h,\n\
         \x20   .param .u64 p_w,\n\
         \x20   .param .u64 p_t,\n\
         \x20   .param .u64 p_lse,\n\
         \x20   .param .u64 p_dloss,\n\
         \x20   .param .u64 p_dw,\n\
         \x20   .param .s64 p_ignore,\n\
         \x20   .param .u64 p_n,\n\
         \x20   .param .u64 p_d,\n\
         \x20   .param .u64 p_v\n\
         ) {{\n\
         \x20   .reg .pred %p<9>;\n\
         \x20   .reg .b32 %r<4>;\n\
         \x20   .reg .b64 %rd<26>;\n\
         \x20   .reg .f32 %f<16>;\n\
         \x20   ld.param.u64 %rd1, [p_h];\n\
         \x20   ld.param.u64 %rd2, [p_w];\n\
         \x20   ld.param.u64 %rd3, [p_t];\n\
         \x20   ld.param.u64 %rd4, [p_lse];\n\
         \x20   ld.param.u64 %rd5, [p_dloss];\n\
         \x20   ld.param.u64 %rd6, [p_dw];\n\
         \x20   ld.param.s64 %rd7, [p_ignore];\n\
         \x20   ld.param.u64 %rd8, [p_n];\n\
         \x20   ld.param.u64 %rd9, [p_d];\n\
         \x20   ld.param.u64 %rd10, [p_v];\n\
         \x20   mov.u32 %r1, %ctaid.x;\n\
         \x20   cvt.u64.u32 %rd11, %r1;\n\
         \x20   setp.ge.u64 %p1, %rd11, %rd10;\n\
         \x20   @%p1 bra L_CCE_DW_DONE;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   mov.f32 %f0, 0f00000000;\n\
         \x20   mul.lo.u64 %rd12, %rd11, %rd9;\n\
         \x20   shl.b64 %rd12, %rd12, 2;\n\
         \x20   add.u64 %rd13, %rd2, %rd12;\n\
         \x20   add.u64 %rd14, %rd6, %rd12;\n\
         \x20   cvt.u64.u32 %rd15, %r2;\n\
         L_CCE_DW_ZERO:\n\
         \x20   setp.ge.u64 %p2, %rd15, %rd9;\n\
         \x20   @%p2 bra L_CCE_DW_ZDONE;\n\
         \x20   shl.b64 %rd16, %rd15, 2;\n\
         \x20   add.u64 %rd17, %rd14, %rd16;\n\
         \x20   st.global.f32 [%rd17], %f0;\n\
         \x20   add.u64 %rd15, %rd15, 32;\n\
         \x20   bra L_CCE_DW_ZERO;\n\
         L_CCE_DW_ZDONE:\n\
         \x20   mov.u64 %rd19, 0;\n\
         L_CCE_DW_T:\n\
         \x20   setp.ge.u64 %p6, %rd19, %rd8;\n\
         \x20   @%p6 bra L_CCE_DW_DONE;\n\
         \x20   shl.b64 %rd16, %rd19, 3;\n\
         \x20   add.u64 %rd17, %rd3, %rd16;\n\
         \x20   ld.global.s64 %rd18, [%rd17];\n\
         \x20   setp.eq.s64 %p3, %rd18, %rd7;\n\
         \x20   setp.lt.s64 %p4, %rd18, 0;\n\
         \x20   setp.ge.u64 %p5, %rd18, %rd10;\n\
         \x20   or.pred %p3, %p3, %p4;\n\
         \x20   or.pred %p3, %p3, %p5;\n\
         \x20   @%p3 bra L_CCE_DW_TNEXT;\n\
         \x20   mul.lo.u64 %rd20, %rd19, %rd9;\n\
         \x20   shl.b64 %rd20, %rd20, 2;\n\
         \x20   add.u64 %rd20, %rd1, %rd20;\n\
         \x20   cvt.u64.u32 %rd15, %r2;\n\
         \x20   mov.f32 %f1, 0f00000000;\n\
         L_CCE_DW_DOT:\n\
         \x20   setp.ge.u64 %p7, %rd15, %rd9;\n\
         \x20   @%p7 bra L_CCE_DW_DOTDONE;\n\
         \x20   shl.b64 %rd21, %rd15, 2;\n\
         \x20   add.u64 %rd22, %rd20, %rd21;\n\
         \x20   ld.global.f32 %f2, [%rd22];\n\
         \x20   add.u64 %rd23, %rd13, %rd21;\n\
         \x20   ld.global.f32 %f3, [%rd23];\n\
         \x20   fma.rn.f32 %f1, %f2, %f3, %f1;\n\
         \x20   add.u64 %rd15, %rd15, 32;\n\
         \x20   bra L_CCE_DW_DOT;\n\
         L_CCE_DW_DOTDONE:\n\
         \x20   shfl.sync.bfly.b32 %f6, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f6;\n\
         \x20   shfl.sync.bfly.b32 %f6, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f6;\n\
         \x20   shfl.sync.bfly.b32 %f6, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f6;\n\
         \x20   shfl.sync.bfly.b32 %f6, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f6;\n\
         \x20   shfl.sync.bfly.b32 %f6, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f6;\n\
         \x20   shl.b64 %rd16, %rd19, 2;\n\
         \x20   add.u64 %rd17, %rd4, %rd16;\n\
         \x20   ld.global.f32 %f4, [%rd17];\n\
         \x20   add.u64 %rd17, %rd5, %rd16;\n\
         \x20   ld.global.f32 %f5, [%rd17];\n\
         \x20   sub.f32 %f7, %f1, %f4;\n\
         \x20   min.f32 %f7, %f7, %f0;\n\
         \x20   mul.f32 %f7, %f7, 0f3FB8AA3B;\n\
         \x20   ex2.approx.f32 %f7, %f7;\n\
         \x20   setp.eq.s64 %p8, %rd11, %rd18;\n\
         \x20   sub.f32 %f8, %f7, 0f3F800000;\n\
         \x20   selp.f32 %f7, %f8, %f7, %p8;\n\
         \x20   mul.f32 %f9, %f5, %f7;\n\
         \x20   cvt.u64.u32 %rd15, %r2;\n\
         L_CCE_DW_ACC:\n\
         \x20   setp.ge.u64 %p7, %rd15, %rd9;\n\
         \x20   @%p7 bra L_CCE_DW_TNEXT;\n\
         \x20   shl.b64 %rd21, %rd15, 2;\n\
         \x20   add.u64 %rd22, %rd14, %rd21;\n\
         \x20   ld.global.f32 %f10, [%rd22];\n\
         \x20   add.u64 %rd23, %rd20, %rd21;\n\
         \x20   ld.global.f32 %f11, [%rd23];\n\
         \x20   fma.rn.f32 %f10, %f9, %f11, %f10;\n\
         \x20   st.global.f32 [%rd22], %f10;\n\
         \x20   add.u64 %rd15, %rd15, 32;\n\
         \x20   bra L_CCE_DW_ACC;\n\
         L_CCE_DW_TNEXT:\n\
         \x20   add.u64 %rd19, %rd19, 1;\n\
         \x20   bra L_CCE_DW_T;\n\
         L_CCE_DW_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

fn emit_ptx_rmsnorm_2d(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_w,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .f32 p_eps,\n\
         \x20   .param .u64 p_rows,\n\
         \x20   .param .u64 p_cols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem[8];\n\
         \x20   .reg .pred %p<8>;\n\
         \x20   .reg .b32 %r<8>;\n\
         \x20   .reg .b64 %rd<18>;\n\
         \x20   .reg .f32 %f<32>;\n\
         \x20   ld.param.u64 %rd1, [p_x];\n\
         \x20   ld.param.u64 %rd2, [p_w];\n\
         \x20   ld.param.u64 %rd3, [p_out];\n\
         \x20   ld.param.f32 %f1, [p_eps];\n\
         \x20   ld.param.u64 %rd4, [p_rows];\n\
         \x20   ld.param.u64 %rd5, [p_cols];\n\
         \x20   mov.u32 %r1, %ctaid.x;\n\
         \x20   cvt.u64.u32 %rd6, %r1;\n\
         \x20   setp.ge.u64 %p1, %rd6, %rd4;\n\
         \x20   @%p1 bra L_RMS_DONE;\n\
         \x20   setp.eq.u64 %p1, %rd5, 0;\n\
         \x20   @%p1 bra L_RMS_DONE;\n\
         \x20   or.b64 %rd14, %rd1, %rd2;\n\
         \x20   or.b64 %rd14, %rd14, %rd3;\n\
         \x20   and.b64 %rd14, %rd14, 15;\n\
         \x20   and.b64 %rd15, %rd5, 3;\n\
         \x20   or.b64 %rd14, %rd14, %rd15;\n\
         \x20   setp.eq.u64 %p5, %rd14, 0;\n\
         \x20   mul.lo.u64 %rd7, %rd6, %rd5;\n\
         \x20   shl.b64 %rd7, %rd7, 2;\n\
         \x20   add.u64 %rd1, %rd1, %rd7;\n\
         \x20   add.u64 %rd3, %rd3, %rd7;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   cvt.u64.u32 %rd8, %r2;\n\
         \x20   mov.f32 %f2, 0f00000000;\n\
         \x20   @!%p5 bra L_RMS_SUM;\n\
         \x20   shr.u64 %rd16, %rd5, 2;\n\
         \x20   mov.f32 %f16, 0f00000000;\n\
         \x20   mov.f32 %f17, 0f00000000;\n\
         \x20   mov.f32 %f18, 0f00000000;\n\
         \x20   mov.f32 %f19, 0f00000000;\n\
         L_RMS_V4_SUM:\n\
         \x20   setp.ge.u64 %p2, %rd8, %rd16;\n\
         \x20   @%p2 bra L_RMS_V4_SUM_END;\n\
         \x20   shl.b64 %rd9, %rd8, 4;\n\
         \x20   add.u64 %rd10, %rd1, %rd9;\n\
         \x20   ld.global.v4.f32 {{%f20, %f21, %f22, %f23}}, [%rd10];\n\
         \x20   fma.rn.f32 %f16, %f20, %f20, %f16;\n\
         \x20   fma.rn.f32 %f17, %f21, %f21, %f17;\n\
         \x20   fma.rn.f32 %f18, %f22, %f22, %f18;\n\
         \x20   fma.rn.f32 %f19, %f23, %f23, %f19;\n\
         \x20   add.u64 %rd8, %rd8, 256;\n\
         \x20   bra L_RMS_V4_SUM;\n\
         L_RMS_V4_SUM_END:\n\
         \x20   add.f32 %f16, %f16, %f17;\n\
         \x20   add.f32 %f18, %f18, %f19;\n\
         \x20   add.f32 %f2, %f16, %f18;\n\
         \x20   bra L_RMS_REDUCE;\n\
         L_RMS_SUM:\n\
         \x20   setp.ge.u64 %p2, %rd8, %rd5;\n\
         \x20   @%p2 bra L_RMS_REDUCE;\n\
         \x20   shl.b64 %rd9, %rd8, 2;\n\
         \x20   add.u64 %rd10, %rd1, %rd9;\n\
         \x20   ld.global.f32 %f3, [%rd10];\n\
         \x20   fma.rn.f32 %f2, %f3, %f3, %f2;\n\
         \x20   add.u64 %rd8, %rd8, 256;\n\
         \x20   bra L_RMS_SUM;\n\
         L_RMS_REDUCE:\n\
         \x20   shfl.sync.bfly.b32 %f4, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f4;\n\
         \x20   shfl.sync.bfly.b32 %f4, %f2, 8,  31, 0xffffffff; add.f32 %f2, %f2, %f4;\n\
         \x20   shfl.sync.bfly.b32 %f4, %f2, 4,  31, 0xffffffff; add.f32 %f2, %f2, %f4;\n\
         \x20   shfl.sync.bfly.b32 %f4, %f2, 2,  31, 0xffffffff; add.f32 %f2, %f2, %f4;\n\
         \x20   shfl.sync.bfly.b32 %f4, %f2, 1,  31, 0xffffffff; add.f32 %f2, %f2, %f4;\n\
         \x20   and.b32 %r3, %r2, 31;\n\
         \x20   setp.ne.u32 %p4, %r3, 0;\n\
         \x20   @%p4 bra L_RMS_SYNC;\n\
         \x20   shr.u32 %r4, %r2, 5;\n\
         \x20   cvt.u64.u32 %rd12, %r4;\n\
         \x20   shl.b64 %rd12, %rd12, 2;\n\
         \x20   mov.u64 %rd13, smem;\n\
         \x20   add.u64 %rd13, %rd13, %rd12;\n\
         \x20   st.shared.f32 [%rd13], %f2;\n\
         L_RMS_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   ld.shared.f32 %f11, [smem];\n\
         \x20   ld.shared.f32 %f12, [smem+4];\n\
         \x20   ld.shared.f32 %f13, [smem+8];\n\
         \x20   ld.shared.f32 %f14, [smem+12];\n\
         \x20   ld.shared.f32 %f24, [smem+16];\n\
         \x20   ld.shared.f32 %f25, [smem+20];\n\
         \x20   ld.shared.f32 %f26, [smem+24];\n\
         \x20   ld.shared.f32 %f27, [smem+28];\n\
         \x20   add.f32 %f11, %f11, %f12;\n\
         \x20   add.f32 %f13, %f13, %f14;\n\
         \x20   add.f32 %f24, %f24, %f25;\n\
         \x20   add.f32 %f26, %f26, %f27;\n\
         \x20   add.f32 %f11, %f11, %f13;\n\
         \x20   add.f32 %f24, %f24, %f26;\n\
         \x20   add.f32 %f2, %f11, %f24;\n\
         \x20   cvt.rn.f32.u64 %f5, %rd5;\n\
         \x20   div.rn.f32 %f6, %f2, %f5;\n\
         \x20   add.f32 %f6, %f6, %f1;\n\
         \x20   rsqrt.approx.f32 %f7, %f6;\n\
         \x20   cvt.u64.u32 %rd8, %r2;\n\
         \x20   @!%p5 bra L_RMS_WRITE;\n\
         L_RMS_V4_WRITE:\n\
         \x20   setp.ge.u64 %p3, %rd8, %rd16;\n\
         \x20   @%p3 bra L_RMS_DONE;\n\
         \x20   shl.b64 %rd9, %rd8, 4;\n\
         \x20   add.u64 %rd10, %rd1, %rd9;\n\
         \x20   ld.global.v4.f32 {{%f20, %f21, %f22, %f23}}, [%rd10];\n\
         \x20   add.u64 %rd11, %rd2, %rd9;\n\
         \x20   ld.global.v4.f32 {{%f24, %f25, %f26, %f27}}, [%rd11];\n\
         \x20   mul.f32 %f20, %f20, %f7; mul.f32 %f20, %f20, %f24;\n\
         \x20   mul.f32 %f21, %f21, %f7; mul.f32 %f21, %f21, %f25;\n\
         \x20   mul.f32 %f22, %f22, %f7; mul.f32 %f22, %f22, %f26;\n\
         \x20   mul.f32 %f23, %f23, %f7; mul.f32 %f23, %f23, %f27;\n\
         \x20   add.u64 %rd10, %rd3, %rd9;\n\
         \x20   st.global.v4.f32 [%rd10], {{%f20, %f21, %f22, %f23}};\n\
         \x20   add.u64 %rd8, %rd8, 256;\n\
         \x20   bra L_RMS_V4_WRITE;\n\
         L_RMS_WRITE:\n\
         \x20   setp.ge.u64 %p3, %rd8, %rd5;\n\
         \x20   @%p3 bra L_RMS_DONE;\n\
         \x20   shl.b64 %rd9, %rd8, 2;\n\
         \x20   add.u64 %rd10, %rd1, %rd9;\n\
         \x20   ld.global.f32 %f8, [%rd10];\n\
         \x20   add.u64 %rd11, %rd2, %rd9;\n\
         \x20   ld.global.f32 %f9, [%rd11];\n\
         \x20   mul.f32 %f10, %f8, %f7;\n\
         \x20   mul.f32 %f10, %f10, %f9;\n\
         \x20   add.u64 %rd10, %rd3, %rd9;\n\
         \x20   st.global.f32 [%rd10], %f10;\n\
         \x20   add.u64 %rd8, %rd8, 256;\n\
         \x20   bra L_RMS_WRITE;\n\
         L_RMS_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits 2D PTX 8.0 (`sm_80`) row-broadcast bias addition (`out[r, c] = x[r, c] + b[c]`).
fn emit_ptx_add_bias_2d(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_b,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_rows,\n\
         \x20   .param .u64 p_cols\n\
         ) {{\n\
         \x20   .reg .pred %p<3>;\n\
         \x20   .reg .b32 %r<6>;\n\
         \x20   .reg .b64 %rd<12>;\n\
         \x20   .reg .f32 %f<4>;\n\
         \x20   ld.param.u64 %rd1, [p_x];\n\
         \x20   ld.param.u64 %rd2, [p_b];\n\
         \x20   ld.param.u64 %rd3, [p_out];\n\
         \x20   ld.param.u64 %rd4, [p_rows];\n\
         \x20   ld.param.u64 %rd5, [p_cols];\n\
         \x20   mov.u32 %r1, %ctaid.y;\n\
         \x20   cvt.u64.u32 %rd6, %r1;\n\
         \x20   setp.ge.u64 %p1, %rd6, %rd4;\n\
         \x20   @%p1 bra L_BIAS_DONE;\n\
         \x20   mov.u32 %r2, %ctaid.x;\n\
         \x20   mov.u32 %r3, %ntid.x;\n\
         \x20   mov.u32 %r4, %tid.x;\n\
         \x20   mad.lo.u32 %r5, %r2, %r3, %r4;\n\
         \x20   cvt.u64.u32 %rd7, %r5;\n\
         \x20   setp.ge.u64 %p2, %rd7, %rd5;\n\
         \x20   @%p2 bra L_BIAS_DONE;\n\
         \x20   mul.lo.u64 %rd8, %rd6, %rd5;\n\
         \x20   add.u64 %rd8, %rd8, %rd7;\n\
         \x20   shl.b64 %rd9, %rd8, 2;\n\
         \x20   shl.b64 %rd10, %rd7, 2;\n\
         \x20   add.u64 %rd11, %rd1, %rd9; ld.global.f32 %f1, [%rd11];\n\
         \x20   add.u64 %rd11, %rd2, %rd10; ld.global.f32 %f2, [%rd11];\n\
         \x20   add.f32 %f3, %f1, %f2;\n\
         \x20   add.u64 %rd11, %rd3, %rd9; st.global.f32 [%rd11], %f3;\n\
         L_BIAS_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits 2D PTX 8.0 (`sm_80`) 256-thread 8-warp online row softmax (`out[r, c] = softmax(x[r, :])[c]`).
fn emit_ptx_row_softmax_2d(out: &mut String, func: &Function) {
    let fname = &func.name;
    let mut body = String::new();
    let _ = writeln!(
        &mut body,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_rows,\n\
         \x20   .param .u64 p_cols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem_m[8];\n\
         \x20   .shared .align 4 .f32 smem_d[8];\n\
         \x20   .reg .pred %p<8>;\n\
         \x20   .reg .b32 %r<8>;\n\
         \x20   .reg .b64 %rd<18>;\n\
         \x20   .reg .f32 %f<32>;\n\
         \x20   ld.param.u64 %rd1, [p_x];\n\
         \x20   ld.param.u64 %rd2, [p_out];\n\
         \x20   ld.param.u64 %rd3, [p_rows];\n\
         \x20   ld.param.u64 %rd4, [p_cols];\n\
         \x20   mov.u32 %r1, %ctaid.x;\n\
         \x20   cvt.u64.u32 %rd5, %r1;\n\
         \x20   setp.ge.u64 %p1, %rd5, %rd3;\n\
         \x20   @%p1 bra L_SM_DONE;\n\
         \x20   setp.eq.u64 %p1, %rd4, 0;\n\
         \x20   @%p1 bra L_SM_DONE;\n\
         \x20   or.b64 %rd14, %rd1, %rd2;\n\
         \x20   and.b64 %rd14, %rd14, 15;\n\
         \x20   and.b64 %rd15, %rd4, 3;\n\
         \x20   or.b64 %rd14, %rd14, %rd15;\n\
         \x20   setp.eq.u64 %p5, %rd14, 0;\n\
         \x20   mul.lo.u64 %rd6, %rd5, %rd4;\n\
         \x20   shl.b64 %rd6, %rd6, 2;\n\
         \x20   add.u64 %rd1, %rd1, %rd6;\n\
         \x20   add.u64 %rd2, %rd2, %rd6;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   cvt.u64.u32 %rd7, %r2;\n\
         \x20   mov.f32 %f1, 0fFF800000;\n\
         \x20   mov.f32 %f2, 0f00000000;\n\
         \x20   @!%p5 bra L_SM_SUM;\n\
         \x20   shr.u64 %rd16, %rd4, 2;\n\
         L_SM_V4_SUM:\n\
         \x20   setp.ge.u64 %p2, %rd7, %rd16;\n\
         \x20   @%p2 bra L_SM_REDUCE;\n\
         \x20   shl.b64 %rd8, %rd7, 4;\n\
         \x20   add.u64 %rd9, %rd1, %rd8;\n\
         \x20   ld.global.v4.f32 {{%f20, %f21, %f22, %f23}}, [%rd9];\n\
         \x20   max.f32 %f24, %f20, %f21;\n\
         \x20   max.f32 %f25, %f22, %f23;\n\
         \x20   max.f32 %f24, %f24, %f25;\n\
         \x20   max.f32 %f25, %f1, %f24;\n\
         \x20   setp.eq.f32 %p7, %f1, %f25;\n\
         \x20   sub.f32 %f26, %f1, %f25;\n\
         \x20   selp.f32 %f26, 0f00000000, %f26, %p7;\n\
         \x20   mul.f32 %f26, %f26, 0f3FB8AA3B;\n\
         \x20   ex2.approx.f32 %f26, %f26;\n\
         \x20   setp.eq.f32 %p6, %f2, 0f00000000;\n\
         \x20   mul.f32 %f2, %f2, %f26;\n\
         \x20   selp.f32 %f2, 0f00000000, %f2, %p6;\n\
         \x20   setp.eq.f32 %p7, %f20, %f25; sub.f32 %f20, %f20, %f25; selp.f32 %f20, 0f00000000, %f20, %p7; mul.f32 %f20, %f20, 0f3FB8AA3B; ex2.approx.f32 %f20, %f20;\n\
         \x20   setp.eq.f32 %p7, %f21, %f25; sub.f32 %f21, %f21, %f25; selp.f32 %f21, 0f00000000, %f21, %p7; mul.f32 %f21, %f21, 0f3FB8AA3B; ex2.approx.f32 %f21, %f21;\n\
         \x20   setp.eq.f32 %p7, %f22, %f25; sub.f32 %f22, %f22, %f25; selp.f32 %f22, 0f00000000, %f22, %p7; mul.f32 %f22, %f22, 0f3FB8AA3B; ex2.approx.f32 %f22, %f22;\n\
         \x20   setp.eq.f32 %p7, %f23, %f25; sub.f32 %f23, %f23, %f25; selp.f32 %f23, 0f00000000, %f23, %p7; mul.f32 %f23, %f23, 0f3FB8AA3B; ex2.approx.f32 %f23, %f23;\n\
         \x20   add.f32 %f20, %f20, %f21;\n\
         \x20   add.f32 %f22, %f22, %f23;\n\
         \x20   add.f32 %f20, %f20, %f22;\n\
         \x20   setp.eq.f32 %p6, %f25, 0fFF800000;\n\
         \x20   selp.f32 %f20, 0f00000000, %f20, %p6;\n\
         \x20   add.f32 %f2, %f2, %f20;\n\
         \x20   mov.f32 %f1, %f25;\n\
         \x20   add.u64 %rd7, %rd7, 256;\n\
         \x20   bra L_SM_V4_SUM;\n\
         L_SM_SUM:\n\
         \x20   setp.ge.u64 %p2, %rd7, %rd4;\n\
         \x20   @%p2 bra L_SM_REDUCE;\n\
         \x20   shl.b64 %rd8, %rd7, 2;\n\
         \x20   add.u64 %rd9, %rd1, %rd8;\n\
         \x20   ld.global.f32 %f20, [%rd9];\n\
         \x20   max.f32 %f25, %f1, %f20;\n\
         \x20   setp.eq.f32 %p7, %f1, %f25;\n\
         \x20   sub.f32 %f26, %f1, %f25;\n\
         \x20   selp.f32 %f26, 0f00000000, %f26, %p7;\n\
         \x20   mul.f32 %f26, %f26, 0f3FB8AA3B;\n\
         \x20   ex2.approx.f32 %f26, %f26;\n\
         \x20   setp.eq.f32 %p6, %f2, 0f00000000;\n\
         \x20   mul.f32 %f2, %f2, %f26;\n\
         \x20   selp.f32 %f2, 0f00000000, %f2, %p6;\n\
         \x20   setp.eq.f32 %p7, %f20, %f25;\n\
         \x20   sub.f32 %f20, %f20, %f25;\n\
         \x20   selp.f32 %f20, 0f00000000, %f20, %p7;\n\
         \x20   mul.f32 %f20, %f20, 0f3FB8AA3B;\n\
         \x20   ex2.approx.f32 %f20, %f20;\n\
         \x20   setp.eq.f32 %p6, %f25, 0fFF800000;\n\
         \x20   selp.f32 %f20, 0f00000000, %f20, %p6;\n\
         \x20   add.f32 %f2, %f2, %f20;\n\
         \x20   mov.f32 %f1, %f25;\n\
         \x20   add.u64 %rd7, %rd7, 256;\n\
         \x20   bra L_SM_SUM;\n\
         L_SM_REDUCE:"
    );
    for off in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            &mut body,
            "    shfl.sync.bfly.b32 %f8, %f1, {off}, 31, 0xffffffff;\n\
             \x20   shfl.sync.bfly.b32 %f9, %f2, {off}, 31, 0xffffffff;\n\
             \x20   max.f32 %f10, %f1, %f8;\n\
             \x20   setp.eq.f32 %p7, %f1, %f10; sub.f32 %f11, %f1, %f10; selp.f32 %f11, 0f00000000, %f11, %p7; mul.f32 %f11, %f11, 0f3FB8AA3B; ex2.approx.f32 %f11, %f11;\n\
             \x20   setp.eq.f32 %p6, %f2, 0f00000000; mul.f32 %f11, %f2, %f11; selp.f32 %f11, 0f00000000, %f11, %p6;\n\
             \x20   setp.eq.f32 %p7, %f8, %f10; sub.f32 %f12, %f8, %f10; selp.f32 %f12, 0f00000000, %f12, %p7; mul.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12;\n\
             \x20   setp.eq.f32 %p6, %f9, 0f00000000; mul.f32 %f12, %f9, %f12; selp.f32 %f12, 0f00000000, %f12, %p6;\n\
             \x20   add.f32 %f2, %f11, %f12;\n\
             \x20   mov.f32 %f1, %f10;"
        );
    }
    let _ = writeln!(
        &mut body,
        "    and.b32 %r3, %r2, 31;\n\
         \x20   setp.ne.u32 %p4, %r3, 0;\n\
         \x20   @%p4 bra L_SM_SYNC;\n\
         \x20   shr.u32 %r4, %r2, 5;\n\
         \x20   cvt.u64.u32 %rd12, %r4;\n\
         \x20   shl.b64 %rd12, %rd12, 2;\n\
         \x20   mov.u64 %rd13, smem_m; add.u64 %rd13, %rd13, %rd12; st.shared.f32 [%rd13], %f1;\n\
         \x20   mov.u64 %rd13, smem_d; add.u64 %rd13, %rd13, %rd12; st.shared.f32 [%rd13], %f2;\n\
         L_SM_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   ld.shared.f32 %f16, [smem_m];\n\
         \x20   ld.shared.f32 %f17, [smem_m+4];\n\
         \x20   ld.shared.f32 %f18, [smem_m+8];\n\
         \x20   ld.shared.f32 %f19, [smem_m+12];\n\
         \x20   ld.shared.f32 %f20, [smem_m+16];\n\
         \x20   ld.shared.f32 %f21, [smem_m+20];\n\
         \x20   ld.shared.f32 %f22, [smem_m+24];\n\
         \x20   ld.shared.f32 %f23, [smem_m+28];\n\
         \x20   max.f32 %f10, %f16, %f17;\n\
         \x20   max.f32 %f11, %f18, %f19;\n\
         \x20   max.f32 %f12, %f20, %f21;\n\
         \x20   max.f32 %f13, %f22, %f23;\n\
         \x20   max.f32 %f10, %f10, %f11;\n\
         \x20   max.f32 %f12, %f12, %f13;\n\
         \x20   max.f32 %f1, %f10, %f12;\n\
         \x20   ld.shared.f32 %f24, [smem_d];\n\
         \x20   ld.shared.f32 %f25, [smem_d+4];\n\
         \x20   ld.shared.f32 %f26, [smem_d+8];\n\
         \x20   ld.shared.f32 %f27, [smem_d+12];\n\
         \x20   ld.shared.f32 %f28, [smem_d+16];\n\
         \x20   ld.shared.f32 %f29, [smem_d+20];\n\
         \x20   ld.shared.f32 %f30, [smem_d+24];\n\
         \x20   ld.shared.f32 %f31, [smem_d+28];\n\
         \x20   mov.f32 %f2, 0f00000000;"
    );
    for w in 0..8 {
        let mf = 16 + w;
        let df = 24 + w;
        let _ = writeln!(
            &mut body,
            "    setp.eq.f32 %p7, %f{mf}, %f1; sub.f32 %f10, %f{mf}, %f1; selp.f32 %f10, 0f00000000, %f10, %p7; mul.f32 %f10, %f10, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10;\n\
             \x20   setp.eq.f32 %p6, %f{df}, 0f00000000; mul.f32 %f10, %f{df}, %f10; selp.f32 %f10, 0f00000000, %f10, %p6;\n\
             \x20   add.f32 %f2, %f2, %f10;"
        );
    }
    let _ = writeln!(
        &mut body,
        "    div.rn.f32 %f3, 0f3F800000, %f2;\n\
         \x20   setp.eq.f32 %p6, %f2, 0f00000000;\n\
         \x20   selp.f32 %f3, 0f00000000, %f3, %p6;\n\
         \x20   setp.eq.f32 %p6, %f1, 0fFF800000;\n\
         \x20   cvt.u64.u32 %rd7, %r2;\n\
         \x20   @!%p5 bra L_SM_WRITE;\n\
         L_SM_V4_WRITE:\n\
         \x20   setp.ge.u64 %p3, %rd7, %rd16;\n\
         \x20   @%p3 bra L_SM_DONE;\n\
         \x20   shl.b64 %rd8, %rd7, 4;\n\
         \x20   add.u64 %rd9, %rd1, %rd8;\n\
         \x20   ld.global.v4.f32 {{%f20, %f21, %f22, %f23}}, [%rd9];\n\
         \x20   setp.eq.f32 %p7, %f20, %f1; sub.f32 %f20, %f20, %f1; selp.f32 %f20, 0f00000000, %f20, %p7; mul.f32 %f20, %f20, 0f3FB8AA3B; ex2.approx.f32 %f20, %f20; mul.f32 %f20, %f20, %f3; selp.f32 %f20, 0f00000000, %f20, %p6;\n\
         \x20   setp.eq.f32 %p7, %f21, %f1; sub.f32 %f21, %f21, %f1; selp.f32 %f21, 0f00000000, %f21, %p7; mul.f32 %f21, %f21, 0f3FB8AA3B; ex2.approx.f32 %f21, %f21; mul.f32 %f21, %f21, %f3; selp.f32 %f21, 0f00000000, %f21, %p6;\n\
         \x20   setp.eq.f32 %p7, %f22, %f1; sub.f32 %f22, %f22, %f1; selp.f32 %f22, 0f00000000, %f22, %p7; mul.f32 %f22, %f22, 0f3FB8AA3B; ex2.approx.f32 %f22, %f22; mul.f32 %f22, %f22, %f3; selp.f32 %f22, 0f00000000, %f22, %p6;\n\
         \x20   setp.eq.f32 %p7, %f23, %f1; sub.f32 %f23, %f23, %f1; selp.f32 %f23, 0f00000000, %f23, %p7; mul.f32 %f23, %f23, 0f3FB8AA3B; ex2.approx.f32 %f23, %f23; mul.f32 %f23, %f23, %f3; selp.f32 %f23, 0f00000000, %f23, %p6;\n\
         \x20   add.u64 %rd9, %rd2, %rd8;\n\
         \x20   st.global.v4.f32 [%rd9], {{%f20, %f21, %f22, %f23}};\n\
         \x20   add.u64 %rd7, %rd7, 256;\n\
         \x20   bra L_SM_V4_WRITE;\n\
         L_SM_WRITE:\n\
         \x20   setp.ge.u64 %p3, %rd7, %rd4;\n\
         \x20   @%p3 bra L_SM_DONE;\n\
         \x20   shl.b64 %rd8, %rd7, 2;\n\
         \x20   add.u64 %rd9, %rd1, %rd8;\n\
         \x20   ld.global.f32 %f20, [%rd9];\n\
         \x20   setp.eq.f32 %p7, %f20, %f1; sub.f32 %f20, %f20, %f1; selp.f32 %f20, 0f00000000, %f20, %p7; mul.f32 %f20, %f20, 0f3FB8AA3B; ex2.approx.f32 %f20, %f20; mul.f32 %f20, %f20, %f3; selp.f32 %f20, 0f00000000, %f20, %p6;\n\
         \x20   add.u64 %rd9, %rd2, %rd8;\n\
         \x20   st.global.f32 [%rd9], %f20;\n\
         \x20   add.u64 %rd7, %rd7, 256;\n\
         \x20   bra L_SM_WRITE;\n\
         L_SM_DONE:\n\
         \x20   ret;\n\
         }}"
    );
    let _ = writeln!(out, "{body}");
}

/// Computes exact dynamic PTX `.reg` declarations by scanning all referenced virtual registers
/// (`%p<N>`, `%r<N>`, `%rd<N>`, `%f<N>`, `%fd<N>`) in a PTX kernel body. Eliminates any hardcoded
/// small register cap and prevents register-index overflow on NVIDIA `ptxas`.
fn compute_ptx_reg_decls(body: &str) -> String {
    let bytes = body.as_bytes();
    let len = bytes.len();
    let mut max_p: Option<usize> = None;
    let mut max_rs: Option<usize> = None;
    let mut max_r: Option<usize> = None;
    let mut max_rd: Option<usize> = None;
    let mut max_f: Option<usize> = None;
    let mut max_fd: Option<usize> = None;

    let mut i = 0;
    while i < len {
        if bytes[i] == b'%' {
            let mut j = i + 1;
            let cls = if j + 1 < len && bytes[j] == b'r' && bytes[j + 1] == b'd' {
                j += 2;
                0u8 // %rd
            } else if j + 1 < len && bytes[j] == b'r' && bytes[j + 1] == b's' {
                j += 2;
                5u8 // %rs (.b16)
            } else if j + 1 < len && bytes[j] == b'f' && bytes[j + 1] == b'd' {
                j += 2;
                1u8 // %fd
            } else if j < len && bytes[j] == b'r' {
                j += 1;
                2u8 // %r
            } else if j < len && bytes[j] == b'f' {
                j += 1;
                3u8 // %f
            } else if j < len && bytes[j] == b'p' {
                j += 1;
                4u8 // %p
            } else {
                255u8
            };
            if cls != 255 && j < len && bytes[j].is_ascii_digit() {
                let start = j;
                while j < len && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                let boundary_ok = j >= len
                    || (!bytes[j].is_ascii_alphanumeric() && bytes[j] != b'_');
                if boundary_ok {
                    if let Ok(idx) = body[start..j].parse::<usize>() {
                        let slot = match cls {
                            0 => &mut max_rd,
                            1 => &mut max_fd,
                            2 => &mut max_r,
                            3 => &mut max_f,
                            5 => &mut max_rs,
                            _ => &mut max_p,
                        };
                        *slot = Some(slot.map_or(idx, |m| m.max(idx)));
                    }
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }

    let mut decls = String::new();
    if let Some(m) = max_p {
        let _ = writeln!(&mut decls, "    .reg .pred %p<{}>;", m + 1);
    }
    if let Some(m) = max_rs {
        let _ = writeln!(&mut decls, "    .reg .b16 %rs<{}>;", m + 1);
    }
    if let Some(m) = max_r {
        let _ = writeln!(&mut decls, "    .reg .b32 %r<{}>;", m + 1);
    }
    if let Some(m) = max_rd {
        let _ = writeln!(&mut decls, "    .reg .b64 %rd<{}>;", m + 1);
    }
    if let Some(m) = max_f {
        let _ = writeln!(&mut decls, "    .reg .f32 %f<{}>;", m + 1);
    }
    if let Some(m) = max_fd {
        let _ = writeln!(&mut decls, "    .reg .f64 %fd<{}>;", m + 1);
    }
    decls
}

/// Emits a full 32-lane warp butterfly sum reduction using PTX 8.0 `shfl.sync.bfly.b32`.
fn emit_ptx_warp_shfl_reduce_sum(body: &mut String, acc_reg: &str, tmp_reg: &str) {
    for off in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            body,
            "    shfl.sync.bfly.b32 {tmp_reg}, {acc_reg}, {off}, 31, 0xffffffff;\n\
             \x20   add.f32 {acc_reg}, {acc_reg}, {tmp_reg};"
        );
    }
}

/// Emits a deterministic two-stage PTX 8.0 warp-shuffle + `.shared` block reduction (up to 32 warps = 1024 threads).
/// When `per_cta_store` is true, thread 0 stores CTA `ctaid.x`'s partials to `out_ptr_reg[ctaid.x * k + idx]`
/// (ZERO `atom.global.add.f32`, 100% bitwise deterministic!). When false, thread 0 stores directly to `out_ptr_reg[idx]`.
/// Expects `%r0 = %ctaid.x`, `%r1 = %ntid.x`, `%r2 = %tid.x`. Uses `%r6..%r9`, `%rd10..%rd12`, `%f18`, `%p3..%p6`.
fn emit_ptx_block_reduce_to_global_store(
    body: &mut String,
    out_ptr_reg: &str,
    acc_regs: &[&str],
    smem_names: &[&str],
    lbl: &str,
    per_cta_store: bool,
) {
    for acc in acc_regs {
        emit_ptx_warp_shfl_reduce_sum(body, acc, "%f18");
    }
    let _ = writeln!(
        body,
        "    and.b32 %r6, %r2, 31;\n\
         \x20   shr.u32 %r7, %r2, 5;\n\
         \x20   setp.ne.u32 %p3, %r6, 0;\n\
         \x20   @%p3 bra {lbl}_SYNC;\n\
         \x20   cvt.u64.u32 %rd10, %r7;\n\
         \x20   shl.b64 %rd10, %rd10, 2;"
    );
    for (acc, smem) in acc_regs.iter().zip(smem_names.iter()) {
        let _ = writeln!(
            body,
            "    mov.u64 %rd11, {smem};\n\
             \x20   add.u64 %rd11, %rd11, %rd10;\n\
             \x20   st.shared.f32 [%rd11], {acc};"
        );
    }
    let _ = writeln!(
        body,
        "{lbl}_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ge.u32 %p4, %r2, 32;\n\
         \x20   @%p4 bra {lbl}_DONE;\n\
         \x20   shr.u32 %r8, %r1, 5;\n\
         \x20   setp.lt.u32 %p5, %r2, %r8;\n\
         \x20   cvt.u64.u32 %rd10, %r2;\n\
         \x20   shl.b64 %rd10, %rd10, 2;"
    );
    for (acc, smem) in acc_regs.iter().zip(smem_names.iter()) {
        let _ = writeln!(
            body,
            "    mov.f32 {acc}, 0f00000000;\n\
             \x20   mov.u64 %rd11, {smem};\n\
             \x20   add.u64 %rd11, %rd11, %rd10;\n\
             \x20   @%p5 ld.shared.f32 {acc}, [%rd11];"
        );
    }
    for acc in acc_regs {
        emit_ptx_warp_shfl_reduce_sum(body, acc, "%f18");
    }
    let _ = writeln!(
        body,
        "    setp.ne.u32 %p6, %r2, 0;\n\
         \x20   @%p6 bra {lbl}_DONE;"
    );
    let base_reg = if per_cta_store {
        let stride_bytes = (acc_regs.len() * 4) as u32;
        let _ = writeln!(
            body,
            "    mul.lo.u32 %r9, %r0, {stride_bytes};\n\
             \x20   cvt.u64.u32 %rd12, %r9;\n\
             \x20   add.u64 %rd12, {out_ptr_reg}, %rd12;"
        );
        "%rd12"
    } else {
        out_ptr_reg
    };
    for (idx, acc) in acc_regs.iter().enumerate() {
        if idx == 0 {
            let _ = writeln!(body, "    st.global.f32 [{base_reg}], {acc};");
        } else {
            let off = idx * 4;
            let _ = writeln!(body, "    st.global.f32 [{base_reg}+{off}], {acc};");
        }
    }
    let _ = writeln!(body, "{lbl}_DONE:\n    ret;");
}

/// Emits Pass 2 deterministic single-CTA reduction over `p_scratch[0..p_nblocks-1]` (`k` f32 stats per CTA)
/// into `p_out[0..k-1]`. Bitwise identical on every run (zero `atom.global.add.f32`).
fn emit_ptx_deterministic_pass2_reduce(out: &mut String, entry_name: &str, k: usize) {
    let mut body = String::new();
    let stride_bytes = (k * 4) as u64;
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd0, [p_scratch];\n\
         \x20   ld.param.u64 %rd1, [p_out];\n\
         \x20   ld.param.u64 %rd2, [p_nblocks];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   mov.u32 %r1, %ntid.x;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   cvt.u64.u32 %rd4, %r2;\n\
         \x20   cvt.u64.u32 %rd5, %r1;"
    );
    for s in 0..k {
        let _ = writeln!(&mut body, "    mov.f32 %f{s}, 0f00000000;");
    }
    let _ = writeln!(
        &mut body,
        "L_P2_LOOP:\n\
         \x20   setp.ge.u64 %p0, %rd4, %rd2;\n\
         \x20   @%p0 bra L_P2_RED;\n\
         \x20   mul.lo.u64 %rd6, %rd4, {stride_bytes};\n\
         \x20   add.u64 %rd7, %rd0, %rd6;"
    );
    for s in 0..k {
        let off = s * 4;
        if off == 0 {
            let _ = writeln!(&mut body, "    ld.global.f32 %f10, [%rd7];");
        } else {
            let _ = writeln!(&mut body, "    ld.global.f32 %f10, [%rd7+{off}];");
        }
        let _ = writeln!(&mut body, "    add.f32 %f{s}, %f{s}, %f10;");
    }
    let _ = writeln!(
        &mut body,
        "    add.u64 %rd4, %rd4, %rd5;\n\
         \x20   bra L_P2_LOOP;\n\
         L_P2_RED:"
    );
    let acc_names: Vec<String> = (0..k).map(|s| format!("%f{s}")).collect();
    let acc_refs: Vec<&str> = acc_names.iter().map(|s| s.as_str()).collect();
    let smem_names: Vec<String> = (0..k).map(|s| format!("smem_{s}")).collect();
    let smem_refs: Vec<&str> = smem_names.iter().map(|s| s.as_str()).collect();
    emit_ptx_block_reduce_to_global_store(&mut body, "%rd1", &acc_refs, &smem_refs, "L_P2", false);
    let regs = compute_ptx_reg_decls(&body);
    let mut smem_decls = String::new();
    for s in 0..k {
        let _ = writeln!(&mut smem_decls, "    .shared .align 4 .f32 smem_{s}[32];");
    }
    let _ = writeln!(
        out,
        ".visible .entry {entry_name}(\n\
         \x20   .param .u64 p_scratch,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_nblocks\n\
         ) {{\n\
         {smem_decls}{regs}{body}}}\n"
    );
}

/// Emits PTX 8.0 deterministic 2-pass fused TeaCache / SeaCache relative-L1 reduction
/// supporting native `f32`, `bf16`, and `f16` inputs with 128-bit streaming vector loads
/// (`ld.global.cs.v4`), dual FP32 accumulators, and scalar tail/unaligned fallback:
/// `out_stats[0] = sum(|cur[i] - prev[i]|)`, `out_stats[1] = sum(|prev[i]|)`.
fn emit_ptx_rel_l1_reduce(out: &mut String, func: &Function, elem: ElemTy) {
    let fname = &func.name;
    let (shift_elem, shift_vw, scalar_load_ptx, vec_body_ptx) = match elem {
        ElemTy::BF16 => {
            let mut vb = String::from(
                "    ld.global.cs.v4.u32 {%r10, %r11, %r12, %r13}, [%rd7];\n\
                 \x20   ld.global.cs.v4.u32 {%r14, %r15, %r16, %r17}, [%rd8];\n",
            );
            for (cw, pw) in [
                ("%r10", "%r14"),
                ("%r11", "%r15"),
                ("%r12", "%r16"),
                ("%r13", "%r17"),
            ] {
                let _ = write!(
                    &mut vb,
                    "    shl.b32 %r20, {cw}, 16;\n\
                     \x20   mov.b32 %f10, %r20;\n\
                     \x20   shl.b32 %r21, {pw}, 16;\n\
                     \x20   mov.b32 %f11, %r21;\n\
                     \x20   sub.f32 %f12, %f10, %f11;\n\
                     \x20   abs.f32 %f12, %f12;\n\
                     \x20   abs.f32 %f13, %f11;\n\
                     \x20   add.f32 %f0, %f0, %f12;\n\
                     \x20   add.f32 %f1, %f1, %f13;\n\
                     \x20   and.b32 %r20, {cw}, 0xFFFF0000U;\n\
                     \x20   mov.b32 %f10, %r20;\n\
                     \x20   and.b32 %r21, {pw}, 0xFFFF0000U;\n\
                     \x20   mov.b32 %f11, %r21;\n\
                     \x20   sub.f32 %f12, %f10, %f11;\n\
                     \x20   abs.f32 %f12, %f12;\n\
                     \x20   abs.f32 %f13, %f11;\n\
                     \x20   add.f32 %f2, %f2, %f12;\n\
                     \x20   add.f32 %f3, %f3, %f13;\n"
                );
            }
            (
                1u32,
                3u32,
                "    ld.global.cs.u16 %rs0, [%rd7];\n\
                 \x20   ld.global.cs.u16 %rs1, [%rd8];\n\
                 \x20   cvt.u32.u16 %r10, %rs0;\n\
                 \x20   cvt.u32.u16 %r11, %rs1;\n\
                 \x20   shl.b32 %r10, %r10, 16;\n\
                 \x20   shl.b32 %r11, %r11, 16;\n\
                 \x20   mov.b32 %f10, %r10;\n\
                 \x20   mov.b32 %f11, %r11;",
                vb,
            )
        }
        ElemTy::F16 => {
            let mut vb = String::from(
                "    ld.global.cs.v4.u32 {%r10, %r11, %r12, %r13}, [%rd7];\n\
                 \x20   ld.global.cs.v4.u32 {%r14, %r15, %r16, %r17}, [%rd8];\n",
            );
            for (cw, pw) in [
                ("%r10", "%r14"),
                ("%r11", "%r15"),
                ("%r12", "%r16"),
                ("%r13", "%r17"),
            ] {
                let _ = write!(
                    &mut vb,
                    "    mov.b32 {{%rs0, %rs1}}, {cw};\n\
                     \x20   mov.b32 {{%rs2, %rs3}}, {pw};\n\
                     \x20   cvt.f32.f16 %f10, %rs0;\n\
                     \x20   cvt.f32.f16 %f11, %rs2;\n\
                     \x20   sub.f32 %f12, %f10, %f11;\n\
                     \x20   abs.f32 %f12, %f12;\n\
                     \x20   abs.f32 %f13, %f11;\n\
                     \x20   add.f32 %f0, %f0, %f12;\n\
                     \x20   add.f32 %f1, %f1, %f13;\n\
                     \x20   cvt.f32.f16 %f10, %rs1;\n\
                     \x20   cvt.f32.f16 %f11, %rs3;\n\
                     \x20   sub.f32 %f12, %f10, %f11;\n\
                     \x20   abs.f32 %f12, %f12;\n\
                     \x20   abs.f32 %f13, %f11;\n\
                     \x20   add.f32 %f2, %f2, %f12;\n\
                     \x20   add.f32 %f3, %f3, %f13;\n"
                );
            }
            (
                1u32,
                3u32,
                "    ld.global.cs.u16 %rs0, [%rd7];\n\
                 \x20   ld.global.cs.u16 %rs1, [%rd8];\n\
                 \x20   cvt.f32.f16 %f10, %rs0;\n\
                 \x20   cvt.f32.f16 %f11, %rs1;",
                vb,
            )
        }
        _ => {
            let vb = String::from(
                "    ld.global.cs.v4.f32 {%f10, %f11, %f12, %f13}, [%rd7];\n\
                 \x20   ld.global.cs.v4.f32 {%f14, %f15, %f16, %f17}, [%rd8];\n\
                 \x20   sub.f32 %f20, %f10, %f14; abs.f32 %f20, %f20; abs.f32 %f21, %f14; add.f32 %f0, %f0, %f20; add.f32 %f1, %f1, %f21;\n\
                 \x20   sub.f32 %f20, %f11, %f15; abs.f32 %f20, %f20; abs.f32 %f21, %f15; add.f32 %f2, %f2, %f20; add.f32 %f3, %f3, %f21;\n\
                 \x20   sub.f32 %f20, %f12, %f16; abs.f32 %f20, %f20; abs.f32 %f21, %f16; add.f32 %f0, %f0, %f20; add.f32 %f1, %f1, %f21;\n\
                 \x20   sub.f32 %f20, %f13, %f17; abs.f32 %f20, %f20; abs.f32 %f21, %f17; add.f32 %f2, %f2, %f20; add.f32 %f3, %f3, %f21;\n",
            );
            (
                2u32,
                2u32,
                "    ld.global.cs.f32 %f10, [%rd7];\n\
                 \x20   ld.global.cs.f32 %f11, [%rd8];",
                vb,
            )
        }
    };
    let mut body = String::new();
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd0, [p_cur];\n\
         \x20   ld.param.u64 %rd1, [p_prev];\n\
         \x20   ld.param.u64 %rd2, [p_scratch];\n\
         \x20   ld.param.u64 %rd3, [p_n];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   mov.u32 %r1, %ntid.x;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   mov.u32 %r3, %nctaid.x;\n\
         \x20   mad.lo.u32 %r4, %r0, %r1, %r2;\n\
         \x20   mul.lo.u32 %r5, %r3, %r1;\n\
         \x20   cvt.u64.u32 %rd4, %r4;\n\
         \x20   cvt.u64.u32 %rd5, %r5;\n\
         \x20   mov.f32 %f0, 0f00000000;\n\
         \x20   mov.f32 %f1, 0f00000000;\n\
         \x20   mov.f32 %f2, 0f00000000;\n\
         \x20   mov.f32 %f3, 0f00000000;\n\
         \x20   or.b64 %rd15, %rd0, %rd1;\n\
         \x20   and.b64 %rd15, %rd15, 15;\n\
         \x20   setp.ne.u64 %p1, %rd15, 0;\n\
         \x20   @%p1 bra L_RL1_SCALAR;\n\
         \x20   shr.u64 %rd14, %rd3, {shift_vw};\n\
         L_RL1_VLOOP:\n\
         \x20   setp.ge.u64 %p0, %rd4, %rd14;\n\
         \x20   @%p0 bra L_RL1_VTAIL;\n\
         \x20   shl.b64 %rd6, %rd4, 4;\n\
         \x20   add.u64 %rd7, %rd0, %rd6;\n\
         \x20   add.u64 %rd8, %rd1, %rd6;\n\
         {vec_body_ptx}\
         \x20   add.u64 %rd4, %rd4, %rd5;\n\
         \x20   bra L_RL1_VLOOP;\n\
         L_RL1_VTAIL:\n\
         \x20   shl.b64 %rd15, %rd14, {shift_vw};\n\
         \x20   cvt.u64.u32 %rd4, %r4;\n\
         \x20   add.u64 %rd4, %rd4, %rd15;\n\
         L_RL1_SCALAR:\n\
         \x20   setp.ge.u64 %p0, %rd4, %rd3;\n\
         \x20   @%p0 bra L_RL1_RED;\n\
         \x20   shl.b64 %rd6, %rd4, {shift_elem};\n\
         \x20   add.u64 %rd7, %rd0, %rd6;\n\
         \x20   add.u64 %rd8, %rd1, %rd6;\n\
         {scalar_load_ptx}\n\
         \x20   sub.f32 %f12, %f10, %f11;\n\
         \x20   abs.f32 %f12, %f12;\n\
         \x20   abs.f32 %f13, %f11;\n\
         \x20   add.f32 %f0, %f0, %f12;\n\
         \x20   add.f32 %f1, %f1, %f13;\n\
         \x20   add.u64 %rd4, %rd4, %rd5;\n\
         \x20   bra L_RL1_SCALAR;\n\
         L_RL1_RED:\n\
         \x20   add.f32 %f0, %f0, %f2;\n\
         \x20   add.f32 %f1, %f1, %f3;"
    );
    emit_ptx_block_reduce_to_global_store(
        &mut body,
        "%rd2",
        &["%f0", "%f1"],
        &["smem_0", "smem_1"],
        "L_RL1",
        true,
    );
    let regs = compute_ptx_reg_decls(&body);
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_cur,\n\
         \x20   .param .u64 p_prev,\n\
         \x20   .param .u64 p_scratch,\n\
         \x20   .param .u64 p_n\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem_0[32];\n\
         \x20   .shared .align 4 .f32 smem_1[32];\n\
         {regs}{body}}}\n"
    );
    emit_ptx_deterministic_pass2_reduce(out, &format!("{fname}_pass2"), 2);
}

/// Emits PTX 8.0 deterministic 2-pass fused MagCache / StepCache cosine & L2 norm reduction
/// with 128-bit `ld.global.cs.v4.f32` vector loads and scalar tail/unaligned fallback:
/// `out_stats[0] = sum(a*b)`, `out_stats[1] = sum(a*a)`, `out_stats[2] = sum(b*b)`.
fn emit_ptx_cosine_l2_reduce_f32(out: &mut String, func: &Function) {
    let fname = &func.name;
    let mut body = String::new();
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd0, [p_a];\n\
         \x20   ld.param.u64 %rd1, [p_b];\n\
         \x20   ld.param.u64 %rd2, [p_scratch];\n\
         \x20   ld.param.u64 %rd3, [p_n];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   mov.u32 %r1, %ntid.x;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   mov.u32 %r3, %nctaid.x;\n\
         \x20   mad.lo.u32 %r4, %r0, %r1, %r2;\n\
         \x20   mul.lo.u32 %r5, %r3, %r1;\n\
         \x20   cvt.u64.u32 %rd4, %r4;\n\
         \x20   cvt.u64.u32 %rd5, %r5;\n\
         \x20   mov.f32 %f0, 0f00000000;\n\
         \x20   mov.f32 %f1, 0f00000000;\n\
         \x20   mov.f32 %f2, 0f00000000;\n\
         \x20   or.b64 %rd15, %rd0, %rd1;\n\
         \x20   and.b64 %rd15, %rd15, 15;\n\
         \x20   setp.ne.u64 %p1, %rd15, 0;\n\
         \x20   @%p1 bra L_COS_SCALAR;\n\
         \x20   shr.u64 %rd14, %rd3, 2;\n\
         L_COS_VLOOP:\n\
         \x20   setp.ge.u64 %p0, %rd4, %rd14;\n\
         \x20   @%p0 bra L_COS_VTAIL;\n\
         \x20   shl.b64 %rd6, %rd4, 4;\n\
         \x20   add.u64 %rd7, %rd0, %rd6;\n\
         \x20   add.u64 %rd8, %rd1, %rd6;\n\
         \x20   ld.global.cs.v4.f32 {{%f10, %f11, %f12, %f13}}, [%rd7];\n\
         \x20   ld.global.cs.v4.f32 {{%f14, %f15, %f16, %f17}}, [%rd8];\n\
         \x20   fma.rn.f32 %f0, %f10, %f14, %f0; fma.rn.f32 %f1, %f10, %f10, %f1; fma.rn.f32 %f2, %f14, %f14, %f2;\n\
         \x20   fma.rn.f32 %f0, %f11, %f15, %f0; fma.rn.f32 %f1, %f11, %f11, %f1; fma.rn.f32 %f2, %f15, %f15, %f2;\n\
         \x20   fma.rn.f32 %f0, %f12, %f16, %f0; fma.rn.f32 %f1, %f12, %f12, %f1; fma.rn.f32 %f2, %f16, %f16, %f2;\n\
         \x20   fma.rn.f32 %f0, %f13, %f17, %f0; fma.rn.f32 %f1, %f13, %f13, %f1; fma.rn.f32 %f2, %f17, %f17, %f2;\n\
         \x20   add.u64 %rd4, %rd4, %rd5;\n\
         \x20   bra L_COS_VLOOP;\n\
         L_COS_VTAIL:\n\
         \x20   shl.b64 %rd15, %rd14, 2;\n\
         \x20   cvt.u64.u32 %rd4, %r4;\n\
         \x20   add.u64 %rd4, %rd4, %rd15;\n\
         L_COS_SCALAR:\n\
         \x20   setp.ge.u64 %p0, %rd4, %rd3;\n\
         \x20   @%p0 bra L_COS_RED;\n\
         \x20   shl.b64 %rd6, %rd4, 2;\n\
         \x20   add.u64 %rd7, %rd0, %rd6;\n\
         \x20   add.u64 %rd8, %rd1, %rd6;\n\
         \x20   ld.global.cs.f32 %f10, [%rd7];\n\
         \x20   ld.global.cs.f32 %f11, [%rd8];\n\
         \x20   fma.rn.f32 %f0, %f10, %f11, %f0;\n\
         \x20   fma.rn.f32 %f1, %f10, %f10, %f1;\n\
         \x20   fma.rn.f32 %f2, %f11, %f11, %f2;\n\
         \x20   add.u64 %rd4, %rd4, %rd5;\n\
         \x20   bra L_COS_SCALAR;\n\
         L_COS_RED:"
    );
    emit_ptx_block_reduce_to_global_store(
        &mut body,
        "%rd2",
        &["%f0", "%f1", "%f2"],
        &["smem_0", "smem_1", "smem_2"],
        "L_COS",
        true,
    );
    let regs = compute_ptx_reg_decls(&body);
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_a,\n\
         \x20   .param .u64 p_b,\n\
         \x20   .param .u64 p_scratch,\n\
         \x20   .param .u64 p_n\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem_0[32];\n\
         \x20   .shared .align 4 .f32 smem_1[32];\n\
         \x20   .shared .align 4 .f32 smem_2[32];\n\
         {regs}{body}}}\n"
    );
    emit_ptx_deterministic_pass2_reduce(out, &format!("{fname}_pass2"), 3);
}

/// Emits PTX 8.0 deterministic 2-pass fused mean & second-moment reduction
/// with 128-bit `ld.global.cs.v4.f32` vector loads and scalar tail/unaligned fallback:
/// `out_stats[0] = sum(x[i])`, `out_stats[1] = sum(x[i]*x[i])`.
fn emit_ptx_mean_var_reduce_f32(out: &mut String, func: &Function) {
    let fname = &func.name;
    let mut body = String::new();
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd0, [p_x];\n\
         \x20   ld.param.u64 %rd1, [p_scratch];\n\
         \x20   ld.param.u64 %rd2, [p_n];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   mov.u32 %r1, %ntid.x;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   mov.u32 %r3, %nctaid.x;\n\
         \x20   mad.lo.u32 %r4, %r0, %r1, %r2;\n\
         \x20   mul.lo.u32 %r5, %r3, %r1;\n\
         \x20   cvt.u64.u32 %rd4, %r4;\n\
         \x20   cvt.u64.u32 %rd5, %r5;\n\
         \x20   mov.f32 %f0, 0f00000000;\n\
         \x20   mov.f32 %f1, 0f00000000;\n\
         \x20   and.b64 %rd15, %rd0, 15;\n\
         \x20   setp.ne.u64 %p1, %rd15, 0;\n\
         \x20   @%p1 bra L_MV_SCALAR;\n\
         \x20   shr.u64 %rd14, %rd2, 2;\n\
         L_MV_VLOOP:\n\
         \x20   setp.ge.u64 %p0, %rd4, %rd14;\n\
         \x20   @%p0 bra L_MV_VTAIL;\n\
         \x20   shl.b64 %rd6, %rd4, 4;\n\
         \x20   add.u64 %rd7, %rd0, %rd6;\n\
         \x20   ld.global.cs.v4.f32 {{%f10, %f11, %f12, %f13}}, [%rd7];\n\
         \x20   add.f32 %f0, %f0, %f10; fma.rn.f32 %f1, %f10, %f10, %f1;\n\
         \x20   add.f32 %f0, %f0, %f11; fma.rn.f32 %f1, %f11, %f11, %f1;\n\
         \x20   add.f32 %f0, %f0, %f12; fma.rn.f32 %f1, %f12, %f12, %f1;\n\
         \x20   add.f32 %f0, %f0, %f13; fma.rn.f32 %f1, %f13, %f13, %f1;\n\
         \x20   add.u64 %rd4, %rd4, %rd5;\n\
         \x20   bra L_MV_VLOOP;\n\
         L_MV_VTAIL:\n\
         \x20   shl.b64 %rd15, %rd14, 2;\n\
         \x20   cvt.u64.u32 %rd4, %r4;\n\
         \x20   add.u64 %rd4, %rd4, %rd15;\n\
         L_MV_SCALAR:\n\
         \x20   setp.ge.u64 %p0, %rd4, %rd2;\n\
         \x20   @%p0 bra L_MV_RED;\n\
         \x20   shl.b64 %rd6, %rd4, 2;\n\
         \x20   add.u64 %rd7, %rd0, %rd6;\n\
         \x20   ld.global.cs.f32 %f10, [%rd7];\n\
         \x20   add.f32 %f0, %f0, %f10;\n\
         \x20   fma.rn.f32 %f1, %f10, %f10, %f1;\n\
         \x20   add.u64 %rd4, %rd4, %rd5;\n\
         \x20   bra L_MV_SCALAR;\n\
         L_MV_RED:"
    );
    emit_ptx_block_reduce_to_global_store(
        &mut body,
        "%rd1",
        &["%f0", "%f1"],
        &["smem_0", "smem_1"],
        "L_MV",
        true,
    );
    let regs = compute_ptx_reg_decls(&body);
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_scratch,\n\
         \x20   .param .u64 p_n\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem_0[32];\n\
         \x20   .shared .align 4 .f32 smem_1[32];\n\
         {regs}{body}}}\n"
    );
    emit_ptx_deterministic_pass2_reduce(out, &format!("{fname}_pass2"), 2);
}

/// Emits PTX 8.0 128-bit vectorized + coalesced single-pass Post-VAE video export:
/// `src[B, C, S] (f32/bf16/f16) -> out[B*S, C] (u8)` with hardware `cvt.rni.u32.f32`
/// round-to-nearest-even and exact NaN->0.0 handling (`v = isnan(v) ? 0.0 : v`).
/// Emits both `{fname}` (fast 128-bit C==3 path: 8 pixels/thread for bf16/f16 -> 3x `ld.global.cs.v4.u32`
/// + 3x `st.global.cs.v2.u32` keeping max Ada sm_89 occupancy, 4 pixels/thread for f32 -> 3x `st.global.cs.u32`)
/// and `{fname}_scalar` (general fallback).
fn emit_ptx_video_bcthw_to_bthwc_u8(out: &mut String, func: &Function, elem: ElemTy) {
    let fname = &func.name;
    let is_16 = matches!(elem, ElemTy::BF16 | ElemTy::F16);
    let shift_vw: u32 = if is_16 { 3 } else { 2 };
    let shift_elem: u32 = if is_16 { 1 } else { 2 };
    let out_stride_bytes: u32 = if is_16 { 24 } else { 12 };

    let emit_quant = |dst: &mut String, vf: &str, qr: &str| {
        let _ = writeln!(
            dst,
            "    testp.notanumber.f32 %p2, {vf};\n\
             \x20   selp.f32 {vf}, 0f00000000, {vf}, %p2;\n\
             \x20   sub.f32 {vf}, {vf}, %f0;\n\
             \x20   mul.f32 {vf}, {vf}, %f1;\n\
             \x20   max.f32 {vf}, {vf}, 0f00000000;\n\
             \x20   min.f32 {vf}, {vf}, 0f437F0000;\n\
             \x20   cvt.rni.u32.f32 {qr}, {vf};"
        );
    };

    let emit_pack4 = |dst: &mut String,
                      r0: &str, g0: &str, b0: &str,
                      r1: &str, g1: &str, b1: &str,
                      r2: &str, g2: &str, b2: &str,
                      r3: &str, g3: &str, b3: &str,
                      w0: &str, w1: &str, w2: &str| {
        let _ = writeln!(
            dst,
            "    shl.b32 %r40, {g0}, 8; or.b32 {w0}, {r0}, %r40; shl.b32 %r40, {b0}, 16; or.b32 {w0}, {w0}, %r40; shl.b32 %r40, {r1}, 24; or.b32 {w0}, {w0}, %r40;\n\
             \x20   shl.b32 %r40, {b1}, 8; or.b32 {w1}, {g1}, %r40; shl.b32 %r40, {r2}, 16; or.b32 {w1}, {w1}, %r40; shl.b32 %r40, {g2}, 24; or.b32 {w1}, {w1}, %r40;\n\
             \x20   shl.b32 %r40, {r3}, 8; or.b32 {w2}, {b2}, %r40; shl.b32 %r40, {g3}, 16; or.b32 {w2}, {w2}, %r40; shl.b32 %r40, {b3}, 24; or.b32 {w2}, {w2}, %r40;"
        );
    };

    // --- Fast 128-bit C == 3 Entry ---
    let mut body = String::new();
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd0, [p_src];\n\
         \x20   ld.param.u64 %rd1, [p_b];\n\
         \x20   ld.param.u64 %rd2, [p_s];\n\
         \x20   ld.param.f32 %f0, [p_low];\n\
         \x20   ld.param.f32 %f1, [p_scale];\n\
         \x20   ld.param.u64 %rd3, [p_out];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   mov.u32 %r1, %ntid.x;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   mad.lo.u32 %r3, %r0, %r1, %r2;\n\
         \x20   cvt.u64.u32 %rd4, %r3;\n\
         \x20   shr.u64 %rd5, %rd2, {shift_vw};\n\
         \x20   mul.lo.u64 %rd6, %rd1, %rd5;\n\
         \x20   setp.ge.u64 %p0, %rd4, %rd6;\n\
         \x20   @%p0 bra L_VID_DONE;\n\
         \x20   mov.u64 %rd7, 0;\n\
         \x20   shl.b64 %rd8, %rd4, {shift_vw};\n\
         \x20   setp.eq.u64 %p1, %rd1, 1;\n\
         \x20   @%p1 bra L_VID_ADDR;\n\
         \x20   div.u64 %rd7, %rd4, %rd5;\n\
         \x20   rem.u64 %rd8, %rd4, %rd5;\n\
         \x20   shl.b64 %rd8, %rd8, {shift_vw};\n\
         L_VID_ADDR:\n\
         \x20   mul.lo.u64 %rd9, %rd7, 3;\n\
         \x20   mad.lo.u64 %rd9, %rd9, %rd2, %rd8;\n\
         \x20   shl.b64 %rd9, %rd9, {shift_elem};\n\
         \x20   add.u64 %rd10, %rd0, %rd9;\n\
         \x20   shl.b64 %rd13, %rd2, {shift_elem};\n\
         \x20   add.u64 %rd11, %rd10, %rd13;\n\
         \x20   add.u64 %rd12, %rd11, %rd13;"
    );

    if is_16 {
        let _ = writeln!(
            &mut body,
            "    ld.global.cs.v4.u32 {{%r10, %r11, %r12, %r13}}, [%rd10];\n\
             \x20   ld.global.cs.v4.u32 {{%r14, %r15, %r16, %r17}}, [%rd11];\n\
             \x20   ld.global.cs.v4.u32 {{%r18, %r19, %r20, %r21}}, [%rd12];"
        );
        let chunks = [
            (["%r10", "%r11"], ["%r14", "%r15"], ["%r18", "%r19"], ("%r30", "%r31", "%r32")),
            (["%r12", "%r13"], ["%r16", "%r17"], ["%r20", "%r21"], ("%r33", "%r34", "%r35")),
        ];
        for (rw, gw, bw, (ow0, ow1, ow2)) in chunks {
            let q_r = ["%r22", "%r23", "%r24", "%r25"];
            let q_g = ["%r26", "%r27", "%r28", "%r29"];
            let q_b = ["%r36", "%r37", "%r38", "%r39"];
            for (words, q_dst) in [(rw, q_r), (gw, q_g), (bw, q_b)] {
                for (wi, wreg) in words.iter().enumerate() {
                    let qe = q_dst[wi * 2];
                    let qo = q_dst[wi * 2 + 1];
                    if elem == ElemTy::BF16 {
                        let _ = writeln!(
                            &mut body,
                            "    shl.b32 %r41, {wreg}, 16; mov.b32 %f10, %r41;\n\
                             \x20   and.b32 %r41, {wreg}, 0xFFFF0000U; mov.b32 %f11, %r41;"
                        );
                    } else {
                        let _ = writeln!(
                            &mut body,
                            "    mov.b32 {{%rs0, %rs1}}, {wreg};\n\
                             \x20   cvt.f32.f16 %f10, %rs0;\n\
                             \x20   cvt.f32.f16 %f11, %rs1;"
                        );
                    }
                    emit_quant(&mut body, "%f10", qe);
                    emit_quant(&mut body, "%f11", qo);
                }
            }
            emit_pack4(
                &mut body,
                q_r[0], q_g[0], q_b[0],
                q_r[1], q_g[1], q_b[1],
                q_r[2], q_g[2], q_b[2],
                q_r[3], q_g[3], q_b[3],
                ow0, ow1, ow2,
            );
        }
        let _ = writeln!(
            &mut body,
            "    mul.lo.u64 %rd14, %rd4, {out_stride_bytes};\n\
             \x20   add.u64 %rd14, %rd3, %rd14;\n\
             \x20   st.global.cs.v2.u32 [%rd14], {{%r30, %r31}};\n\
             \x20   st.global.cs.v2.u32 [%rd14+8], {{%r32, %r33}};\n\
             \x20   st.global.cs.v2.u32 [%rd14+16], {{%r34, %r35}};\n\
             L_VID_DONE:\n\
             \x20   ret;"
        );
    } else {
        // F32: 4 pixels per thread -> 3x 128-bit `ld.global.cs.v4.f32`, 3x `st.global.cs.u32`
        let _ = writeln!(
            &mut body,
            "    ld.global.cs.v4.f32 {{%f10, %f11, %f12, %f13}}, [%rd10];\n\
             \x20   ld.global.cs.v4.f32 {{%f14, %f15, %f16, %f17}}, [%rd11];\n\
             \x20   ld.global.cs.v4.f32 {{%f18, %f19, %f20, %f21}}, [%rd12];"
        );
        let q_r = ["%r22", "%r23", "%r24", "%r25"];
        let q_g = ["%r26", "%r27", "%r28", "%r29"];
        let q_b = ["%r36", "%r37", "%r38", "%r39"];
        for (freg, qreg) in [
            ("%f10", q_r[0]), ("%f11", q_r[1]), ("%f12", q_r[2]), ("%f13", q_r[3]),
            ("%f14", q_g[0]), ("%f15", q_g[1]), ("%f16", q_g[2]), ("%f17", q_g[3]),
            ("%f18", q_b[0]), ("%f19", q_b[1]), ("%f20", q_b[2]), ("%f21", q_b[3]),
        ] {
            emit_quant(&mut body, freg, qreg);
        }
        emit_pack4(
            &mut body,
            q_r[0], q_g[0], q_b[0],
            q_r[1], q_g[1], q_b[1],
            q_r[2], q_g[2], q_b[2],
            q_r[3], q_g[3], q_b[3],
            "%r30", "%r31", "%r32",
        );
        let _ = writeln!(
            &mut body,
            "    mul.lo.u64 %rd14, %rd4, {out_stride_bytes};\n\
             \x20   add.u64 %rd14, %rd3, %rd14;\n\
             \x20   st.global.cs.u32 [%rd14], %r30;\n\
             \x20   st.global.cs.u32 [%rd14+4], %r31;\n\
             \x20   st.global.cs.u32 [%rd14+8], %r32;\n\
             L_VID_DONE:\n\
             \x20   ret;"
        );
    }
    let regs = compute_ptx_reg_decls(&body);
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_src,\n\
         \x20   .param .u64 p_b,\n\
         \x20   .param .u64 p_s,\n\
         \x20   .param .f32 p_low,\n\
         \x20   .param .f32 p_scale,\n\
         \x20   .param .u64 p_out\n\
         ) {{\n\
         {regs}{body}}}\n"
    );

    // --- General Scalar Fallback Entry (`{fname}_scalar`, handles any C / alignment / tail) ---
    let sc_load = match elem {
        ElemTy::BF16 => {
            "    ld.global.cs.u16 %rs0, [%rd11];\n\
             \x20   cvt.u32.u16 %r10, %rs0;\n\
             \x20   shl.b32 %r10, %r10, 16;\n\
             \x20   mov.b32 %f10, %r10;"
        }
        ElemTy::F16 => {
            "    ld.global.cs.u16 %rs0, [%rd11];\n\
             \x20   cvt.f32.f16 %f10, %rs0;"
        }
        _ => "    ld.global.cs.f32 %f10, [%rd11];",
    };
    let mut sbody = String::new();
    let _ = writeln!(
        &mut sbody,
        "    ld.param.u64 %rd0, [p_src];\n\
         \x20   ld.param.u64 %rd1, [p_b];\n\
         \x20   ld.param.u64 %rd2, [p_c];\n\
         \x20   ld.param.u64 %rd3, [p_s];\n\
         \x20   ld.param.f32 %f0, [p_low];\n\
         \x20   ld.param.f32 %f1, [p_scale];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u64 %rd5, [p_rows];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   mov.u32 %r1, %ntid.x;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   mad.lo.u32 %r3, %r0, %r1, %r2;\n\
         \x20   cvt.u64.u32 %rd6, %r3;\n\
         \x20   setp.ge.u64 %p0, %rd6, %rd5;\n\
         \x20   @%p0 bra L_VS_DONE;\n\
         \x20   mov.u64 %rd7, 0;\n\
         \x20   mov.u64 %rd8, %rd6;\n\
         \x20   setp.eq.u64 %p1, %rd1, 1;\n\
         \x20   @%p1 bra L_VS_CHK;\n\
         \x20   div.u64 %rd7, %rd6, %rd3;\n\
         \x20   rem.u64 %rd8, %rd6, %rd3;\n\
         L_VS_CHK:\n\
         \x20   setp.ge.u64 %p0, %rd7, %rd1;\n\
         \x20   @%p0 bra L_VS_DONE;\n\
         \x20   setp.ge.u64 %p0, %rd8, %rd3;\n\
         \x20   @%p0 bra L_VS_DONE;\n\
         \x20   mov.u64 %rd9, 0;\n\
         L_VS_CLOOP:\n\
         \x20   setp.ge.u64 %p0, %rd9, %rd2;\n\
         \x20   @%p0 bra L_VS_DONE;\n\
         \x20   mad.lo.u64 %rd10, %rd7, %rd2, %rd9;\n\
         \x20   mad.lo.u64 %rd10, %rd10, %rd3, %rd8;\n\
         \x20   shl.b64 %rd10, %rd10, {shift_elem};\n\
         \x20   add.u64 %rd11, %rd0, %rd10;\n\
         {sc_load}"
    );
    emit_quant(&mut sbody, "%f10", "%r11");
    let _ = writeln!(
        &mut sbody,
        "    mad.lo.u64 %rd12, %rd6, %rd2, %rd9;\n\
         \x20   add.u64 %rd12, %rd4, %rd12;\n\
         \x20   st.global.cs.u8 [%rd12], %r11;\n\
         \x20   add.u64 %rd9, %rd9, 1;\n\
         \x20   bra L_VS_CLOOP;\n\
         L_VS_DONE:\n\
         \x20   ret;"
    );
    let sregs = compute_ptx_reg_decls(&sbody);
    let _ = writeln!(
        out,
        ".visible .entry {fname}_scalar(\n\
         \x20   .param .u64 p_src,\n\
         \x20   .param .u64 p_b,\n\
         \x20   .param .u64 p_c,\n\
         \x20   .param .u64 p_s,\n\
         \x20   .param .f32 p_low,\n\
         \x20   .param .f32 p_scale,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_rows\n\
         ) {{\n\
         {sregs}{sbody}}}\n"
    );
}

/// Emits PTX 8.0 2D-grid zero-division 128-bit vectorized `Snake1d` / `SnakeBeta1d`
/// (`x + (1 / (beta + eps)) * sin(alpha * x)^2`) for `f32` (4x `v4.f32`) and `bf16` (8x `v4.u32`).
/// Computes `c_i`, `alpha[c_i]`, `beta[c_i]`, and `inv_b = 1/(b+eps)` ONCE per CTA (`%ctaid.y`).
/// Also emits `{fname}_scalar` 1D fallback for arbitrary non-divisible `n` or `bc_dim > 65535`.
fn emit_ptx_snake1d(out: &mut String, func: &Function, elem: ElemTy, has_beta: bool) {
    let fname = &func.name;
    let is_bf16 = elem == ElemTy::BF16;
    let vw: u64 = if is_bf16 { 8 } else { 4 };
    let shift_vw: u32 = if is_bf16 { 3 } else { 2 };
    let shift_elem: u32 = if is_bf16 { 1 } else { 2 };

    let beta_param = if has_beta {
        "    .param .u64 p_beta,\n"
    } else {
        ""
    };
    let load_b_2d = if has_beta {
        "    ld.param.u64 %rd16, [p_beta];\n\
         \x20   add.u64 %rd9, %rd16, %rd8;\n\
         \x20   ld.global.f32 %f1, [%rd9];"
    } else {
        "    mov.f32 %f1, %f0;"
    };

    let mut body = String::new();
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd0, [p_x];\n\
         \x20   ld.param.u64 %rd1, [p_alpha];\n\
         \x20   ld.param.u64 %rd2, [p_c_dim];\n\
         \x20   ld.param.u64 %rd3, [p_t_dim];\n\
         \x20   ld.param.f32 %f2, [p_eps];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   mov.u32 %r1, %ntid.x;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   mov.u32 %r3, %ctaid.y;\n\
         \x20   mad.lo.u32 %r4, %r0, %r1, %r2;\n\
         \x20   cvt.u64.u32 %rd5, %r4;\n\
         \x20   shl.b64 %rd5, %rd5, {shift_vw};\n\
         \x20   setp.ge.u64 %p0, %rd5, %rd3;\n\
         \x20   @%p0 bra L_SNK_DONE;\n\
         \x20   cvt.u32.u64 %r5, %rd2;\n\
         \x20   rem.u32 %r6, %r3, %r5;\n\
         \x20   cvt.u64.u32 %rd8, %r6;\n\
         \x20   shl.b64 %rd8, %rd8, 2;\n\
         \x20   add.u64 %rd9, %rd1, %rd8;\n\
         \x20   ld.global.f32 %f0, [%rd9];\n\
         {load_b_2d}\n\
         \x20   add.f32 %f3, %f1, %f2;\n\
         \x20   setp.ne.f32 %p1, %f3, 0f00000000;\n\
         \x20   rcp.rn.f32 %f4, %f3;\n\
         \x20   selp.f32 %f4, %f4, 0f00000000, %p1;\n\
         \x20   cvt.u64.u32 %rd6, %r3;\n\
         \x20   mul.lo.u64 %rd6, %rd6, %rd3;\n\
         \x20   add.u64 %rd7, %rd6, %rd5;\n\
         \x20   shl.b64 %rd10, %rd7, {shift_elem};\n\
         \x20   add.u64 %rd11, %rd0, %rd10;\n\
         \x20   add.u64 %rd12, %rd4, %rd10;\n\
         \x20   add.u64 %rd13, %rd5, {vw};\n\
         \x20   setp.gt.u64 %p2, %rd13, %rd3;\n\
         \x20   @%p2 bra L_SNK_TAIL;\n\
         \x20   or.b64 %rd14, %rd11, %rd12;\n\
         \x20   and.b64 %rd14, %rd14, 15;\n\
         \x20   setp.ne.u64 %p2, %rd14, 0;\n\
         \x20   @%p2 bra L_SNK_TAIL;"
    );

    if is_bf16 {
        let _ = writeln!(
            &mut body,
            "    ld.global.cs.v4.u32 {{%r10, %r11, %r12, %r13}}, [%rd11];"
        );
        for (in_w, out_w) in [
            ("%r10", "%r14"),
            ("%r11", "%r15"),
            ("%r12", "%r16"),
            ("%r13", "%r17"),
        ] {
            let _ = writeln!(
                &mut body,
                "    shl.b32 %r20, {in_w}, 16; mov.b32 %f10, %r20;\n\
                 \x20   and.b32 %r21, {in_w}, 0xFFFF0000U; mov.b32 %f11, %r21;\n\
                 \x20   mul.f32 %f12, %f0, %f10; sin.approx.f32 %f12, %f12; mul.f32 %f12, %f12, %f12; fma.rn.f32 %f10, %f4, %f12, %f10;\n\
                 \x20   mul.f32 %f13, %f0, %f11; sin.approx.f32 %f13, %f13; mul.f32 %f13, %f13, %f13; fma.rn.f32 %f11, %f4, %f13, %f11;\n\
                 \x20   cvt.rn.bf16x2.f32 {out_w}, %f11, %f10;"
            );
        }
        let _ = writeln!(
            &mut body,
            "    st.global.cs.v4.u32 [%rd12], {{%r14, %r15, %r16, %r17}};\n\
             \x20   bra L_SNK_DONE;\n\
             L_SNK_TAIL:\n\
             \x20   min.u64 %rd15, %rd13, %rd3;\n\
             L_SNK_TLOOP:\n\
             \x20   setp.ge.u64 %p3, %rd5, %rd15;\n\
             \x20   @%p3 bra L_SNK_DONE;\n\
             \x20   ld.global.cs.u16 %rs0, [%rd11];\n\
             \x20   cvt.u32.u16 %r20, %rs0; shl.b32 %r20, %r20, 16; mov.b32 %f10, %r20;\n\
             \x20   mul.f32 %f12, %f0, %f10; sin.approx.f32 %f12, %f12; mul.f32 %f12, %f12, %f12; fma.rn.f32 %f10, %f4, %f12, %f10;\n\
             \x20   cvt.rn.bf16.f32 %rs1, %f10;\n\
             \x20   st.global.cs.u16 [%rd12], %rs1;\n\
             \x20   add.u64 %rd5, %rd5, 1;\n\
             \x20   add.u64 %rd11, %rd11, 2;\n\
             \x20   add.u64 %rd12, %rd12, 2;\n\
             \x20   bra L_SNK_TLOOP;\n\
             L_SNK_DONE:\n\
             \x20   ret;"
        );
    } else {
        let _ = writeln!(
            &mut body,
            "    ld.global.cs.v4.f32 {{%f10, %f11, %f12, %f13}}, [%rd11];\n\
             \x20   mul.f32 %f14, %f0, %f10; sin.approx.f32 %f14, %f14; mul.f32 %f14, %f14, %f14; fma.rn.f32 %f10, %f4, %f14, %f10;\n\
             \x20   mul.f32 %f15, %f0, %f11; sin.approx.f32 %f15, %f15; mul.f32 %f15, %f15, %f15; fma.rn.f32 %f11, %f4, %f15, %f11;\n\
             \x20   mul.f32 %f16, %f0, %f12; sin.approx.f32 %f16, %f16; mul.f32 %f16, %f16, %f16; fma.rn.f32 %f12, %f4, %f16, %f12;\n\
             \x20   mul.f32 %f17, %f0, %f13; sin.approx.f32 %f17, %f17; mul.f32 %f17, %f17, %f17; fma.rn.f32 %f13, %f4, %f17, %f13;\n\
             \x20   st.global.cs.v4.f32 [%rd12], {{%f10, %f11, %f12, %f13}};\n\
             \x20   bra L_SNK_DONE;\n\
             L_SNK_TAIL:\n\
             \x20   min.u64 %rd15, %rd13, %rd3;\n\
             L_SNK_TLOOP:\n\
             \x20   setp.ge.u64 %p3, %rd5, %rd15;\n\
             \x20   @%p3 bra L_SNK_DONE;\n\
             \x20   ld.global.cs.f32 %f10, [%rd11];\n\
             \x20   mul.f32 %f12, %f0, %f10; sin.approx.f32 %f12, %f12; mul.f32 %f12, %f12, %f12; fma.rn.f32 %f10, %f4, %f12, %f10;\n\
             \x20   st.global.cs.f32 [%rd12], %f10;\n\
             \x20   add.u64 %rd5, %rd5, 1;\n\
             \x20   add.u64 %rd11, %rd11, 4;\n\
             \x20   add.u64 %rd12, %rd12, 4;\n\
             \x20   bra L_SNK_TLOOP;\n\
             L_SNK_DONE:\n\
             \x20   ret;"
        );
    }
    let regs = compute_ptx_reg_decls(&body);
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_alpha,\n\
         {beta_param}\
         \x20   .param .u64 p_c_dim,\n\
         \x20   .param .u64 p_t_dim,\n\
         \x20   .param .f32 p_eps,\n\
         \x20   .param .u64 p_out\n\
         ) {{\n\
         {regs}{body}}}\n"
    );

    // --- General 1D Scalar Fallback (`{fname}_scalar`) ---
    let load_b_1d = if has_beta {
        "    ld.param.u64 %rd16, [p_beta];\n\
         \x20   add.u64 %rd9, %rd16, %rd8;\n\
         \x20   ld.global.f32 %f1, [%rd9];"
    } else {
        "    mov.f32 %f1, %f0;"
    };
    let (sc_ld, sc_st) = if is_bf16 {
        (
            "    ld.global.cs.u16 %rs0, [%rd11];\n\
             \x20   cvt.u32.u16 %r20, %rs0; shl.b32 %r20, %r20, 16; mov.b32 %f10, %r20;",
            "    cvt.rn.bf16.f32 %rs1, %f10;\n\
             \x20   st.global.cs.u16 [%rd12], %rs1;",
        )
    } else {
        (
            "    ld.global.cs.f32 %f10, [%rd11];",
            "    st.global.cs.f32 [%rd12], %f10;",
        )
    };
    let mut sbody = String::new();
    let _ = writeln!(
        &mut sbody,
        "    ld.param.u64 %rd0, [p_x];\n\
         \x20   ld.param.u64 %rd1, [p_alpha];\n\
         \x20   ld.param.u64 %rd2, [p_c_dim];\n\
         \x20   ld.param.u64 %rd3, [p_t_dim];\n\
         \x20   ld.param.f32 %f2, [p_eps];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u64 %rd5, [p_n];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   mov.u32 %r1, %ntid.x;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   mad.lo.u32 %r3, %r0, %r1, %r2;\n\
         \x20   cvt.u64.u32 %rd6, %r3;\n\
         \x20   setp.ge.u64 %p0, %rd6, %rd5;\n\
         \x20   @%p0 bra L_SS_DONE;\n\
         \x20   div.u64 %rd7, %rd6, %rd3;\n\
         \x20   rem.u64 %rd7, %rd7, %rd2;\n\
         \x20   shl.b64 %rd8, %rd7, 2;\n\
         \x20   add.u64 %rd9, %rd1, %rd8;\n\
         \x20   ld.global.f32 %f0, [%rd9];\n\
         {load_b_1d}\n\
         \x20   add.f32 %f3, %f1, %f2;\n\
         \x20   setp.ne.f32 %p1, %f3, 0f00000000;\n\
         \x20   rcp.rn.f32 %f4, %f3;\n\
         \x20   selp.f32 %f4, %f4, 0f00000000, %p1;\n\
         \x20   shl.b64 %rd10, %rd6, {shift_elem};\n\
         \x20   add.u64 %rd11, %rd0, %rd10;\n\
         \x20   add.u64 %rd12, %rd4, %rd10;\n\
         {sc_ld}\n\
         \x20   mul.f32 %f12, %f0, %f10; sin.approx.f32 %f12, %f12; mul.f32 %f12, %f12, %f12; fma.rn.f32 %f10, %f4, %f12, %f10;\n\
         {sc_st}\n\
         L_SS_DONE:\n\
         \x20   ret;"
    );
    let sregs = compute_ptx_reg_decls(&sbody);
    let _ = writeln!(
        out,
        ".visible .entry {fname}_scalar(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_alpha,\n\
         {beta_param}\
         \x20   .param .u64 p_c_dim,\n\
         \x20   .param .u64 p_t_dim,\n\
         \x20   .param .f32 p_eps,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_n\n\
         ) {{\n\
         {sregs}{sbody}}}\n"
    );
}

#[inline]
fn ptx_f32_hex(v: f32) -> String {
    format!("0f{:08X}", v.to_bits())
}

/// Emits PTX 8.0 128-bit vectorized CIE 15 / sRGB / D65 -> CIELAB (`[3, HW] -> [3, HW] f32`).
/// Uses 4 pixels/thread (`3x ld.global.cs.v4.f32`, branchless `selp.f32` + `ex2(p * lg2(x))`,
/// `3x st.global.cs.v4.f32`) with clean scalar tail/unaligned fallback.
fn emit_ptx_seedvr2_srgb_to_lab_f32(out: &mut String, func: &Function) {
    let fname = &func.name;
    let c_inv1292 = ptx_f32_hex(1.0f32 / 12.92f32);
    let c_04045 = ptx_f32_hex(0.04045f32);
    let c_055 = ptx_f32_hex(0.055f32);
    let c_inv1055 = ptx_f32_hex(1.0f32 / 1.055f32);
    let c_2p4 = ptx_f32_hex(2.4f32);
    let c_tiny = ptx_f32_hex(1.0e-30f32);
    let c_m00 = ptx_f32_hex(0.4124564f32);
    let c_m01 = ptx_f32_hex(0.3575761f32);
    let c_m02 = ptx_f32_hex(0.1804375f32);
    let c_inv_x = ptx_f32_hex(1.0f32 / 0.95047f32);
    let c_m10 = ptx_f32_hex(0.2126729f32);
    let c_m11 = ptx_f32_hex(0.7151522f32);
    let c_m12 = ptx_f32_hex(0.0721750f32);
    let c_m20 = ptx_f32_hex(0.0193339f32);
    let c_m21 = ptx_f32_hex(0.1191920f32);
    let c_m22 = ptx_f32_hex(0.9503041f32);
    let c_inv_z = ptx_f32_hex(1.0f32 / 1.08883f32);
    let c_eps = ptx_f32_hex(0.008856452f32);
    let c_inv_lin = ptx_f32_hex(1.0f32 / 0.12841855f32);
    let c_off_lin = ptx_f32_hex(0.13793103f32);
    let c_third = ptx_f32_hex(0.33333334f32);
    let c_116 = ptx_f32_hex(116.0f32);
    let c_n16 = ptx_f32_hex(-16.0f32);
    let c_500 = ptx_f32_hex(500.0f32);
    let c_200 = ptx_f32_hex(200.0f32);

    let emit_px = |dst: &mut String, r: &str, g: &str, b: &str, lo: &str, ao: &str, bo: &str| {
        for ch in [r, g, b] {
            let _ = writeln!(
                dst,
                "    mul.f32 %f30, {ch}, {c_inv1292};\n\
                 \x20   add.f32 %f31, {ch}, {c_055};\n\
                 \x20   mul.f32 %f31, %f31, {c_inv1055};\n\
                 \x20   max.f32 %f31, %f31, {c_tiny};\n\
                 \x20   lg2.approx.f32 %f31, %f31;\n\
                 \x20   mul.f32 %f31, %f31, {c_2p4};\n\
                 \x20   ex2.approx.f32 %f31, %f31;\n\
                 \x20   setp.gt.f32 %p5, {ch}, {c_04045};\n\
                 \x20   selp.f32 {ch}, %f31, %f30, %p5;"
            );
        }
        let _ = writeln!(
            dst,
            "    mul.f32 %f32, {r}, {c_m00}; fma.rn.f32 %f32, {g}, {c_m01}, %f32; fma.rn.f32 %f32, {b}, {c_m02}, %f32; mul.f32 %f32, %f32, {c_inv_x};\n\
             \x20   mul.f32 %f33, {r}, {c_m10}; fma.rn.f32 %f33, {g}, {c_m11}, %f33; fma.rn.f32 %f33, {b}, {c_m12}, %f33;\n\
             \x20   mul.f32 %f34, {r}, {c_m20}; fma.rn.f32 %f34, {g}, {c_m21}, %f34; fma.rn.f32 %f34, {b}, {c_m22}, %f34; mul.f32 %f34, %f34, {c_inv_z};"
        );
        for xyz in ["%f32", "%f33", "%f34"] {
            let _ = writeln!(
                dst,
                "    fma.rn.f32 %f30, {xyz}, {c_inv_lin}, {c_off_lin};\n\
                 \x20   max.f32 %f31, {xyz}, {c_tiny};\n\
                 \x20   lg2.approx.f32 %f31, %f31;\n\
                 \x20   mul.f32 %f31, %f31, {c_third};\n\
                 \x20   ex2.approx.f32 %f31, %f31;\n\
                 \x20   setp.gt.f32 %p5, {xyz}, {c_eps};\n\
                 \x20   selp.f32 {xyz}, %f31, %f30, %p5;"
            );
        }
        let _ = writeln!(
            dst,
            "    fma.rn.f32 {lo}, %f33, {c_116}, {c_n16};\n\
             \x20   sub.f32 %f30, %f32, %f33; mul.f32 {ao}, %f30, {c_500};\n\
             \x20   sub.f32 %f30, %f33, %f34; mul.f32 {bo}, %f30, {c_200};"
        );
    };

    let mut body = String::new();
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd0, [p_src];\n\
         \x20   ld.param.u64 %rd1, [p_out];\n\
         \x20   ld.param.u64 %rd2, [p_hw];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   mov.u32 %r1, %ntid.x;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   mad.lo.u32 %r3, %r0, %r1, %r2;\n\
         \x20   cvt.u64.u32 %rd3, %r3;\n\
         \x20   shl.b64 %rd3, %rd3, 2;\n\
         \x20   setp.ge.u64 %p0, %rd3, %rd2;\n\
         \x20   @%p0 bra L_SL_DONE;\n\
         \x20   shl.b64 %rd4, %rd2, 2;\n\
         \x20   shl.b64 %rd5, %rd3, 2;\n\
         \x20   add.u64 %rd6, %rd0, %rd5;\n\
         \x20   add.u64 %rd7, %rd6, %rd4;\n\
         \x20   add.u64 %rd8, %rd7, %rd4;\n\
         \x20   add.u64 %rd9, %rd1, %rd5;\n\
         \x20   add.u64 %rd10, %rd9, %rd4;\n\
         \x20   add.u64 %rd11, %rd10, %rd4;\n\
         \x20   add.u64 %rd12, %rd3, 4;\n\
         \x20   setp.gt.u64 %p1, %rd12, %rd2;\n\
         \x20   @%p1 bra L_SL_TAIL;\n\
         \x20   or.b64 %rd13, %rd6, %rd7;\n\
         \x20   or.b64 %rd13, %rd13, %rd9;\n\
         \x20   or.b64 %rd13, %rd13, %rd10;\n\
         \x20   and.b64 %rd13, %rd13, 15;\n\
         \x20   setp.ne.u64 %p1, %rd13, 0;\n\
         \x20   @%p1 bra L_SL_TAIL;\n\
         \x20   ld.global.cs.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd6];\n\
         \x20   ld.global.cs.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd7];\n\
         \x20   ld.global.cs.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd8];"
    );
    emit_px(&mut body, "%f0", "%f4", "%f8", "%f12", "%f16", "%f20");
    emit_px(&mut body, "%f1", "%f5", "%f9", "%f13", "%f17", "%f21");
    emit_px(&mut body, "%f2", "%f6", "%f10", "%f14", "%f18", "%f22");
    emit_px(&mut body, "%f3", "%f7", "%f11", "%f15", "%f19", "%f23");
    let _ = writeln!(
        &mut body,
        "    st.global.cs.v4.f32 [%rd9], {{%f12, %f13, %f14, %f15}};\n\
         \x20   st.global.cs.v4.f32 [%rd10], {{%f16, %f17, %f18, %f19}};\n\
         \x20   st.global.cs.v4.f32 [%rd11], {{%f20, %f21, %f22, %f23}};\n\
         \x20   bra L_SL_DONE;\n\
         L_SL_TAIL:\n\
         \x20   min.u64 %rd14, %rd12, %rd2;\n\
         L_SL_TLOOP:\n\
         \x20   setp.ge.u64 %p2, %rd3, %rd14;\n\
         \x20   @%p2 bra L_SL_DONE;\n\
         \x20   ld.global.cs.f32 %f0, [%rd6];\n\
         \x20   ld.global.cs.f32 %f4, [%rd7];\n\
         \x20   ld.global.cs.f32 %f8, [%rd8];"
    );
    emit_px(&mut body, "%f0", "%f4", "%f8", "%f12", "%f16", "%f20");
    let _ = writeln!(
        &mut body,
        "    st.global.cs.f32 [%rd9], %f12;\n\
         \x20   st.global.cs.f32 [%rd10], %f16;\n\
         \x20   st.global.cs.f32 [%rd11], %f20;\n\
         \x20   add.u64 %rd3, %rd3, 1;\n\
         \x20   add.u64 %rd6, %rd6, 4; add.u64 %rd7, %rd7, 4; add.u64 %rd8, %rd8, 4;\n\
         \x20   add.u64 %rd9, %rd9, 4; add.u64 %rd10, %rd10, 4; add.u64 %rd11, %rd11, 4;\n\
         \x20   bra L_SL_TLOOP;\n\
         L_SL_DONE:\n\
         \x20   ret;"
    );
    let regs = compute_ptx_reg_decls(&body);
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_src,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_hw\n\
         ) {{\n\
         {regs}{body}}}\n"
    );
}

/// Emits PTX 8.0 128-bit vectorized CIELAB `[3, HW] f32` -> sRGB `[HW, 3] u8` with hardware
/// `cvt.rni.u32.f32` and coalesced 3x `st.global.cs.u32` (12 bytes per 4 pixels).
fn emit_ptx_seedvr2_lab_to_srgb_u8_hwc_f32(out: &mut String, func: &Function) {
    let fname = &func.name;
    let c_16 = ptx_f32_hex(16.0f32);
    let c_inv116 = ptx_f32_hex(1.0f32 / 116.0f32);
    let c_inv500 = ptx_f32_hex(1.0f32 / 500.0f32);
    let c_inv200 = ptx_f32_hex(1.0f32 / 200.0f32);
    let c_delta = ptx_f32_hex(0.20689656f32);
    let c_lin_k = ptx_f32_hex(0.12841855f32);
    let c_lin_off = ptx_f32_hex(0.13793103f32);
    let c_d65_x = ptx_f32_hex(0.95047f32);
    let c_d65_z = ptx_f32_hex(1.08883f32);
    let c_r0 = ptx_f32_hex(3.2404542f32);
    let c_r1 = ptx_f32_hex(-1.5371385f32);
    let c_r2 = ptx_f32_hex(-0.4985314f32);
    let c_g0 = ptx_f32_hex(-0.9692660f32);
    let c_g1 = ptx_f32_hex(1.8760108f32);
    let c_g2 = ptx_f32_hex(0.0415560f32);
    let c_b0 = ptx_f32_hex(0.0556434f32);
    let c_b1 = ptx_f32_hex(-0.2040259f32);
    let c_b2 = ptx_f32_hex(1.0572252f32);
    let c_1292 = ptx_f32_hex(12.92f32);
    let c_0031308 = ptx_f32_hex(0.0031308f32);
    let c_1055 = ptx_f32_hex(1.055f32);
    let c_n055 = ptx_f32_hex(-0.055f32);
    let c_inv24 = ptx_f32_hex(0.41666666f32);
    let c_tiny = ptx_f32_hex(1.0e-30f32);
    let c_255 = ptx_f32_hex(255.0f32);

    let emit_px = |dst: &mut String, lv: &str, av: &str, bv: &str, qr: &str, qg: &str, qb: &str| {
        let _ = writeln!(
            dst,
            "    add.f32 %f30, {lv}, {c_16}; mul.f32 %f30, %f30, {c_inv116};\n\
             \x20   fma.rn.f32 %f31, {av}, {c_inv500}, %f30;\n\
             \x20   mul.f32 %f32, {bv}, {c_inv200}; sub.f32 %f32, %f30, %f32;"
        );
        for fch in ["%f31", "%f30", "%f32"] {
            let _ = writeln!(
                dst,
                "    sub.f32 %f33, {fch}, {c_lin_off}; mul.f32 %f33, %f33, {c_lin_k};\n\
                 \x20   mul.f32 %f34, {fch}, {fch}; mul.f34_tmp:;\n"
            );
            // remove dummy label; emit clean cube
            dst.truncate(dst.len() - " mul.f34_tmp:;\n".len());
            let _ = writeln!(
                dst,
                " mul.f32 %f34, %f34, {fch};\n\
                 \x20   setp.gt.f32 %p5, {fch}, {c_delta};\n\
                 \x20   selp.f32 {fch}, %f34, %f33, %p5;"
            );
        }
        let _ = writeln!(
            dst,
            "    mul.f32 %f31, %f31, {c_d65_x};\n\
             \x20   mul.f32 %f32, %f32, {c_d65_z};\n\
             \x20   mul.f32 %f35, %f31, {c_r0}; fma.rn.f32 %f35, %f30, {c_r1}, %f35; fma.rn.f32 %f35, %f32, {c_r2}, %f35;\n\
             \x20   mul.f32 %f36, %f31, {c_g0}; fma.rn.f32 %f36, %f30, {c_g1}, %f36; fma.rn.f32 %f36, %f32, {c_g2}, %f36;\n\
             \x20   mul.f32 %f37, %f31, {c_b0}; fma.rn.f32 %f37, %f30, {c_b1}, %f37; fma.rn.f32 %f37, %f32, {c_b2}, %f37;"
        );
        for (lin, qd) in [("%f35", qr), ("%f36", qg), ("%f37", qb)] {
            let _ = writeln!(
                dst,
                "    mul.f32 %f33, {lin}, {c_1292};\n\
                 \x20   max.f32 %f34, {lin}, {c_tiny};\n\
                 \x20   lg2.approx.f32 %f34, %f34;\n\
                 \x20   mul.f34_ok:;\n"
            );
            dst.truncate(dst.len() - " mul.f34_ok:;\n".len());
            let _ = writeln!(
                dst,
                " mul.f32 %f34, %f34, {c_inv24};\n\
                 \x20   ex2.approx.f32 %f34, %f34;\n\
                 \x20   fma.rn.f32 %f34, %f34, {c_1055}, {c_n055};\n\
                 \x20   setp.gt.f32 %p5, {lin}, {c_0031308};\n\
                 \x20   selp.f32 %f33, %f34, %f33, %p5;\n\
                 \x20   max.f32 %f33, %f33, 0f00000000;\n\
                 \x20   min.f32 %f33, %f33, 0f3F800000;\n\
                 \x20   mul.f32 %f33, %f33, {c_255};\n\
                 \x20   cvt.rni.u32.f32 {qd}, %f33;"
            );
        }
    };

    let mut body = String::new();
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd0, [p_src];\n\
         \x20   ld.param.u64 %rd1, [p_out];\n\
         \x20   ld.param.u64 %rd2, [p_hw];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   mov.u32 %r1, %ntid.x;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   mad.lo.u32 %r3, %r0, %r1, %r2;\n\
         \x20   cvt.u64.u32 %rd3, %r3;\n\
         \x20   shl.b64 %rd3, %rd3, 2;\n\
         \x20   setp.ge.u64 %p0, %rd3, %rd2;\n\
         \x20   @%p0 bra L_LS_DONE;\n\
         \x20   shl.b64 %rd4, %rd2, 2;\n\
         \x20   shl.b64 %rd5, %rd3, 2;\n\
         \x20   add.u64 %rd6, %rd0, %rd5;\n\
         \x20   add.u64 %rd7, %rd6, %rd4;\n\
         \x20   add.u64 %rd8, %rd7, %rd4;\n\
         \x20   mul.lo.u64 %rd9, %rd3, 3;\n\
         \x20   add.u64 %rd9, %rd1, %rd9;\n\
         \x20   add.u64 %rd12, %rd3, 4;\n\
         \x20   setp.gt.u64 %p1, %rd12, %rd2;\n\
         \x20   @%p1 bra L_LS_TAIL;\n\
         \x20   or.b64 %rd13, %rd6, %rd7;\n\
         \x20   and.b64 %rd13, %rd13, 15;\n\
         \x20   and.b64 %rd14, %rd9, 3;\n\
         \x20   or.b64 %rd13, %rd13, %rd14;\n\
         \x20   setp.ne.u64 %p1, %rd13, 0;\n\
         \x20   @%p1 bra L_LS_TAIL;\n\
         \x20   ld.global.cs.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd6];\n\
         \x20   ld.global.cs.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd7];\n\
         \x20   ld.global.cs.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd8];"
    );
    emit_px(&mut body, "%f0", "%f4", "%f8", "%r10", "%r11", "%r12");
    emit_px(&mut body, "%f1", "%f5", "%f9", "%r13", "%r14", "%r15");
    emit_px(&mut body, "%f2", "%f6", "%f10", "%r16", "%r17", "%r18");
    emit_px(&mut body, "%f3", "%f7", "%f11", "%r19", "%r20", "%r21");
    let _ = writeln!(
        &mut body,
        "    shl.b32 %r25, %r11, 8; or.b32 %r22, %r10, %r25; shl.b32 %r25, %r12, 16; or.b32 %r22, %r22, %r25; shl.b32 %r25, %r13, 24; or.b32 %r22, %r22, %r25;\n\
         \x20   shl.b32 %r25, %r15, 8; or.b32 %r23, %r14, %r25; shl.b32 %r25, %r16, 16; or.b32 %r23, %r23, %r25; shl.b32 %r25, %r17, 24; or.b32 %r23, %r23, %r25;\n\
         \x20   shl.b32 %r25, %r19, 8; or.b32 %r24, %r18, %r25; shl.b32 %r25, %r20, 16; or.b32 %r24, %r24, %r25; shl.b32 %r25, %r21, 24; or.b32 %r24, %r24, %r25;\n\
         \x20   st.global.cs.u32 [%rd9], %r22;\n\
         \x20   st.global.cs.u32 [%rd9+4], %r23;\n\
         \x20   st.global.cs.u32 [%rd9+8], %r24;\n\
         \x20   bra L_LS_DONE;\n\
         L_LS_TAIL:\n\
         \x20   min.u64 %rd14, %rd12, %rd2;\n\
         L_LS_TLOOP:\n\
         \x20   setp.ge.u64 %p2, %rd3, %rd14;\n\
         \x20   @%p2 bra L_LS_DONE;\n\
         \x20   ld.global.cs.f32 %f0, [%rd6];\n\
         \x20   ld.global.cs.f32 %f4, [%rd7];\n\
         \x20   ld.global.cs.f32 %f8, [%rd8];"
    );
    emit_px(&mut body, "%f0", "%f4", "%f8", "%r10", "%r11", "%r12");
    let _ = writeln!(
        &mut body,
        "    st.global.cs.u8 [%rd9], %r10;\n\
         \x20   st.global.cs.u8 [%rd9+1], %r11;\n\
         \x20   st.global.cs.u8 [%rd9+2], %r12;\n\
         \x20   add.u64 %rd3, %rd3, 1;\n\
         \x20   add.u64 %rd6, %rd6, 4; add.u64 %rd7, %rd7, 4; add.u64 %rd8, %rd8, 4;\n\
         \x20   add.u64 %rd9, %rd9, 3;\n\
         \x20   bra L_LS_TLOOP;\n\
         L_LS_DONE:\n\
         \x20   ret;"
    );
    let regs = compute_ptx_reg_decls(&body);
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_src,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_hw\n\
         ) {{\n\
         {regs}{body}}}\n"
    );
}

/// Emits PTX 8.0 3D zero-division grid (`(ceil(W/512), H, C)`, `block=128`, 4 pixels/thread)
/// separable 1-2-1 a-trous binomial lowpass with 128-bit `st.global.cs.v4.f32` interior writes
/// and exact replicate-border clamping.
fn emit_ptx_seedvr2_atrous_lowpass_121_f32(out: &mut String, func: &Function) {
    let fname = &func.name;
    let c_two = ptx_f32_hex(2.0f32);
    let c_sixteenth = ptx_f32_hex(0.0625f32);

    let mut body = String::new();
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd0, [p_src];\n\
         \x20   ld.param.u64 %rd1, [p_out];\n\
         \x20   ld.param.u32 %r3, [p_h];\n\
         \x20   ld.param.u32 %r4, [p_w];\n\
         \x20   ld.param.u32 %r5, [p_rad];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   mov.u32 %r1, %ntid.x;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   mov.u32 %r6, %ctaid.y;\n\
         \x20   mov.u32 %r7, %ctaid.z;\n\
         \x20   mad.lo.u32 %r8, %r0, %r1, %r2;\n\
         \x20   shl.b32 %r8, %r8, 2;\n\
         \x20   setp.ge.u32 %p0, %r8, %r4;\n\
         \x20   @%p0 bra L_LP_DONE;\n\
         \x20   sub.s32 %r9, %r6, %r5; max.s32 %r9, %r9, 0;\n\
         \x20   sub.s32 %r10, %r3, 1; add.s32 %r11, %r6, %r5; min.s32 %r11, %r11, %r10;\n\
         \x20   mul.lo.u32 %r12, %r7, %r3;\n\
         \x20   add.u32 %r13, %r12, %r9; cvt.u64.u32 %rd2, %r13;\n\
         \x20   add.u32 %r14, %r12, %r6; cvt.u64.u32 %rd3, %r14;\n\
         \x20   add.u32 %r15, %r12, %r11; cvt.u64.u32 %rd4, %r15;\n\
         \x20   cvt.u64.u32 %rd5, %r4;\n\
         \x20   mul.lo.u64 %rd2, %rd2, %rd5; shl.b64 %rd2, %rd2, 2; add.u64 %rd2, %rd0, %rd2;\n\
         \x20   mul.lo.u64 %rd3, %rd3, %rd5; shl.b64 %rd3, %rd3, 2; add.u64 %rd6, %rd1, %rd3; add.u64 %rd3, %rd0, %rd3;\n\
         \x20   mul.lo.u64 %rd4, %rd4, %rd5; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4;\n\
         \x20   cvt.u64.u32 %rd7, %r8; shl.b64 %rd7, %rd7, 2;\n\
         \x20   add.u64 %rd8, %rd6, %rd7;\n\
         \x20   add.u32 %r16, %r8, 4;\n\
         \x20   add.u32 %r17, %r16, %r5;\n\
         \x20   setp.lt.u32 %p1, %r8, %r5;\n\
         \x20   @%p1 bra L_LP_BORDER;\n\
         \x20   setp.gt.u32 %p1, %r17, %r4;\n\
         \x20   @%p1 bra L_LP_BORDER;\n\
         \x20   and.b64 %rd15, %rd8, 15;\n\
         \x20   setp.ne.u64 %p1, %rd15, 0;\n\
         \x20   @%p1 bra L_LP_BORDER;\n\
         \x20   cvt.u64.u32 %rd9, %r5; shl.b64 %rd9, %rd9, 2;\n\
         \x20   sub.u64 %rd10, %rd7, %rd9;\n\
         \x20   add.u64 %rd11, %rd7, %rd9;"
    );
    // Compute 4 contiguous interior pixels in registers using L1-cached loads + 128-bit store
    for (k, out_f) in [(0u32, "%f20"), (1u32, "%f21"), (2u32, "%f22"), (3u32, "%f23")] {
        let bo = k * 4;
        let _ = writeln!(
            &mut body,
            "    add.u64 %rd12, %rd2, %rd10; ld.global.f32 %f0, [%rd12+{bo}];\n\
             \x20   add.u64 %rd12, %rd2, %rd7;  ld.global.f32 %f1, [%rd12+{bo}];\n\
             \x20   add.u64 %rd12, %rd2, %rd11; ld.global.f32 %f2, [%rd12+{bo}];\n\
             \x20   fma.rn.f32 %f0, %f1, {c_two}, %f0; add.f32 %f0, %f0, %f2;\n\
             \x20   add.u64 %rd12, %rd3, %rd10; ld.global.f32 %f3, [%rd12+{bo}];\n\
             \x20   add.u64 %rd12, %rd3, %rd7;  ld.global.f32 %f4, [%rd12+{bo}];\n\
             \x20   add.u64 %rd12, %rd3, %rd11; ld.global.f32 %f5, [%rd12+{bo}];\n\
             \x20   fma.rn.f32 %f3, %f4, {c_two}, %f3; add.f32 %f3, %f3, %f5;\n\
             \x20   add.u64 %rd12, %rd4, %rd10; ld.global.f32 %f6, [%rd12+{bo}];\n\
             \x20   add.u64 %rd12, %rd4, %rd7;  ld.global.f32 %f7, [%rd12+{bo}];\n\
             \x20   add.u64 %rd12, %rd4, %rd11; ld.global.f32 %f8, [%rd12+{bo}];\n\
             \x20   fma.rn.f32 %f6, %f7, {c_two}, %f6; add.f32 %f6, %f6, %f8;\n\
             \x20   fma.rn.f32 %f0, %f3, {c_two}, %f0; add.f32 %f0, %f0, %f6; mul.f32 {out_f}, %f0, {c_sixteenth};"
        );
    }
    let _ = writeln!(
        &mut body,
        "    st.global.cs.v4.f32 [%rd8], {{%f20, %f21, %f22, %f23}};\n\
         \x20   bra L_LP_DONE;\n\
         L_LP_BORDER:\n\
         \x20   min.u32 %r18, %r16, %r4;\n\
         \x20   sub.s32 %r19, %r4, 1;\n\
         L_LP_BLOOP:\n\
         \x20   setp.ge.u32 %p2, %r8, %r18;\n\
         \x20   @%p2 bra L_LP_DONE;\n\
         \x20   sub.s32 %r20, %r8, %r5; max.s32 %r20, %r20, 0;\n\
         \x20   add.s32 %r21, %r8, %r5; min.s32 %r21, %r21, %r19;\n\
         \x20   cvt.u64.u32 %rd10, %r20; shl.b64 %rd10, %rd10, 2;\n\
         \x20   cvt.u64.u32 %rd7,  %r8;  shl.b64 %rd7,  %rd7,  2;\n\
         \x20   cvt.u64.u32 %rd11, %r21; shl.b64 %rd11, %rd11, 2;\n\
         \x20   add.u64 %rd12, %rd2, %rd10; ld.global.f32 %f0, [%rd12];\n\
         \x20   add.u64 %rd12, %rd2, %rd7;  ld.global.f32 %f1, [%rd12];\n\
         \x20   add.u64 %rd12, %rd2, %rd11; ld.global.f32 %f2, [%rd12];\n\
         \x20   fma.rn.f32 %f0, %f1, {c_two}, %f0; add.f32 %f0, %f0, %f2;\n\
         \x20   add.u64 %rd12, %rd3, %rd10; ld.global.f32 %f3, [%rd12];\n\
         \x20   add.u64 %rd12, %rd3, %rd7;  ld.global.f32 %f4, [%rd12];\n\
         \x20   add.u64 %rd12, %rd3, %rd11; ld.global.f32 %f5, [%rd12];\n\
         \x20   fma.rn.f32 %f3, %f4, {c_two}, %f3; add.f32 %f3, %f3, %f5;\n\
         \x20   add.u64 %rd12, %rd4, %rd10; ld.global.f32 %f6, [%rd12];\n\
         \x20   add.u64 %rd12, %rd4, %rd7;  ld.global.f32 %f7, [%rd12];\n\
         \x20   add.u64 %rd12, %rd4, %rd11; ld.global.f32 %f8, [%rd12];\n\
         \x20   fma.rn.f32 %f6, %f7, {c_two}, %f6; add.f32 %f6, %f6, %f8;\n\
         \x20   fma.rn.f32 %f0, %f3, {c_two}, %f0; add.f32 %f0, %f0, %f6; mul.f32 %f0, %f0, {c_sixteenth};\n\
         \x20   add.u64 %rd12, %rd6, %rd7; st.global.cs.f32 [%rd12], %f0;\n\
         \x20   add.u32 %r8, %r8, 1;\n\
         \x20   bra L_LP_BLOOP;\n\
         L_LP_DONE:\n\
         \x20   ret;"
    );
    let regs = compute_ptx_reg_decls(&body);
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_src,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u32 p_h,\n\
         \x20   .param .u32 p_w,\n\
         \x20   .param .u32 p_rad\n\
         ) {{\n\
         {regs}{body}}}\n"
    );
}

/// Emits a 32-lane warp butterfly online `(max, sum_exp)` reduction for `(%f0, %f2)`.
/// NaN-safe on `-inf` lanes (`%f0 == -inf`). Uses `%f20..%f24`, `%p13..%p15`.
fn emit_ptx_warp_shfl_online_lse(body: &mut String, lbl: &str) {
    for off in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            body,
            "    shfl.sync.bfly.b32 %f20, %f0, {off}, 31, 0xffffffff;\n\
             \x20   shfl.sync.bfly.b32 %f21, %f2, {off}, 31, 0xffffffff;\n\
             \x20   max.f32 %f22, %f0, %f20;\n\
             \x20   setp.gt.f32 %p13, %f22, 0fFF800000;\n\
             \x20   @!%p13 mov.f32 %f2, 0f00000000;\n\
             \x20   @!%p13 bra {lbl}_W_{off};\n\
             \x20   setp.gt.f32 %p14, %f0, 0fFF800000;\n\
             \x20   @%p14 sub.f32 %f23, %f0, %f22;\n\
             \x20   @%p14 mul.f32 %f23, %f23, 0f3FB8AA3B;\n\
             \x20   @%p14 ex2.approx.f32 %f23, %f23;\n\
             \x20   @%p14 mul.f32 %f2, %f2, %f23;\n\
             \x20   @!%p14 mov.f32 %f2, 0f00000000;\n\
             \x20   setp.gt.f32 %p15, %f20, 0fFF800000;\n\
             \x20   @%p15 sub.f32 %f24, %f20, %f22;\n\
             \x20   @%p15 mul.f32 %f24, %f24, 0f3FB8AA3B;\n\
             \x20   @%p15 ex2.approx.f32 %f24, %f24;\n\
             \x20   @%p15 fma.rn.f32 %f2, %f21, %f24, %f2;\n\
             \x20   mov.f32 %f0, %f22;\n\
             {lbl}_W_{off}:"
        );
    }
}

/// Emits 1-pass online `(m, d)` reduction over a contiguous `f32` slice `[%rd0 .. %rd0 + %rd4*4)`
/// using alignment peel + 128-bit `ld.global.v4.f32` (with fast-path skip-rescale when `m_blk <= m`)
/// + tail + 2-stage warp-shuffle / `.shared` block reduction.
/// Expects `%r1 = %ntid.x`, `%r2 = %tid.x`. Leaves block result `(m=%f0, d=%f2)` in thread 0.
fn emit_ptx_online_lse_slice(body: &mut String, lbl: &str) {
    let _ = writeln!(
        body,
        "    cvt.u64.u32 %rd7, %r2;\n\
         \x20   cvt.u64.u32 %rd8, %r1;\n\
         \x20   mov.f32 %f0, 0fFF800000;\n\
         \x20   mov.f32 %f2, 0f00000000;\n\
         \x20   and.b64 %rd15, %rd0, 15;\n\
         \x20   sub.u64 %rd16, 16, %rd15;\n\
         \x20   and.b64 %rd16, %rd16, 15;\n\
         \x20   shr.u64 %rd16, %rd16, 2;\n\
         \x20   min.u64 %rd16, %rd16, %rd4;\n\
         \x20   setp.lt.u64 %p1, %rd7, %rd16;\n\
         \x20   @!%p1 bra {lbl}_VEC_INIT;\n\
         \x20   shl.b64 %rd9, %rd7, 2;\n\
         \x20   add.u64 %rd10, %rd0, %rd9;\n\
         \x20   ld.global.f32 %f10, [%rd10];\n\
         \x20   setp.gt.f32 %p10, %f10, 0fFF800000;\n\
         \x20   @%p10 mov.f32 %f0, %f10;\n\
         \x20   @%p10 mov.f32 %f2, 0f3F800000;\n\
         {lbl}_VEC_INIT:\n\
         \x20   shl.b64 %rd17, %rd16, 2;\n\
         \x20   add.u64 %rd17, %rd0, %rd17;\n\
         \x20   sub.u64 %rd18, %rd4, %rd16;\n\
         \x20   shr.u64 %rd18, %rd18, 2;\n\
         \x20   cvt.u64.u32 %rd7, %r2;\n\
         {lbl}_VEC_LOOP:\n\
         \x20   setp.ge.u64 %p1, %rd7, %rd18;\n\
         \x20   @%p1 bra {lbl}_TAIL;\n\
         \x20   shl.b64 %rd9, %rd7, 4;\n\
         \x20   add.u64 %rd10, %rd17, %rd9;\n\
         \x20   ld.global.v4.f32 {{%f10, %f11, %f12, %f13}}, [%rd10];\n\
         \x20   max.f32 %f14, %f10, %f11;\n\
         \x20   max.f32 %f15, %f12, %f13;\n\
         \x20   max.f32 %f14, %f14, %f15;\n\
         \x20   setp.gt.f32 %p10, %f14, %f0;\n\
         \x20   @!%p10 bra {lbl}_SKIP_RS;\n\
         \x20   setp.gt.f32 %p11, %f0, 0fFF800000;\n\
         \x20   @%p11 sub.f32 %f15, %f0, %f14;\n\
         \x20   @%p11 mul.f32 %f15, %f15, 0f3FB8AA3B;\n\
         \x20   @%p11 ex2.approx.f32 %f15, %f15;\n\
         \x20   @%p11 mul.f32 %f2, %f2, %f15;\n\
         \x20   @!%p11 mov.f32 %f2, 0f00000000;\n\
         \x20   mov.f32 %f0, %f14;\n\
         {lbl}_SKIP_RS:\n\
         \x20   setp.gt.f32 %p12, %f0, 0fFF800000;\n\
         \x20   @!%p12 bra {lbl}_VEC_NEXT;\n\
         \x20   sub.f32 %f15, %f10, %f0;\n\
         \x20   mul.f32 %f15, %f15, 0f3FB8AA3B;\n\
         \x20   ex2.approx.f32 %f15, %f15;\n\
         \x20   add.f32 %f2, %f2, %f15;\n\
         \x20   sub.f32 %f15, %f11, %f0;\n\
         \x20   mul.f32 %f15, %f15, 0f3FB8AA3B;\n\
         \x20   ex2.approx.f32 %f15, %f15;\n\
         \x20   add.f32 %f2, %f2, %f15;\n\
         \x20   sub.f32 %f15, %f12, %f0;\n\
         \x20   mul.f32 %f15, %f15, 0f3FB8AA3B;\n\
         \x20   ex2.approx.f32 %f15, %f15;\n\
         \x20   add.f32 %f2, %f2, %f15;\n\
         \x20   sub.f32 %f15, %f13, %f0;\n\
         \x20   mul.f32 %f15, %f15, 0f3FB8AA3B;\n\
         \x20   ex2.approx.f32 %f15, %f15;\n\
         \x20   add.f32 %f2, %f2, %f15;\n\
         {lbl}_VEC_NEXT:\n\
         \x20   add.u64 %rd7, %rd7, %rd8;\n\
         \x20   bra {lbl}_VEC_LOOP;\n\
         {lbl}_TAIL:\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd19, %rd19, %rd16;\n\
         \x20   cvt.u64.u32 %rd7, %r2;\n\
         \x20   add.u64 %rd20, %rd19, %rd7;\n\
         \x20   setp.lt.u64 %p1, %rd20, %rd4;\n\
         \x20   @!%p1 bra {lbl}_RED;\n\
         \x20   shl.b64 %rd9, %rd20, 2;\n\
         \x20   add.u64 %rd10, %rd0, %rd9;\n\
         \x20   ld.global.f32 %f10, [%rd10];\n\
         \x20   setp.gt.f32 %p10, %f10, %f0;\n\
         \x20   @!%p10 bra {lbl}_TAIL_ADD;\n\
         \x20   setp.gt.f32 %p11, %f0, 0fFF800000;\n\
         \x20   @%p11 sub.f32 %f15, %f0, %f10;\n\
         \x20   @%p11 mul.f32 %f15, %f15, 0f3FB8AA3B;\n\
         \x20   @%p11 ex2.approx.f32 %f15, %f15;\n\
         \x20   @%p11 mul.f32 %f2, %f2, %f15;\n\
         \x20   @!%p11 mov.f32 %f2, 0f00000000;\n\
         \x20   mov.f32 %f0, %f10;\n\
         {lbl}_TAIL_ADD:\n\
         \x20   setp.gt.f32 %p12, %f0, 0fFF800000;\n\
         \x20   @!%p12 bra {lbl}_RED;\n\
         \x20   sub.f32 %f15, %f10, %f0;\n\
         \x20   mul.f32 %f15, %f15, 0f3FB8AA3B;\n\
         \x20   ex2.approx.f32 %f15, %f15;\n\
         \x20   add.f32 %f2, %f2, %f15;\n\
         {lbl}_RED:"
    );
    emit_ptx_warp_shfl_online_lse(body, &format!("{lbl}_W1"));
    let _ = writeln!(
        body,
        "    and.b32 %r3, %r2, 31;\n\
         \x20   shr.u32 %r4, %r2, 5;\n\
         \x20   setp.ne.u32 %p2, %r3, 0;\n\
         \x20   @%p2 bra {lbl}_SYNC1;\n\
         \x20   cvt.u64.u32 %rd11, %r4;\n\
         \x20   shl.b64 %rd11, %rd11, 2;\n\
         \x20   mov.u64 %rd12, smem_m;\n\
         \x20   add.u64 %rd12, %rd12, %rd11;\n\
         \x20   st.shared.f32 [%rd12], %f0;\n\
         \x20   mov.u64 %rd12, smem_s;\n\
         \x20   add.u64 %rd12, %rd12, %rd11;\n\
         \x20   st.shared.f32 [%rd12], %f2;\n\
         {lbl}_SYNC1:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ge.u32 %p3, %r2, 32;\n\
         \x20   @%p3 bra {lbl}_DONE_SLICE;\n\
         \x20   shr.u32 %r5, %r1, 5;\n\
         \x20   setp.lt.u32 %p4, %r2, %r5;\n\
         \x20   mov.f32 %f0, 0fFF800000;\n\
         \x20   mov.f32 %f2, 0f00000000;\n\
         \x20   cvt.u64.u32 %rd11, %r2;\n\
         \x20   shl.b64 %rd11, %rd11, 2;\n\
         \x20   mov.u64 %rd12, smem_m;\n\
         \x20   add.u64 %rd12, %rd12, %rd11;\n\
         \x20   @%p4 ld.shared.f32 %f0, [%rd12];\n\
         \x20   mov.u64 %rd12, smem_s;\n\
         \x20   add.u64 %rd12, %rd12, %rd11;\n\
         \x20   @%p4 ld.shared.f32 %f2, [%rd12];"
    );
    emit_ptx_warp_shfl_online_lse(body, &format!("{lbl}_W2"));
    let _ = writeln!(body, "{lbl}_DONE_SLICE:");
}

/// Emits PTX 8.0 1-pass vectorized online `(m, d)` + Split-K multi-CTA-per-row (`row_logsumexp_max_f32`):
/// 1. `{fname}`: 1-CTA-per-row 1-pass online `v4.f32` (for `rows >= 2*SMs` or short rows)
/// 2. `{fname}_splitk`: multi-CTA-per-row split-K `v4.f32` (saturates all SMs for low-row matrices)
/// 3. `{fname}_combine`: 1-warp-per-row partial `(m, d)` merge (<2 us)
fn emit_ptx_row_logsumexp_max_f32(out: &mut String, func: &Function) {
    let fname = &func.name;

    // 1. Single-CTA-per-row 1-pass online v4.f32
    let mut body = String::new();
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd0, [p_x];\n\
         \x20   ld.param.u64 %rd1, [p_lse];\n\
         \x20   ld.param.u64 %rd2, [p_max];\n\
         \x20   ld.param.u64 %rd3, [p_rows];\n\
         \x20   ld.param.u64 %rd4, [p_cols];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   cvt.u64.u32 %rd5, %r0;\n\
         \x20   setp.ge.u64 %p0, %rd5, %rd3;\n\
         \x20   @%p0 bra L_LSE_DONE;\n\
         \x20   setp.eq.u64 %p0, %rd4, 0;\n\
         \x20   @%p0 bra L_LSE_DONE;\n\
         \x20   mul.lo.u64 %rd6, %rd5, %rd4;\n\
         \x20   shl.b64 %rd6, %rd6, 2;\n\
         \x20   add.u64 %rd0, %rd0, %rd6;\n\
         \x20   mov.u32 %r1, %ntid.x;\n\
         \x20   mov.u32 %r2, %tid.x;"
    );
    emit_ptx_online_lse_slice(&mut body, "L_LSE1");
    let _ = writeln!(
        &mut body,
        "    setp.ne.u32 %p5, %r2, 0;\n\
         \x20   @%p5 bra L_LSE_DONE;\n\
         \x20   lg2.approx.f32 %f13, %f2;\n\
         \x20   fma.rn.f32 %f14, %f13, 0f3F317218, %f0;\n\
         \x20   shl.b64 %rd13, %rd5, 2;\n\
         \x20   add.u64 %rd14, %rd1, %rd13;\n\
         \x20   st.global.f32 [%rd14], %f14;\n\
         \x20   add.u64 %rd14, %rd2, %rd13;\n\
         \x20   st.global.f32 [%rd14], %f0;\n\
         L_LSE_DONE:\n\
         \x20   ret;"
    );
    let regs = compute_ptx_reg_decls(&body);
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_lse,\n\
         \x20   .param .u64 p_max,\n\
         \x20   .param .u64 p_rows,\n\
         \x20   .param .u64 p_cols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem_m[32];\n\
         \x20   .shared .align 4 .f32 smem_s[32];\n\
         {regs}{body}}}\n"
    );

    // 2. Multi-CTA-per-row Split-K `{fname}_splitk`
    let mut skbody = String::new();
    let _ = writeln!(
        &mut skbody,
        "    ld.param.u64 %rd0, [p_x];\n\
         \x20   ld.param.u64 %rd1, [p_part_m];\n\
         \x20   ld.param.u64 %rd2, [p_part_d];\n\
         \x20   ld.param.u64 %rd3, [p_rows];\n\
         \x20   ld.param.u64 %rd21, [p_cols];\n\
         \x20   ld.param.u64 %rd22, [p_splits];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   mov.u32 %r6, %ctaid.y;\n\
         \x20   cvt.u64.u32 %rd5, %r0;\n\
         \x20   cvt.u64.u32 %rd23, %r6;\n\
         \x20   setp.ge.u64 %p0, %rd5, %rd3;\n\
         \x20   @%p0 bra L_LSK_DONE;\n\
         \x20   setp.ge.u64 %p0, %rd23, %rd22;\n\
         \x20   @%p0 bra L_LSK_DONE;\n\
         \x20   add.u64 %rd24, %rd21, %rd22;\n\
         \x20   sub.u64 %rd24, %rd24, 1;\n\
         \x20   div.u64 %rd24, %rd24, %rd22;\n\
         \x20   add.u64 %rd24, %rd24, 3;\n\
         \x20   and.b64 %rd24, %rd24, 0xFFFFFFFFFFFFFFFCU;\n\
         \x20   mul.lo.u64 %rd25, %rd23, %rd24;\n\
         \x20   min.u64 %rd25, %rd25, %rd21;\n\
         \x20   add.u64 %rd26, %rd25, %rd24;\n\
         \x20   min.u64 %rd26, %rd26, %rd21;\n\
         \x20   sub.u64 %rd4, %rd26, %rd25;\n\
         \x20   mul.lo.u64 %rd6, %rd5, %rd21;\n\
         \x20   add.u64 %rd6, %rd6, %rd25;\n\
         \x20   shl.b64 %rd6, %rd6, 2;\n\
         \x20   add.u64 %rd0, %rd0, %rd6;\n\
         \x20   mov.u32 %r1, %ntid.x;\n\
         \x20   mov.u32 %r2, %tid.x;"
    );
    emit_ptx_online_lse_slice(&mut skbody, "L_LSESK");
    let _ = writeln!(
        &mut skbody,
        "    setp.ne.u32 %p5, %r2, 0;\n\
         \x20   @%p5 bra L_LSK_DONE;\n\
         \x20   mad.lo.u64 %rd13, %rd5, %rd22, %rd23;\n\
         \x20   shl.b64 %rd13, %rd13, 2;\n\
         \x20   add.u64 %rd14, %rd1, %rd13;\n\
         \x20   st.global.f32 [%rd14], %f0;\n\
         \x20   add.u64 %rd14, %rd2, %rd13;\n\
         \x20   st.global.f32 [%rd14], %f2;\n\
         L_LSK_DONE:\n\
         \x20   ret;"
    );
    let skregs = compute_ptx_reg_decls(&skbody);
    let _ = writeln!(
        out,
        ".visible .entry {fname}_splitk(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_part_m,\n\
         \x20   .param .u64 p_part_d,\n\
         \x20   .param .u64 p_rows,\n\
         \x20   .param .u64 p_cols,\n\
         \x20   .param .u64 p_splits\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem_m[32];\n\
         \x20   .shared .align 4 .f32 smem_s[32];\n\
         {skregs}{skbody}}}\n"
    );

    // 3. 1-warp-per-row Split-K Combine `{fname}_combine`
    let mut cbody = String::new();
    let _ = writeln!(
        &mut cbody,
        "    ld.param.u64 %rd0, [p_part_m];\n\
         \x20   ld.param.u64 %rd1, [p_part_d];\n\
         \x20   ld.param.u64 %rd2, [p_lse];\n\
         \x20   ld.param.u64 %rd3, [p_max];\n\
         \x20   ld.param.u64 %rd4, [p_rows];\n\
         \x20   ld.param.u64 %rd5, [p_splits];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   cvt.u64.u32 %rd6, %r0;\n\
         \x20   setp.ge.u64 %p0, %rd6, %rd4;\n\
         \x20   @%p0 bra L_LCB_DONE;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   cvt.u64.u32 %rd7, %r2;\n\
         \x20   mov.f32 %f0, 0fFF800000;\n\
         \x20   mov.f32 %f2, 0f00000000;\n\
         \x20   setp.lt.u64 %p1, %rd7, %rd5;\n\
         \x20   @!%p1 bra L_LCB_RED;\n\
         \x20   mad.lo.u64 %rd8, %rd6, %rd5, %rd7;\n\
         \x20   shl.b64 %rd8, %rd8, 2;\n\
         \x20   add.u64 %rd9, %rd0, %rd8;\n\
         \x20   ld.global.f32 %f0, [%rd9];\n\
         \x20   add.u64 %rd9, %rd1, %rd8;\n\
         \x20   ld.global.f32 %f2, [%rd9];\n\
         L_LCB_RED:"
    );
    emit_ptx_warp_shfl_online_lse(&mut cbody, "L_LCB");
    let _ = writeln!(
        &mut cbody,
        "    setp.ne.u32 %p5, %r2, 0;\n\
         \x20   @%p5 bra L_LCB_DONE;\n\
         \x20   lg2.approx.f32 %f13, %f2;\n\
         \x20   fma.rn.f32 %f14, %f13, 0f3F317218, %f0;\n\
         \x20   shl.b64 %rd10, %rd6, 2;\n\
         \x20   add.u64 %rd11, %rd2, %rd10;\n\
         \x20   st.global.f32 [%rd11], %f14;\n\
         \x20   add.u64 %rd11, %rd3, %rd10;\n\
         \x20   st.global.f32 [%rd11], %f0;\n\
         L_LCB_DONE:\n\
         \x20   ret;"
    );
    let cregs = compute_ptx_reg_decls(&cbody);
    let _ = writeln!(
        out,
        ".visible .entry {fname}_combine(\n\
         \x20   .param .u64 p_part_m,\n\
         \x20   .param .u64 p_part_d,\n\
         \x20   .param .u64 p_lse,\n\
         \x20   .param .u64 p_max,\n\
         \x20   .param .u64 p_rows,\n\
         \x20   .param .u64 p_splits\n\
         ) {{\n\
         {cregs}{cbody}}}\n"
    );
}

/// Emits PTX 8.0 two-kernel stream-async Rescaled CFG (`cfg_combine_rescale_f32`):
/// 1. `{fname}_reduce`: fused 4-way warp+shared+atomic reduction of `(sum_c, sum_c2, sum_g, sum_g2)`
/// 2. `{fname}`: reads the 4-float device stats directly (zero host sync!) and writes rescaled CFG `out[i]`.
fn emit_ptx_cfg_combine_rescale_f32(out: &mut String, func: &Function) {
    let fname = &func.name;

    // Pass 1: `{fname}_reduce`
    let mut rbody = String::new();
    let _ = writeln!(
        &mut rbody,
        "    ld.param.u64 %rd0, [p_cond];\n\
         \x20   ld.param.u64 %rd1, [p_uncond];\n\
         \x20   ld.param.u64 %rd2, [p_stats];\n\
         \x20   ld.param.f32 %f14, [p_gs];\n\
         \x20   ld.param.u64 %rd3, [p_n];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   mov.u32 %r1, %ntid.x;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   mov.u32 %r3, %nctaid.x;\n\
         \x20   mad.lo.u32 %r4, %r0, %r1, %r2;\n\
         \x20   mul.lo.u32 %r5, %r3, %r1;\n\
         \x20   cvt.u64.u32 %rd4, %r4;\n\
         \x20   cvt.u64.u32 %rd5, %r5;\n\
         \x20   mov.f32 %f0, 0f00000000;\n\
         \x20   mov.f32 %f1, 0f00000000;\n\
         \x20   mov.f32 %f2, 0f00000000;\n\
         \x20   mov.f32 %f3, 0f00000000;\n\
         L_CFGR_LOOP:\n\
         \x20   setp.ge.u64 %p0, %rd4, %rd3;\n\
         \x20   @%p0 bra L_CFGR_RED;\n\
         \x20   shl.b64 %rd6, %rd4, 2;\n\
         \x20   add.u64 %rd7, %rd0, %rd6;\n\
         \x20   add.u64 %rd8, %rd1, %rd6;\n\
         \x20   ld.global.f32 %f10, [%rd7];\n\
         \x20   ld.global.f32 %f11, [%rd8];\n\
         \x20   sub.f32 %f12, %f10, %f11;\n\
         \x20   fma.rn.f32 %f13, %f14, %f12, %f11;\n\
         \x20   add.f32 %f0, %f0, %f10;\n\
         \x20   fma.rn.f32 %f1, %f10, %f10, %f1;\n\
         \x20   add.f32 %f2, %f2, %f13;\n\
         \x20   fma.rn.f32 %f3, %f13, %f13, %f3;\n\
         \x20   add.u64 %rd4, %rd4, %rd5;\n\
         \x20   bra L_CFGR_LOOP;\n\
         L_CFGR_RED:"
    );
    emit_ptx_block_reduce_to_global_store(
        &mut rbody,
        "%rd2",
        &["%f0", "%f1", "%f2", "%f3"],
        &["smem_0", "smem_1", "smem_2", "smem_3"],
        "L_CFGR",
        true,
    );
    let rregs = compute_ptx_reg_decls(&rbody);
    let _ = writeln!(
        out,
        ".visible .entry {fname}_reduce(\n\
         \x20   .param .u64 p_cond,\n\
         \x20   .param .u64 p_uncond,\n\
         \x20   .param .u64 p_stats,\n\
         \x20   .param .f32 p_gs,\n\
         \x20   .param .u64 p_n\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem_0[32];\n\
         \x20   .shared .align 4 .f32 smem_1[32];\n\
         \x20   .shared .align 4 .f32 smem_2[32];\n\
         \x20   .shared .align 4 .f32 smem_3[32];\n\
         {rregs}{rbody}}}\n"
    );
    emit_ptx_deterministic_pass2_reduce(out, &format!("{fname}_pass2"), 4);

    // Pass 2: `{fname}` (apply blend using on-device stats)
    let mut abody = String::new();
    let _ = writeln!(
        &mut abody,
        "    ld.param.u64 %rd0, [p_cond];\n\
         \x20   ld.param.u64 %rd1, [p_uncond];\n\
         \x20   ld.param.u64 %rd2, [p_stats];\n\
         \x20   ld.param.u64 %rd3, [p_out];\n\
         \x20   ld.param.f32 %f0, [p_gs];\n\
         \x20   ld.param.f32 %f1, [p_rf];\n\
         \x20   ld.param.u64 %rd4, [p_n];\n\
         \x20   ld.global.f32 %f2, [%rd2];\n\
         \x20   ld.global.f32 %f3, [%rd2+4];\n\
         \x20   ld.global.f32 %f4, [%rd2+8];\n\
         \x20   ld.global.f32 %f5, [%rd2+12];\n\
         \x20   cvt.rn.f32.u64 %f6, %rd4;\n\
         \x20   div.rn.f32 %f7, 0f3F800000, %f6;\n\
         \x20   mul.f32 %f8, %f2, %f7;\n\
         \x20   mul.f32 %f9, %f3, %f7;\n\
         \x20   mul.f32 %f10, %f8, %f8;\n\
         \x20   sub.f32 %f11, %f9, %f10;\n\
         \x20   max.f32 %f11, %f11, 0f00000000;\n\
         \x20   sqrt.rn.f32 %f12, %f11;\n\
         \x20   mul.f32 %f13, %f4, %f7;\n\
         \x20   mul.f32 %f14, %f5, %f7;\n\
         \x20   mul.f32 %f15, %f13, %f13;\n\
         \x20   sub.f32 %f16, %f14, %f15;\n\
         \x20   max.f32 %f16, %f16, 0f00000000;\n\
         \x20   sqrt.rn.f32 %f17, %f16;\n\
         \x20   setp.gt.f32 %p1, %f17, 0f358637BD;\n\
         \x20   @%p1 div.rn.f32 %f18, %f12, %f17;\n\
         \x20   @!%p1 mov.f32 %f18, 0f3F800000;\n\
         \x20   sub.f32 %f19, 0f3F800000, %f1;\n\
         \x20   fma.rn.f32 %f20, %f1, %f18, %f19;\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   mov.u32 %r1, %ntid.x;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   mov.u32 %r3, %nctaid.x;\n\
         \x20   mad.lo.u32 %r4, %r0, %r1, %r2;\n\
         \x20   mul.lo.u32 %r5, %r3, %r1;\n\
         \x20   cvt.u64.u32 %rd5, %r4;\n\
         \x20   cvt.u64.u32 %rd6, %r5;\n\
         L_CFGA_LOOP:\n\
         \x20   setp.ge.u64 %p0, %rd5, %rd4;\n\
         \x20   @%p0 bra L_CFGA_DONE;\n\
         \x20   shl.b64 %rd7, %rd5, 2;\n\
         \x20   add.u64 %rd8, %rd0, %rd7;\n\
         \x20   add.u64 %rd9, %rd1, %rd7;\n\
         \x20   add.u64 %rd10, %rd3, %rd7;\n\
         \x20   ld.global.f32 %f21, [%rd8];\n\
         \x20   ld.global.f32 %f22, [%rd9];\n\
         \x20   sub.f32 %f23, %f21, %f22;\n\
         \x20   fma.rn.f32 %f24, %f0, %f23, %f22;\n\
         \x20   mul.f32 %f24, %f24, %f20;\n\
         \x20   st.global.f32 [%rd10], %f24;\n\
         \x20   add.u64 %rd5, %rd5, %rd6;\n\
         \x20   bra L_CFGA_LOOP;\n\
         L_CFGA_DONE:\n\
         \x20   ret;"
    );
    let aregs = compute_ptx_reg_decls(&abody);
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_cond,\n\
         \x20   .param .u64 p_uncond,\n\
         \x20   .param .u64 p_stats,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .f32 p_gs,\n\
         \x20   .param .f32 p_rf,\n\
         \x20   .param .u64 p_n\n\
         ) {{\n\
         {aregs}{abody}}}\n"
    );
}

/// Emits PTX 8.0 1-Pass 1024-elem/CTA Coalesced `v4.s32` Epoch-Tagged Warp-Parallel 32-Lane
/// Decoupled Lookback inclusive prefix scan (256 threads x 4 elems = 1024 elems/CTA, cycle-1
/// `ld.global.v4.s32` using `%ctaid.x` matching CUB `AgentScan` with zero atomic counter
/// serialization, monotonic epoch tags eliminating per-call `cuMemsetD32Async`, and
/// `vote.sync.ballot.b32` + `brev`/`clz` scanning up to 32 predecessor tiles in 1 L2 round-trip).
fn emit_ptx_prefix_scan_i32(out: &mut String, func: &Function) {
    let fname = &func.name;

    let mut body = String::new();
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd0, [p_in];\n\
         \x20   ld.param.u64 %rd1, [p_out];\n\
         \x20   ld.param.u64 %rd2, [p_desc];\n\
         \x20   ld.param.u64 %rd3, [p_n];\n\
         \x20   ld.param.u32 %r26, [p_gen];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   mov.u32 %r1, %tid.x;\n\
         \x20   setp.eq.u64 %p9, %rd2, 0;\n\
         \x20   cvt.u64.u32 %rd4, %r0;\n\
         \x20   shl.b64 %rd4, %rd4, 10;\n\
         \x20   cvt.u64.u32 %rd5, %r1;\n\
         \x20   shl.b64 %rd5, %rd5, 2;\n\
         \x20   add.u64 %rd6, %rd4, %rd5;\n\
         \x20   shl.b64 %rd7, %rd6, 2;\n\
         \x20   add.u64 %rd8, %rd0, %rd7;\n\
         \x20   add.u64 %rd9, %rd1, %rd7;\n\
         \x20   add.u64 %rd10, %rd4, 1024;\n\
         \x20   setp.le.u64 %p0, %rd10, %rd3;\n\
         \x20   and.b64 %rd11, %rd0, 15;\n\
         \x20   setp.eq.u64 %p1, %rd11, 0;\n\
         \x20   and.pred %p2, %p0, %p1;\n\
         \x20   @!%p2 bra L_DL_LOAD_SCALAR;\n\
         \x20   ld.global.v4.s32 {{%r10, %r11, %r12, %r13}}, [%rd8];\n\
         \x20   bra L_DL_LOAD_DONE;\n\
         L_DL_LOAD_SCALAR:\n\
         \x20   mov.s32 %r10, 0;\n\
         \x20   mov.s32 %r11, 0;\n\
         \x20   mov.s32 %r12, 0;\n\
         \x20   mov.s32 %r13, 0;\n\
         \x20   setp.lt.u64 %p3, %rd6, %rd3;\n\
         \x20   @%p3 ld.global.s32 %r10, [%rd8];\n\
         \x20   add.u64 %rd12, %rd6, 1;\n\
         \x20   setp.lt.u64 %p3, %rd12, %rd3;\n\
         \x20   @%p3 ld.global.s32 %r11, [%rd8+4];\n\
         \x20   add.u64 %rd12, %rd6, 2;\n\
         \x20   setp.lt.u64 %p3, %rd12, %rd3;\n\
         \x20   @%p3 ld.global.s32 %r12, [%rd8+8];\n\
         \x20   add.u64 %rd12, %rd6, 3;\n\
         \x20   setp.lt.u64 %p3, %rd12, %rd3;\n\
         \x20   @%p3 ld.global.s32 %r13, [%rd8+12];\n\
         L_DL_LOAD_DONE:\n\
         \x20   add.s32 %r11, %r11, %r10;\n\
         \x20   add.s32 %r12, %r12, %r11;\n\
         \x20   add.s32 %r13, %r13, %r12;\n\
         \x20   mov.s32 %r3, %r13;\n\
         \x20   shfl.sync.up.b32 %r4|%p1, %r3, 1, 0x0, 0xffffffff;\n\
         \x20   @%p1 add.s32 %r3, %r3, %r4;\n\
         \x20   shfl.sync.up.b32 %r4|%p1, %r3, 2, 0x0, 0xffffffff;\n\
         \x20   @%p1 add.s32 %r3, %r3, %r4;\n\
         \x20   shfl.sync.up.b32 %r4|%p1, %r3, 4, 0x0, 0xffffffff;\n\
         \x20   @%p1 add.s32 %r3, %r3, %r4;\n\
         \x20   shfl.sync.up.b32 %r4|%p1, %r3, 8, 0x0, 0xffffffff;\n\
         \x20   @%p1 add.s32 %r3, %r3, %r4;\n\
         \x20   shfl.sync.up.b32 %r4|%p1, %r3, 16, 0x0, 0xffffffff;\n\
         \x20   @%p1 add.s32 %r3, %r3, %r4;\n\
         \x20   sub.s32 %r14, %r3, %r13;\n\
         \x20   and.b32 %r5, %r1, 31;\n\
         \x20   shr.u32 %r6, %r1, 5;\n\
         \x20   setp.ne.u32 %p2, %r5, 31;\n\
         \x20   @%p2 bra L_DL_SYNC1;\n\
         \x20   cvt.u64.u32 %rd13, %r6;\n\
         \x20   shl.b64 %rd13, %rd13, 2;\n\
         \x20   mov.u64 %rd14, smem_w;\n\
         \x20   add.u64 %rd14, %rd14, %rd13;\n\
         \x20   st.shared.s32 [%rd14], %r3;\n\
         L_DL_SYNC1:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ge.u32 %p3, %r1, 32;\n\
         \x20   @%p3 bra L_DL_SYNC2;\n\
         \x20   setp.lt.u32 %p4, %r1, 8;\n\
         \x20   mov.s32 %r7, 0;\n\
         \x20   cvt.u64.u32 %rd13, %r1;\n\
         \x20   shl.b64 %rd13, %rd13, 2;\n\
         \x20   mov.u64 %rd14, smem_w;\n\
         \x20   add.u64 %rd14, %rd14, %rd13;\n\
         \x20   @%p4 ld.shared.s32 %r7, [%rd14];\n\
         \x20   shfl.sync.up.b32 %r8|%p1, %r7, 1, 0x0, 0xffffffff;\n\
         \x20   @%p1 add.s32 %r7, %r7, %r8;\n\
         \x20   shfl.sync.up.b32 %r8|%p1, %r7, 2, 0x0, 0xffffffff;\n\
         \x20   @%p1 add.s32 %r7, %r7, %r8;\n\
         \x20   shfl.sync.up.b32 %r8|%p1, %r7, 4, 0x0, 0xffffffff;\n\
         \x20   @%p1 add.s32 %r7, %r7, %r8;\n\
         \x20   @%p4 st.shared.s32 [%rd14], %r7;\n\
         \x20   shfl.sync.idx.b32 %r15, %r7, 7, 31, 0xffffffff;\n\
         \x20   @!%p9 bra L_DL_MULTI;\n\
         \x20   setp.eq.u32 %p5, %r1, 0;\n\
         \x20   @%p5 st.shared.s32 [smem_w+36], 0;\n\
         \x20   bra L_DL_SYNC2;\n\
         L_DL_MULTI:\n\
         \x20   shl.b32 %r27, %r26, 2;\n\
         \x20   or.b32 %r28, %r27, 2;\n\
         \x20   or.b32 %r27, %r27, 1;\n\
         \x20   cvt.u64.u32 %rd26, %r27;\n\
         \x20   shl.b64 %rd26, %rd26, 32;\n\
         \x20   cvt.u64.u32 %rd27, %r28;\n\
         \x20   shl.b64 %rd27, %rd27, 32;\n\
         \x20   cvt.u64.u32 %rd16, %r0;\n\
         \x20   shl.b64 %rd16, %rd16, 3;\n\
         \x20   add.u64 %rd17, %rd2, %rd16;\n\
         \x20   setp.eq.u32 %p5, %r1, 0;\n\
         \x20   setp.ne.u32 %p6, %r0, 0;\n\
         \x20   @%p6 bra L_DL_PUB_AGG;\n\
         \x20   @!%p5 bra L_DL_SYNC2;\n\
         \x20   cvt.u64.u32 %rd20, %r15;\n\
         \x20   or.b64 %rd20, %rd20, %rd27;\n\
         \x20   st.release.gpu.global.u64 [%rd17], %rd20;\n\
         \x20   st.shared.s32 [smem_w+36], 0;\n\
         \x20   bra L_DL_SYNC2;\n\
         L_DL_PUB_AGG:\n\
         \x20   @!%p5 bra L_DL_LB_INIT;\n\
         \x20   cvt.u64.u32 %rd20, %r15;\n\
         \x20   or.b64 %rd20, %rd20, %rd26;\n\
         \x20   st.release.gpu.global.u64 [%rd17], %rd20;\n\
         L_DL_LB_INIT:\n\
         \x20   mov.s32 %r16, 0;\n\
         \x20   mov.s32 %r17, %r0;\n\
         L_DL_LB:\n\
         \x20   sub.s32 %r29, %r17, 1;\n\
         \x20   sub.s32 %r29, %r29, %r1;\n\
         \x20   setp.ge.s32 %p11, %r29, 0;\n\
         \x20   mov.u32 %r18, %r28;\n\
         \x20   mov.s32 %r19, 0;\n\
         \x20   @!%p11 bra L_DL_VOTE;\n\
         \x20   cvt.u64.u32 %rd21, %r29;\n\
         \x20   shl.b64 %rd21, %rd21, 3;\n\
         \x20   add.u64 %rd21, %rd2, %rd21;\n\
         \x20   ld.acquire.gpu.global.u64 %rd22, [%rd21];\n\
         \x20   shr.u64 %rd23, %rd22, 32;\n\
         \x20   cvt.u32.u64 %r18, %rd23;\n\
         \x20   cvt.u32.u64 %r19, %rd22;\n\
         L_DL_VOTE:\n\
         \x20   setp.eq.u32 %p6, %r18, %r27;\n\
         \x20   setp.eq.u32 %p7, %r18, %r28;\n\
         \x20   or.pred %p10, %p6, %p7;\n\
         \x20   vote.sync.ballot.b32 %r30, %p10, 0xffffffff;\n\
         \x20   vote.sync.ballot.b32 %r31, %p7, 0xffffffff;\n\
         \x20   not.b32 %r32, %r30;\n\
         \x20   brev.b32 %r32, %r32;\n\
         \x20   clz.b32 %r32, %r32;\n\
         \x20   brev.b32 %r33, %r31;\n\
         \x20   clz.b32 %r33, %r33;\n\
         \x20   setp.le.u32 %p12, %r32, %r33;\n\
         \x20   setp.lt.u32 %p13, %r32, 32;\n\
         \x20   and.pred %p12, %p12, %p13;\n\
         \x20   @%p12 bra L_DL_LB;\n\
         \x20   setp.le.u32 %p14, %r1, %r33;\n\
         \x20   selp.s32 %r34, %r19, 0, %p14;\n\
         \x20   shfl.sync.bfly.b32 %r35, %r34, 16, 31, 0xffffffff;\n\
         \x20   add.s32 %r34, %r34, %r35;\n\
         \x20   shfl.sync.bfly.b32 %r35, %r34, 8, 31, 0xffffffff;\n\
         \x20   add.s32 %r34, %r34, %r35;\n\
         \x20   shfl.sync.bfly.b32 %r35, %r34, 4, 31, 0xffffffff;\n\
         \x20   add.s32 %r34, %r34, %r35;\n\
         \x20   shfl.sync.bfly.b32 %r35, %r34, 2, 31, 0xffffffff;\n\
         \x20   add.s32 %r34, %r34, %r35;\n\
         \x20   shfl.sync.bfly.b32 %r35, %r34, 1, 31, 0xffffffff;\n\
         \x20   add.s32 %r34, %r34, %r35;\n\
         \x20   add.s32 %r16, %r16, %r34;\n\
         \x20   setp.lt.u32 %p15, %r33, 32;\n\
         \x20   @%p15 bra L_DL_LB_DONE;\n\
         \x20   sub.s32 %r17, %r17, 32;\n\
         \x20   bra L_DL_LB;\n\
         L_DL_LB_DONE:\n\
         \x20   @!%p5 bra L_DL_SYNC2;\n\
         \x20   add.s32 %r20, %r16, %r15;\n\
         \x20   cvt.u64.u32 %rd20, %r20;\n\
         \x20   or.b64 %rd20, %rd20, %rd27;\n\
         \x20   st.release.gpu.global.u64 [%rd17], %rd20;\n\
         \x20   st.shared.s32 [smem_w+36], %r16;\n\
         L_DL_SYNC2:\n\
         \x20   bar.sync 0;\n\
         \x20   ld.shared.s32 %r21, [smem_w+36];\n\
         \x20   setp.eq.u32 %p5, %r6, 0;\n\
         \x20   @%p5 bra L_DL_ADD_W;\n\
         \x20   sub.u32 %r9, %r6, 1;\n\
         \x20   cvt.u64.u32 %rd13, %r9;\n\
         \x20   shl.b64 %rd13, %rd13, 2;\n\
         \x20   mov.u64 %rd14, smem_w;\n\
         \x20   add.u64 %rd14, %rd14, %rd13;\n\
         \x20   ld.shared.s32 %r22, [%rd14];\n\
         \x20   add.s32 %r21, %r21, %r22;\n\
         L_DL_ADD_W:\n\
         \x20   add.s32 %r21, %r21, %r14;\n\
         \x20   add.s32 %r10, %r10, %r21;\n\
         \x20   add.s32 %r11, %r11, %r21;\n\
         \x20   add.s32 %r12, %r12, %r21;\n\
         \x20   add.s32 %r13, %r13, %r21;\n\
         \x20   and.b64 %rd11, %rd1, 15;\n\
         \x20   setp.eq.u64 %p1, %rd11, 0;\n\
         \x20   and.pred %p2, %p0, %p1;\n\
         \x20   @!%p2 bra L_DL_STORE_SCALAR;\n\
         \x20   st.global.v4.s32 [%rd9], {{%r10, %r11, %r12, %r13}};\n\
         \x20   ret;\n\
         L_DL_STORE_SCALAR:\n\
         \x20   setp.lt.u64 %p3, %rd6, %rd3;\n\
         \x20   @%p3 st.global.s32 [%rd9], %r10;\n\
         \x20   add.u64 %rd12, %rd6, 1;\n\
         \x20   setp.lt.u64 %p3, %rd12, %rd3;\n\
         \x20   @%p3 st.global.s32 [%rd9+4], %r11;\n\
         \x20   add.u64 %rd12, %rd6, 2;\n\
         \x20   setp.lt.u64 %p3, %rd12, %rd3;\n\
         \x20   @%p3 st.global.s32 [%rd9+8], %r12;\n\
         \x20   add.u64 %rd12, %rd6, 3;\n\
         \x20   setp.lt.u64 %p3, %rd12, %rd3;\n\
         \x20   @%p3 st.global.s32 [%rd9+12], %r13;\n\
         \x20   ret;"
    );
    let regs = compute_ptx_reg_decls(&body);
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_in,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_desc,\n\
         \x20   .param .u64 p_n,\n\
         \x20   .param .u32 p_gen\n\
         ) {{\n\
         \x20   .shared .align 4 .s32 smem_w[32];\n\
         {regs}{body}}}\n"
    );

    // Retained auxiliary offset-add entry for PTX ABI compatibility
    let mut abody = String::new();
    let _ = writeln!(
        &mut abody,
        "    ld.param.u64 %rd0, [p_out];\n\
         \x20   ld.param.u64 %rd1, [p_boff];\n\
         \x20   ld.param.u64 %rd2, [p_n];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   setp.eq.u32 %p0, %r0, 0;\n\
         \x20   @%p0 bra L_PSA_DONE;\n\
         \x20   mov.u32 %r1, %tid.x;\n\
         \x20   cvt.u64.u32 %rd3, %r0;\n\
         \x20   shl.b64 %rd4, %rd3, 8;\n\
         \x20   cvt.u64.u32 %rd5, %r1;\n\
         \x20   add.u64 %rd4, %rd4, %rd5;\n\
         \x20   setp.ge.u64 %p1, %rd4, %rd2;\n\
         \x20   @%p1 bra L_PSA_DONE;\n\
         \x20   sub.u64 %rd6, %rd3, 1;\n\
         \x20   shl.b64 %rd6, %rd6, 2;\n\
         \x20   add.u64 %rd7, %rd1, %rd6;\n\
         \x20   ld.global.s32 %r2, [%rd7];\n\
         \x20   shl.b64 %rd8, %rd4, 2;\n\
         \x20   add.u64 %rd9, %rd0, %rd8;\n\
         \x20   ld.global.s32 %r3, [%rd9];\n\
         \x20   add.s32 %r3, %r3, %r2;\n\
         \x20   st.global.s32 [%rd9], %r3;\n\
         L_PSA_DONE:\n\
         \x20   ret;"
    );
    let aregs = compute_ptx_reg_decls(&abody);
    let _ = writeln!(
        out,
        ".visible .entry {fname}_add_offsets(\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_boff,\n\
         \x20   .param .u64 p_n\n\
         ) {{\n\
         {aregs}{abody}}}\n"
    );
}

/// Emits PTX 8.0 race-free parallel atomic scatter-min (`atom.global.min.s32`) over verified indices.
fn emit_ptx_scatter_min_i32(out: &mut String, func: &Function) {
    let fname = &func.name;
    let mut body = String::new();
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd0, [p_idx];\n\
         \x20   ld.param.u64 %rd1, [p_val];\n\
         \x20   ld.param.u64 %rd2, [p_out];\n\
         \x20   ld.param.u64 %rd3, [p_n];\n\
         \x20   ld.param.u64 %rd4, [p_m];\n\
         \x20   mov.u32 %r0, %ctaid.x;\n\
         \x20   mov.u32 %r1, %ntid.x;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   mov.u32 %r3, %nctaid.x;\n\
         \x20   mad.lo.u32 %r4, %r0, %r1, %r2;\n\
         \x20   mul.lo.u32 %r5, %r3, %r1;\n\
         \x20   cvt.u64.u32 %rd5, %r4;\n\
         \x20   cvt.u64.u32 %rd6, %r5;\n\
         L_SM_LOOP:\n\
         \x20   setp.ge.u64 %p0, %rd5, %rd3;\n\
         \x20   @%p0 bra L_SM_DONE;\n\
         \x20   shl.b64 %rd7, %rd5, 2;\n\
         \x20   add.u64 %rd8, %rd0, %rd7;\n\
         \x20   ld.global.s32 %r6, [%rd8];\n\
         \x20   setp.lt.s32 %p1, %r6, 0;\n\
         \x20   @%p1 bra L_SM_NEXT;\n\
         \x20   cvt.s64.s32 %rd9, %r6;\n\
         \x20   setp.ge.s64 %p2, %rd9, %rd4;\n\
         \x20   @%p2 bra L_SM_NEXT;\n\
         \x20   add.u64 %rd10, %rd1, %rd7;\n\
         \x20   ld.global.s32 %r7, [%rd10];\n\
         \x20   shl.b64 %rd11, %rd9, 2;\n\
         \x20   add.u64 %rd12, %rd2, %rd11;\n\
         \x20   atom.global.min.s32 %r8, [%rd12], %r7;\n\
         L_SM_NEXT:\n\
         \x20   add.u64 %rd5, %rd5, %rd6;\n\
         \x20   bra L_SM_LOOP;\n\
         L_SM_DONE:\n\
         \x20   ret;"
    );
    let regs = compute_ptx_reg_decls(&body);
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_idx,\n\
         \x20   .param .u64 p_val,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_n,\n\
         \x20   .param .u64 p_m\n\
         ) {{\n\
         {regs}{body}}}\n"
    );
}
/// `{%fx0..%fx7}` and scale `%fsc`, accumulating into `%facc`. Uses `%r_n`, `%f_q`, `%f_dot`.
fn emit_q4_u32_dot8(
    out: &mut String,
    w_reg: &str,
    sc_reg: &str,
    acc_reg: &str,
    x_regs: [&str; 8],
) {
    // Marlin-style `lop3.b32` (LUT 0xEA) + FP16 magic-bias `0x64006400` -> `sub.f16x2 0x64086408`.
    // Each masked word holds (nibble_p, nibble_{p+4}) in its two `.f16` halves.
    let _ = writeln!(out, "    mov.f32 %f_dot, 0f00000000;");
    let _ = writeln!(out, "    {{");
    let _ = writeln!(out, "        .reg .b32 %r_l3m, %r_l3b, %r_l3s, %r_l3d;");
    let _ = writeln!(out, "        .reg .f16 %h_l3lo, %h_l3hi;");
    let _ = writeln!(out, "        mov.b32 %r_l3m, 0x64006400;");
    let _ = writeln!(out, "        mov.b32 %r_l3b, 0x64086408;");
    for p in 0..4 {
        let shift = p * 4;
        if shift == 0 {
            let _ = writeln!(out, "        mov.b32 %r_l3s, {w_reg};");
        } else {
            let _ = writeln!(out, "        shr.u32 %r_l3s, {w_reg}, {shift};");
        }
        let _ = writeln!(out, "        lop3.b32 %r_l3d, %r_l3s, 0x000F000F, %r_l3m, 0xEA;");
        let _ = writeln!(out, "        sub.f16x2 %r_l3d, %r_l3d, %r_l3b;");
        let _ = writeln!(out, "        mov.b32 {{%h_l3lo, %h_l3hi}}, %r_l3d;");
        let _ = writeln!(out, "        cvt.f32.f16 %f_q, %h_l3lo;");
        let _ = writeln!(out, "        fma.rn.f32 %f_dot, %f_q, {}, %f_dot;", x_regs[p]);
        let _ = writeln!(out, "        cvt.f32.f16 %f_q, %h_l3hi;");
        let _ = writeln!(out, "        fma.rn.f32 %f_dot, %f_q, {}, %f_dot;", x_regs[p + 4]);
    }
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "    fma.rn.f32 {acc_reg}, %f_dot, {sc_reg}, {acc_reg};");
}

/// Reusable PTX body snippet: unpack 1 `u32` (8 x unsigned q4_k nibbles in `w_reg`),
/// compute `sum_j (q_j * sc - mn) * x_j` and accumulate into `acc_reg`.
/// Uses `%f_q`, `%f_dot`, `%f_xs`.
fn emit_q4k_u32_dot8(
    out: &mut String,
    w_reg: &str,
    sc_reg: &str,
    mn_reg: &str,
    acc_reg: &str,
    x_regs: [&str; 8],
) {
    // Marlin-style `lop3.b32` (LUT 0xEA) + FP16 magic-bias `0x64006400` -> `sub.f16x2 0x64006400`.
    // Each masked word holds unsigned (nibble_p, nibble_{p+4}) in [0..15] across its two `.f16` halves.
    let _ = writeln!(out, "    mov.f32 %f_dot, 0f00000000;");
    let _ = writeln!(out, "    add.f32 %f_xs, {}, {};", x_regs[0], x_regs[1]);
    let _ = writeln!(out, "    add.f32 %f_q, {}, {}; add.f32 %f_xs, %f_xs, %f_q;", x_regs[2], x_regs[3]);
    let _ = writeln!(out, "    add.f32 %f_q, {}, {}; add.f32 %f_xs, %f_xs, %f_q;", x_regs[4], x_regs[5]);
    let _ = writeln!(out, "    add.f32 %f_q, {}, {}; add.f32 %f_xs, %f_xs, %f_q;", x_regs[6], x_regs[7]);
    let _ = writeln!(out, "    {{");
    let _ = writeln!(out, "        .reg .b32 %r_l3m, %r_l3s, %r_l3d;");
    let _ = writeln!(out, "        .reg .f16 %h_l3lo, %h_l3hi;");
    let _ = writeln!(out, "        mov.b32 %r_l3m, 0x64006400;");
    for p in 0..4 {
        let shift = p * 4;
        if shift == 0 {
            let _ = writeln!(out, "        mov.b32 %r_l3s, {w_reg};");
        } else {
            let _ = writeln!(out, "        shr.u32 %r_l3s, {w_reg}, {shift};");
        }
        let _ = writeln!(out, "        lop3.b32 %r_l3d, %r_l3s, 0x000F000F, %r_l3m, 0xEA;");
        let _ = writeln!(out, "        sub.f16x2 %r_l3d, %r_l3d, %r_l3m;");
        let _ = writeln!(out, "        mov.b32 {{%h_l3lo, %h_l3hi}}, %r_l3d;");
        let _ = writeln!(out, "        cvt.f32.f16 %f_q, %h_l3lo;");
        let _ = writeln!(out, "        fma.rn.f32 %f_dot, %f_q, {}, %f_dot;", x_regs[p]);
        let _ = writeln!(out, "        cvt.f32.f16 %f_q, %h_l3hi;");
        let _ = writeln!(out, "        fma.rn.f32 %f_dot, %f_q, {}, %f_dot;", x_regs[p + 4]);
    }
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "    fma.rn.f32 {acc_reg}, %f_dot, {sc_reg}, {acc_reg};");
    let _ = writeln!(out, "    neg.f32 %f_xs, %f_xs;");
    let _ = writeln!(out, "    fma.rn.f32 {acc_reg}, %f_xs, {mn_reg}, {acc_reg};");
}

/// Unpacks 8 4-bit weights from `w_reg` into `%fw0..%fw7`, pre-dequantized with `sc_reg`
/// (and optional `mn_reg` for asymmetric Q4_K; if `None`, subtracts 8.0 for signed Q4_0).
fn emit_q4_unpack8_scaled(
    out: &mut String,
    w_reg: &str,
    sc_reg: &str,
    mn_reg: Option<&str>,
) {
    for idx in 0..8 {
        let bit_off = idx * 4;
        let _ = writeln!(out, "    bfe.u32 %r_n, {w_reg}, {bit_off}, 4;");
        if let Some(mn) = mn_reg {
            let _ = writeln!(out, "    cvt.rn.f32.u32 %fw{idx}, %r_n;");
            let _ = writeln!(out, "    mul.f32 %fw{idx}, %fw{idx}, {sc_reg};");
            let _ = writeln!(out, "    sub.f32 %fw{idx}, %fw{idx}, {mn};");
        } else {
            let _ = writeln!(out, "    cvt.rn.f32.s32 %fw{idx}, %r_n;");
            let _ = writeln!(out, "    sub.f32 %fw{idx}, %fw{idx}, 0f41000000;");
            let _ = writeln!(out, "    mul.f32 %fw{idx}, %fw{idx}, {sc_reg};");
        }
    }
}

/// Emits Marlin-style `lop3.b32` + `sub.f16x2` PTX to unpack 8 x 4-bit nibbles
/// from `w_reg` into 4 `.f16x2` register pairs (`dst_regs[0..4]`).
///
/// Uses `lop3.b32` with LUT `0xEA` (`(a & b) | c`) to blend masked nibbles
/// (`0x000F000F`) with the FP16 magic-bias `0x64006400` (`1024.0` in each half),
/// then subtracts `bias_reg` via `sub.f16x2` (`0x64006400` for unsigned `[0..15]`,
/// or `0x64086408` for signed `[-8..7]`).
///
/// Kept `#[allow(dead_code)]` until live `sm_89` hardware tests validate
/// bit-exact parity against the existing `bfe.u32` emitter.
#[allow(dead_code)]
fn emit_ptx_lop3_unpack_w4_f16x2(
    out: &mut String,
    w_reg: &str,
    tmp_reg: &str,
    magic_reg: &str,
    bias_reg: &str,
    dst_regs: [&str; 4],
) {
    let _ = writeln!(out, "    mov.b32 {magic_reg}, 0x64006400;");
    for (pair_idx, dst) in dst_regs.iter().enumerate() {
        let src = if pair_idx == 0 {
            w_reg
        } else {
            let shift = pair_idx * 4;
            let _ = writeln!(out, "    shr.u32 {tmp_reg}, {w_reg}, {shift};");
            tmp_reg
        };
        let _ = writeln!(
            out,
            "    lop3.b32 {dst}, {src}, 0x000F000F, {magic_reg}, 0xEA;"
        );
        let _ = writeln!(out, "    sub.f16x2 {dst}, {dst}, {bias_reg};");
    }
}

/// Accumulates `%fw0..%fw7` against up to 4 rows of `x` (`x_bases[0..4] + off_reg`) into `accs[0..4]`.
/// Uses `%rd_xt`, `%f1..%f8`.
fn emit_t4_accum8(
    out: &mut String,
    x_bases: [&str; 4],
    off_reg: &str,
    preds: [&str; 3],
    accs: [&str; 4],
    tag: &str,
) {
    for row in 0..4 {
        if row > 0 {
            let _ = writeln!(out, "    @!{} bra L_{tag}_SKIP{row};", preds[row - 1]);
        }
        let _ = writeln!(
            out,
            "    add.u64 %rd_xt, {}, {off_reg};\n\
             \x20   ld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd_xt];\n\
             \x20   ld.global.v4.f32 {{%f5, %f6, %f7, %f8}}, [%rd_xt+16];",
            x_bases[row]
        );
        for j in 0..8 {
            let _ = writeln!(out, "    fma.rn.f32 {}, %fw{j}, %f{}, {};", accs[row], j + 1, accs[row]);
        }
        if row > 0 {
            let _ = writeln!(out, "L_{tag}_SKIP{row}:");
        }
    }
}

/// Emits warp butterfly reduction for one f32 register `reg` using scratch `%f9`.
fn emit_warp_shfl_sum(out: &mut String, reg: &str) {
    for delta in [16, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f9, {reg}, {delta}, 31, 0xffffffff; add.f32 {reg}, {reg}, %f9;"
        );
    }
}

/// Emits 128-thread vectorized PTX 8.0 (`sm_80`) 4-bit `q4_0` dequant GEMV (`ld.global.u32` +
/// `bfe.u32` + `ld.global.v4.f32` + 4-warp shared-mem reduction).
fn emit_ptx_q4_0_gemv(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_w,\n\
         \x20   .param .u64 p_s,\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_m,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_wcols,\n\
         \x20   .param .u64 p_scols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem[4];\n\
         \x20   .reg .pred %p<5>;\n\
         \x20   .reg .b16 %h<2>;\n\
         \x20   .reg .b32 %r<8>, %r_w, %r_n;\n\
         \x20   .reg .b64 %rd<18>;\n\
         \x20   .reg .f32 %f<16>, %f_dot, %f_q, %f_sc, %f_acc;\n\
         \x20   ld.param.u64 %rd1, [p_w];\n\
         \x20   ld.param.u64 %rd2, [p_s];\n\
         \x20   ld.param.u64 %rd3, [p_x];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u64 %rd5, [p_m];\n\
         \x20   ld.param.u64 %rd6, [p_k];\n\
         \x20   ld.param.u64 %rd7, [p_wcols];\n\
         \x20   ld.param.u64 %rd8, [p_scols];\n\
         \x20   mov.u32 %r1, %ctaid.x;\n\
         \x20   cvt.u64.u32 %rd9, %r1;\n\
         \x20   setp.ge.u64 %p1, %rd9, %rd5;\n\
         \x20   @%p1 bra L_Q4_DONE;\n\
         \x20   mul.lo.u64 %rd10, %rd9, %rd7; add.u64 %rd1, %rd1, %rd10;\n\
         \x20   mul.lo.u64 %rd10, %rd9, %rd8; shl.b64 %rd10, %rd10, 1; add.u64 %rd2, %rd2, %rd10;\n\
         \x20   shr.u64 %rd11, %rd6, 3;\n\
         \x20   mov.u32 %r2, %tid.x;\n\
         \x20   cvt.u64.u32 %rd12, %r2;\n\
         \x20   mov.f32 %f_acc, 0f00000000;\n\
         L_Q4_LOOP:\n\
         \x20   setp.ge.u64 %p2, %rd12, %rd11;\n\
         \x20   @%p2 bra L_Q4_RED;\n\
         \x20   shl.b64 %rd13, %rd12, 2; add.u64 %rd13, %rd1, %rd13;\n\
         \x20   ld.global.u32 %r_w, [%rd13];\n\
         \x20   shr.u64 %rd14, %rd12, 2; shl.b64 %rd14, %rd14, 1; add.u64 %rd14, %rd2, %rd14;\n\
         \x20   ld.global.b16 %h1, [%rd14];\n\
         \x20   cvt.f32.f16 %f_sc, %h1;\n\
         \x20   shl.b64 %rd15, %rd12, 5; add.u64 %rd15, %rd3, %rd15;\n\
         \x20   ld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd15];\n\
         \x20   ld.global.v4.f32 {{%f5, %f6, %f7, %f8}}, [%rd15+16];"
    );
    emit_q4_u32_dot8(
        out,
        "%r_w",
        "%f_sc",
        "%f_acc",
        ["%f1", "%f2", "%f3", "%f4", "%f5", "%f6", "%f7", "%f8"],
    );
    let _ = writeln!(
        out,
        "    add.u64 %rd12, %rd12, 128;\n\
         \x20   bra L_Q4_LOOP;\n\
         L_Q4_RED:\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_acc, 16, 31, 0xffffffff; add.f32 %f_acc, %f_acc, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_acc, 8,  31, 0xffffffff; add.f32 %f_acc, %f_acc, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_acc, 4,  31, 0xffffffff; add.f32 %f_acc, %f_acc, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_acc, 2,  31, 0xffffffff; add.f32 %f_acc, %f_acc, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_acc, 1,  31, 0xffffffff; add.f32 %f_acc, %f_acc, %f9;\n\
         \x20   and.b32 %r3, %r2, 31;\n\
         \x20   setp.ne.u32 %p3, %r3, 0;\n\
         \x20   @%p3 bra L_Q4_SYNC;\n\
         \x20   shr.u32 %r4, %r2, 5;\n\
         \x20   cvt.u64.u32 %rd16, %r4; shl.b64 %rd16, %rd16, 2;\n\
         \x20   mov.u64 %rd17, smem; add.u64 %rd17, %rd17, %rd16;\n\
         \x20   st.shared.f32 [%rd17], %f_acc;\n\
         L_Q4_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p4, %r2, 0;\n\
         \x20   @%p4 bra L_Q4_DONE;\n\
         \x20   ld.shared.f32 %f10, [smem];\n\
         \x20   ld.shared.f32 %f11, [smem+4];\n\
         \x20   ld.shared.f32 %f12, [smem+8];\n\
         \x20   ld.shared.f32 %f13, [smem+12];\n\
         \x20   add.f32 %f10, %f10, %f11;\n\
         \x20   add.f32 %f12, %f12, %f13;\n\
         \x20   add.f32 %f_acc, %f10, %f12;\n\
         \x20   shl.b64 %rd13, %rd9, 2; add.u64 %rd13, %rd4, %rd13;\n\
         \x20   st.global.f32 [%rd13], %f_acc;\n\
         L_Q4_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits 128-thread 4-row weight-reusing vectorized PTX 8.0 (`sm_80`) multi-token `q4_0` GEMM.
/// `grid = (m, (t + 3) / 4, 1), block = (128, 1, 1)` — reads 4-bit weights ONCE for up to 4 tokens!
fn emit_ptx_q4_0_gemm(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_w,\n\
         \x20   .param .u64 p_s,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_t,\n\
         \x20   .param .u64 p_m,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_wcols,\n\
         \x20   .param .u64 p_scols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem[16];\n\
         \x20   .reg .pred %p<10>;\n\
         \x20   .reg .b16 %h<2>;\n\
         \x20   .reg .b32 %r<8>, %r_w, %r_n;\n\
         \x20   .reg .b64 %rd<26>, %rd_x<4>, %rd_xt;\n\
         \x20   .reg .f32 %f<16>, %fw<8>, %f_sc, %fa<4>;\n\
         \x20   ld.param.u64 %rd1, [p_x];\n\
         \x20   ld.param.u64 %rd2, [p_w];\n\
         \x20   ld.param.u64 %rd3, [p_s];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u64 %rd5, [p_t];\n\
         \x20   ld.param.u64 %rd6, [p_m];\n\
         \x20   ld.param.u64 %rd7, [p_k];\n\
         \x20   ld.param.u64 %rd8, [p_wcols];\n\
         \x20   ld.param.u64 %rd9, [p_scols];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd10, %r1;\n\
         \x20   mov.u32 %r5, %ctaid.y; cvt.u64.u32 %rd11, %r5; shl.b64 %rd11, %rd11, 2;\n\
         \x20   setp.ge.u64 %p1, %rd10, %rd6; @%p1 bra L_Q4M_DONE;\n\
         \x20   setp.ge.u64 %p5, %rd11, %rd5; @%p5 bra L_Q4M_DONE;\n\
         \x20   add.u64 %rd21, %rd11, 1; setp.lt.u64 %p6, %rd21, %rd5;\n\
         \x20   add.u64 %rd22, %rd11, 2; setp.lt.u64 %p7, %rd22, %rd5;\n\
         \x20   add.u64 %rd23, %rd11, 3; setp.lt.u64 %p8, %rd23, %rd5;\n\
         \x20   shl.b64 %rd24, %rd7, 2;\n\
         \x20   mul.lo.u64 %rd12, %rd11, %rd24; add.u64 %rd_x0, %rd1, %rd12;\n\
         \x20   add.u64 %rd_x1, %rd_x0, %rd24;\n\
         \x20   add.u64 %rd_x2, %rd_x1, %rd24;\n\
         \x20   add.u64 %rd_x3, %rd_x2, %rd24;\n\
         \x20   mul.lo.u64 %rd12, %rd10, %rd8; add.u64 %rd2, %rd2, %rd12;\n\
         \x20   mul.lo.u64 %rd12, %rd10, %rd9; shl.b64 %rd12, %rd12, 1; add.u64 %rd3, %rd3, %rd12;\n\
         \x20   shr.u64 %rd13, %rd7, 3;\n\
         \x20   mov.u32 %r2, %tid.x; cvt.u64.u32 %rd14, %r2;\n\
         \x20   mov.f32 %fa0, 0f00000000; mov.f32 %fa1, 0f00000000;\n\
         \x20   mov.f32 %fa2, 0f00000000; mov.f32 %fa3, 0f00000000;\n\
         L_Q4M_LOOP:\n\
         \x20   setp.ge.u64 %p2, %rd14, %rd13;\n\
         \x20   @%p2 bra L_Q4M_RED;\n\
         \x20   shl.b64 %rd15, %rd14, 2; add.u64 %rd15, %rd2, %rd15;\n\
         \x20   ld.global.u32 %r_w, [%rd15];\n\
         \x20   shr.u64 %rd16, %rd14, 2; shl.b64 %rd16, %rd16, 1; add.u64 %rd16, %rd3, %rd16;\n\
         \x20   ld.global.b16 %h1, [%rd16];\n\
         \x20   cvt.f32.f16 %f_sc, %h1;\n\
         \x20   shl.b64 %rd17, %rd14, 5;"
    );
    emit_q4_unpack8_scaled(out, "%r_w", "%f_sc", None);
    emit_t4_accum8(
        out,
        ["%rd_x0", "%rd_x1", "%rd_x2", "%rd_x3"],
        "%rd17",
        ["%p6", "%p7", "%p8"],
        ["%fa0", "%fa1", "%fa2", "%fa3"],
        "Q4M",
    );
    let _ = writeln!(out, "    add.u64 %rd14, %rd14, 128;\n    bra L_Q4M_LOOP;\nL_Q4M_RED:");
    for a in ["%fa0", "%fa1", "%fa2", "%fa3"] {
        emit_warp_shfl_sum(out, a);
    }
    let _ = writeln!(
        out,
        "    and.b32 %r3, %r2, 31;\n\
         \x20   setp.ne.u32 %p3, %r3, 0;\n\
         \x20   @%p3 bra L_Q4M_SYNC;\n\
         \x20   shr.u32 %r4, %r2, 5;\n\
         \x20   cvt.u64.u32 %rd18, %r4; shl.b64 %rd18, %rd18, 2;\n\
         \x20   mov.u64 %rd19, smem; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   st.shared.f32 [%rd19], %fa0;\n\
         \x20   st.shared.f32 [%rd19+16], %fa1;\n\
         \x20   st.shared.f32 [%rd19+32], %fa2;\n\
         \x20   st.shared.f32 [%rd19+48], %fa3;\n\
         L_Q4M_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p4, %r2, 0;\n\
         \x20   @%p4 bra L_Q4M_DONE;\n\
         \x20   shl.b64 %rd25, %rd6, 2;\n\
         \x20   mul.lo.u64 %rd20, %rd11, %rd6; add.u64 %rd20, %rd20, %rd10;\n\
         \x20   shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd4, %rd20;\n\
         \x20   ld.shared.f32 %f10, [smem]; ld.shared.f32 %f11, [smem+4]; ld.shared.f32 %f12, [smem+8]; ld.shared.f32 %f13, [smem+12];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %fa0, %f10, %f12; st.global.f32 [%rd20], %fa0;\n\
         \x20   @!%p6 bra L_Q4M_DONE;\n\
         \x20   add.u64 %rd20, %rd20, %rd25;\n\
         \x20   ld.shared.f32 %f10, [smem+16]; ld.shared.f32 %f11, [smem+20]; ld.shared.f32 %f12, [smem+24]; ld.shared.f32 %f13, [smem+28];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %fa1, %f10, %f12; st.global.f32 [%rd20], %fa1;\n\
         \x20   @!%p7 bra L_Q4M_DONE;\n\
         \x20   add.u64 %rd20, %rd20, %rd25;\n\
         \x20   ld.shared.f32 %f10, [smem+32]; ld.shared.f32 %f11, [smem+36]; ld.shared.f32 %f12, [smem+40]; ld.shared.f32 %f13, [smem+44];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %fa2, %f10, %f12; st.global.f32 [%rd20], %fa2;\n\
         \x20   @!%p8 bra L_Q4M_DONE;\n\
         \x20   add.u64 %rd20, %rd20, %rd25;\n\
         \x20   ld.shared.f32 %f10, [smem+48]; ld.shared.f32 %f11, [smem+52]; ld.shared.f32 %f12, [smem+56]; ld.shared.f32 %f13, [smem+60];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %fa3, %f10, %f12; st.global.f32 [%rd20], %fa3;\n\
         L_Q4M_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits 128-thread vectorized PTX 8.0 (`sm_80`) fused Gate + Up + SwiGLU decode GEMV.
fn emit_ptx_q4_0_gate_up_swiglu_gemv(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_wg,\n\
         \x20   .param .u64 p_sg,\n\
         \x20   .param .u64 p_wu,\n\
         \x20   .param .u64 p_su,\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_m,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_wcols,\n\
         \x20   .param .u64 p_scols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem[8];\n\
         \x20   .reg .pred %p<5>;\n\
         \x20   .reg .b16 %h<3>;\n\
         \x20   .reg .b32 %r<8>, %r_wg, %r_wu, %r_n;\n\
         \x20   .reg .b64 %rd<22>;\n\
         \x20   .reg .f32 %f<18>, %f_dot, %f_q, %f_scg, %f_scu, %f_ag, %f_au;\n\
         \x20   ld.param.u64 %rd1, [p_wg];\n\
         \x20   ld.param.u64 %rd2, [p_sg];\n\
         \x20   ld.param.u64 %rd3, [p_wu];\n\
         \x20   ld.param.u64 %rd4, [p_su];\n\
         \x20   ld.param.u64 %rd5, [p_x];\n\
         \x20   ld.param.u64 %rd6, [p_out];\n\
         \x20   ld.param.u64 %rd7, [p_m];\n\
         \x20   ld.param.u64 %rd8, [p_k];\n\
         \x20   ld.param.u64 %rd9, [p_wcols];\n\
         \x20   ld.param.u64 %rd10, [p_scols];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd11, %r1;\n\
         \x20   setp.ge.u64 %p1, %rd11, %rd7; @%p1 bra L_GU_DONE;\n\
         \x20   mul.lo.u64 %rd12, %rd11, %rd9; add.u64 %rd1, %rd1, %rd12; add.u64 %rd3, %rd3, %rd12;\n\
         \x20   mul.lo.u64 %rd12, %rd11, %rd10; shl.b64 %rd12, %rd12, 1; add.u64 %rd2, %rd2, %rd12; add.u64 %rd4, %rd4, %rd12;\n\
         \x20   shr.u64 %rd13, %rd8, 3;\n\
         \x20   mov.u32 %r2, %tid.x; cvt.u64.u32 %rd14, %r2;\n\
         \x20   mov.f32 %f_ag, 0f00000000;\n\
         \x20   mov.f32 %f_au, 0f00000000;\n\
         L_GU_LOOP:\n\
         \x20   setp.ge.u64 %p2, %rd14, %rd13;\n\
         \x20   @%p2 bra L_GU_RED;\n\
         \x20   shl.b64 %rd15, %rd14, 2;\n\
         \x20   add.u64 %rd16, %rd1, %rd15; ld.global.u32 %r_wg, [%rd16];\n\
         \x20   add.u64 %rd16, %rd3, %rd15; ld.global.u32 %r_wu, [%rd16];\n\
         \x20   shr.u64 %rd17, %rd14, 2; shl.b64 %rd17, %rd17, 1;\n\
         \x20   add.u64 %rd18, %rd2, %rd17; ld.global.b16 %h1, [%rd18]; cvt.f32.f16 %f_scg, %h1;\n\
         \x20   add.u64 %rd18, %rd4, %rd17; ld.global.b16 %h2, [%rd18]; cvt.f32.f16 %f_scu, %h2;\n\
         \x20   shl.b64 %rd19, %rd14, 5; add.u64 %rd19, %rd5, %rd19;\n\
         \x20   ld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd19];\n\
         \x20   ld.global.v4.f32 {{%f5, %f6, %f7, %f8}}, [%rd19+16];"
    );
    emit_q4_u32_dot8(
        out,
        "%r_wg",
        "%f_scg",
        "%f_ag",
        ["%f1", "%f2", "%f3", "%f4", "%f5", "%f6", "%f7", "%f8"],
    );
    emit_q4_u32_dot8(
        out,
        "%r_wu",
        "%f_scu",
        "%f_au",
        ["%f1", "%f2", "%f3", "%f4", "%f5", "%f6", "%f7", "%f8"],
    );
    let _ = writeln!(
        out,
        "    add.u64 %rd14, %rd14, 128;\n\
         \x20   bra L_GU_LOOP;\n\
         L_GU_RED:\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_ag, 16, 31, 0xffffffff; add.f32 %f_ag, %f_ag, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_ag, 8,  31, 0xffffffff; add.f32 %f_ag, %f_ag, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_ag, 4,  31, 0xffffffff; add.f32 %f_ag, %f_ag, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_ag, 2,  31, 0xffffffff; add.f32 %f_ag, %f_ag, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_ag, 1,  31, 0xffffffff; add.f32 %f_ag, %f_ag, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_au, 16, 31, 0xffffffff; add.f32 %f_au, %f_au, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_au, 8,  31, 0xffffffff; add.f32 %f_au, %f_au, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_au, 4,  31, 0xffffffff; add.f32 %f_au, %f_au, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_au, 2,  31, 0xffffffff; add.f32 %f_au, %f_au, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_au, 1,  31, 0xffffffff; add.f32 %f_au, %f_au, %f9;\n\
         \x20   and.b32 %r3, %r2, 31;\n\
         \x20   setp.ne.u32 %p3, %r3, 0;\n\
         \x20   @%p3 bra L_GU_SYNC;\n\
         \x20   shr.u32 %r4, %r2, 5;\n\
         \x20   cvt.u64.u32 %rd20, %r4; shl.b64 %rd20, %rd20, 2;\n\
         \x20   mov.u64 %rd21, smem; add.u64 %rd21, %rd21, %rd20;\n\
         \x20   st.shared.f32 [%rd21], %f_ag;\n\
         \x20   st.shared.f32 [%rd21+16], %f_au;\n\
         L_GU_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p4, %r2, 0;\n\
         \x20   @%p4 bra L_GU_DONE;\n\
         \x20   ld.shared.f32 %f10, [smem];   ld.shared.f32 %f11, [smem+4];\n\
         \x20   ld.shared.f32 %f12, [smem+8]; ld.shared.f32 %f13, [smem+12];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f_ag, %f10, %f12;\n\
         \x20   ld.shared.f32 %f10, [smem+16]; ld.shared.f32 %f11, [smem+20];\n\
         \x20   ld.shared.f32 %f12, [smem+24]; ld.shared.f32 %f13, [smem+28];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f_au, %f10, %f12;\n\
         \x20   neg.f32 %f14, %f_ag;\n\
         \x20   mul.f32 %f14, %f14, 0f3FB8AA3B;\n\
         \x20   ex2.approx.f32 %f14, %f14;\n\
         \x20   add.f32 %f14, %f14, 0f3F800000;\n\
         \x20   div.rn.f32 %f15, %f_ag, %f14;\n\
         \x20   mul.f32 %f16, %f15, %f_au;\n\
         \x20   shl.b64 %rd20, %rd11, 2; add.u64 %rd20, %rd6, %rd20;\n\
         \x20   st.global.f32 [%rd20], %f16;\n\
         L_GU_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits 128-thread vectorized PTX 8.0 (`sm_80`) fused Q + K + V decode GEMV.
fn emit_ptx_q4_0_qkv_gemv(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_wq,\n\
         \x20   .param .u64 p_sq,\n\
         \x20   .param .u64 p_wk,\n\
         \x20   .param .u64 p_sk,\n\
         \x20   .param .u64 p_wv,\n\
         \x20   .param .u64 p_sv,\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_qo,\n\
         \x20   .param .u64 p_ko,\n\
         \x20   .param .u64 p_vo,\n\
         \x20   .param .u64 p_mq,\n\
         \x20   .param .u64 p_mkv,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_wcols,\n\
         \x20   .param .u64 p_scols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem[12];\n\
         \x20   .reg .pred %p<7>;\n\
         \x20   .reg .b16 %h<4>;\n\
         \x20   .reg .b32 %r<8>, %r_wq, %r_wk, %r_wv, %r_n;\n\
         \x20   .reg .b64 %rd<28>;\n\
         \x20   .reg .f32 %f<16>, %f_dot, %f_q, %f_scq, %f_sck, %f_scv, %f_aq, %f_ak, %f_av;\n\
         \x20   ld.param.u64 %rd1, [p_wq];\n\
         \x20   ld.param.u64 %rd2, [p_sq];\n\
         \x20   ld.param.u64 %rd3, [p_wk];\n\
         \x20   ld.param.u64 %rd4, [p_sk];\n\
         \x20   ld.param.u64 %rd5, [p_wv];\n\
         \x20   ld.param.u64 %rd6, [p_sv];\n\
         \x20   ld.param.u64 %rd7, [p_x];\n\
         \x20   ld.param.u64 %rd8, [p_qo];\n\
         \x20   ld.param.u64 %rd9, [p_ko];\n\
         \x20   ld.param.u64 %rd10, [p_vo];\n\
         \x20   ld.param.u64 %rd11, [p_mq];\n\
         \x20   ld.param.u64 %rd12, [p_mkv];\n\
         \x20   ld.param.u64 %rd13, [p_k];\n\
         \x20   ld.param.u64 %rd14, [p_wcols];\n\
         \x20   ld.param.u64 %rd15, [p_scols];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd16, %r1;\n\
         \x20   setp.ge.u64 %p1, %rd16, %rd11; @%p1 bra L_QKV_DONE;\n\
         \x20   setp.lt.u64 %p6, %rd16, %rd12;\n\
         \x20   mul.lo.u64 %rd17, %rd16, %rd14;\n\
         \x20   add.u64 %rd1, %rd1, %rd17; add.u64 %rd3, %rd3, %rd17; add.u64 %rd5, %rd5, %rd17;\n\
         \x20   mul.lo.u64 %rd17, %rd16, %rd15; shl.b64 %rd17, %rd17, 1;\n\
         \x20   add.u64 %rd2, %rd2, %rd17; add.u64 %rd4, %rd4, %rd17; add.u64 %rd6, %rd6, %rd17;\n\
         \x20   shr.u64 %rd18, %rd13, 3;\n\
         \x20   mov.u32 %r2, %tid.x; cvt.u64.u32 %rd19, %r2;\n\
         \x20   mov.f32 %f_aq, 0f00000000;\n\
         \x20   mov.f32 %f_ak, 0f00000000;\n\
         \x20   mov.f32 %f_av, 0f00000000;\n\
         L_QKV_LOOP:\n\
         \x20   setp.ge.u64 %p2, %rd19, %rd18;\n\
         \x20   @%p2 bra L_QKV_RED;\n\
         \x20   shl.b64 %rd20, %rd19, 2;\n\
         \x20   add.u64 %rd21, %rd1, %rd20; ld.global.u32 %r_wq, [%rd21];\n\
         \x20   shr.u64 %rd22, %rd19, 2; shl.b64 %rd22, %rd22, 1;\n\
         \x20   add.u64 %rd23, %rd2, %rd22; ld.global.b16 %h1, [%rd23]; cvt.f32.f16 %f_scq, %h1;\n\
         \x20   shl.b64 %rd24, %rd19, 5; add.u64 %rd24, %rd7, %rd24;\n\
         \x20   ld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd24];\n\
         \x20   ld.global.v4.f32 {{%f5, %f6, %f7, %f8}}, [%rd24+16];"
    );
    emit_q4_u32_dot8(
        out,
        "%r_wq",
        "%f_scq",
        "%f_aq",
        ["%f1", "%f2", "%f3", "%f4", "%f5", "%f6", "%f7", "%f8"],
    );
    let _ = writeln!(
        out,
        "    @!%p6 bra L_QKV_NEXT;\n\
         \x20   add.u64 %rd21, %rd3, %rd20; ld.global.u32 %r_wk, [%rd21];\n\
         \x20   add.u64 %rd21, %rd5, %rd20; ld.global.u32 %r_wv, [%rd21];\n\
         \x20   add.u64 %rd23, %rd4, %rd22; ld.global.b16 %h2, [%rd23]; cvt.f32.f16 %f_sck, %h2;\n\
         \x20   add.u64 %rd23, %rd6, %rd22; ld.global.b16 %h3, [%rd23]; cvt.f32.f16 %f_scv, %h3;"
    );
    emit_q4_u32_dot8(
        out,
        "%r_wk",
        "%f_sck",
        "%f_ak",
        ["%f1", "%f2", "%f3", "%f4", "%f5", "%f6", "%f7", "%f8"],
    );
    emit_q4_u32_dot8(
        out,
        "%r_wv",
        "%f_scv",
        "%f_av",
        ["%f1", "%f2", "%f3", "%f4", "%f5", "%f6", "%f7", "%f8"],
    );
    let _ = writeln!(
        out,
        "L_QKV_NEXT:\n\
         \x20   add.u64 %rd19, %rd19, 128;\n\
         \x20   bra L_QKV_LOOP;\n\
         L_QKV_RED:\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_aq, 16, 31, 0xffffffff; add.f32 %f_aq, %f_aq, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_aq, 8,  31, 0xffffffff; add.f32 %f_aq, %f_aq, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_aq, 4,  31, 0xffffffff; add.f32 %f_aq, %f_aq, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_aq, 2,  31, 0xffffffff; add.f32 %f_aq, %f_aq, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_aq, 1,  31, 0xffffffff; add.f32 %f_aq, %f_aq, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_ak, 16, 31, 0xffffffff; add.f32 %f_ak, %f_ak, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_ak, 8,  31, 0xffffffff; add.f32 %f_ak, %f_ak, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_ak, 4,  31, 0xffffffff; add.f32 %f_ak, %f_ak, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_ak, 2,  31, 0xffffffff; add.f32 %f_ak, %f_ak, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_ak, 1,  31, 0xffffffff; add.f32 %f_ak, %f_ak, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_av, 16, 31, 0xffffffff; add.f32 %f_av, %f_av, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_av, 8,  31, 0xffffffff; add.f32 %f_av, %f_av, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_av, 4,  31, 0xffffffff; add.f32 %f_av, %f_av, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_av, 2,  31, 0xffffffff; add.f32 %f_av, %f_av, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_av, 1,  31, 0xffffffff; add.f32 %f_av, %f_av, %f9;\n\
         \x20   and.b32 %r3, %r2, 31;\n\
         \x20   setp.ne.u32 %p3, %r3, 0;\n\
         \x20   @%p3 bra L_QKV_SYNC;\n\
         \x20   shr.u32 %r4, %r2, 5;\n\
         \x20   cvt.u64.u32 %rd25, %r4; shl.b64 %rd25, %rd25, 2;\n\
         \x20   mov.u64 %rd26, smem; add.u64 %rd26, %rd26, %rd25;\n\
         \x20   st.shared.f32 [%rd26], %f_aq;\n\
         \x20   st.shared.f32 [%rd26+16], %f_ak;\n\
         \x20   st.shared.f32 [%rd26+32], %f_av;\n\
         L_QKV_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p4, %r2, 0;\n\
         \x20   @%p4 bra L_QKV_DONE;\n\
         \x20   ld.shared.f32 %f10, [smem];   ld.shared.f32 %f11, [smem+4];\n\
         \x20   ld.shared.f32 %f12, [smem+8]; ld.shared.f32 %f13, [smem+12];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f_aq, %f10, %f12;\n\
         \x20   shl.b64 %rd27, %rd16, 2; add.u64 %rd25, %rd8, %rd27; st.global.f32 [%rd25], %f_aq;\n\
         \x20   @!%p6 bra L_QKV_DONE;\n\
         \x20   ld.shared.f32 %f10, [smem+16]; ld.shared.f32 %f11, [smem+20];\n\
         \x20   ld.shared.f32 %f12, [smem+24]; ld.shared.f32 %f13, [smem+28];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f_ak, %f10, %f12;\n\
         \x20   add.u64 %rd25, %rd9, %rd27; st.global.f32 [%rd25], %f_ak;\n\
         \x20   ld.shared.f32 %f10, [smem+32]; ld.shared.f32 %f11, [smem+36];\n\
         \x20   ld.shared.f32 %f12, [smem+40]; ld.shared.f32 %f13, [smem+44];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f_av, %f10, %f12;\n\
         \x20   add.u64 %rd25, %rd10, %rd27; st.global.f32 [%rd25], %f_av;\n\
         L_QKV_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits 128-thread vectorized PTX 8.0 (`sm_80`) 8-bit `q8_0` GEMV (`ld.global.u32` + `bfe.s32` + `v4.f32`).
fn emit_ptx_q8_0_gemv(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_w,\n\
         \x20   .param .u64 p_s,\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_m,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_scols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem[4];\n\
         \x20   .reg .pred %p<5>;\n\
         \x20   .reg .b16 %h<2>;\n\
         \x20   .reg .b32 %r<10>, %r_w;\n\
         \x20   .reg .b64 %rd<18>;\n\
         \x20   .reg .f32 %f<16>, %f_sc, %f_acc, %f_dot;\n\
         \x20   ld.param.u64 %rd1, [p_w];\n\
         \x20   ld.param.u64 %rd2, [p_s];\n\
         \x20   ld.param.u64 %rd3, [p_x];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u64 %rd5, [p_m];\n\
         \x20   ld.param.u64 %rd6, [p_k];\n\
         \x20   ld.param.u64 %rd7, [p_scols];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd8, %r1;\n\
         \x20   setp.ge.u64 %p1, %rd8, %rd5; @%p1 bra L_Q8_DONE;\n\
         \x20   mul.lo.u64 %rd9, %rd8, %rd6; add.u64 %rd1, %rd1, %rd9;\n\
         \x20   mul.lo.u64 %rd9, %rd8, %rd7; shl.b64 %rd9, %rd9, 1; add.u64 %rd2, %rd2, %rd9;\n\
         \x20   shr.u64 %rd10, %rd6, 2;\n\
         \x20   mov.u32 %r2, %tid.x; cvt.u64.u32 %rd11, %r2;\n\
         \x20   mov.f32 %f_acc, 0f00000000;\n\
         L_Q8_LOOP:\n\
         \x20   setp.ge.u64 %p2, %rd11, %rd10;\n\
         \x20   @%p2 bra L_Q8_RED;\n\
         \x20   shl.b64 %rd12, %rd11, 2; add.u64 %rd12, %rd1, %rd12;\n\
         \x20   ld.global.u32 %r_w, [%rd12];\n\
         \x20   shr.u64 %rd13, %rd11, 3; shl.b64 %rd13, %rd13, 1; add.u64 %rd13, %rd2, %rd13;\n\
         \x20   ld.global.b16 %h1, [%rd13]; cvt.f32.f16 %f_sc, %h1;\n\
         \x20   shl.b64 %rd14, %rd11, 4; add.u64 %rd14, %rd3, %rd14;\n\
         \x20   ld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd14];\n\
         \x20   bfe.s32 %r5, %r_w, 0,  8; cvt.rn.f32.s32 %f5, %r5;\n\
         \x20   bfe.s32 %r6, %r_w, 8,  8; cvt.rn.f32.s32 %f6, %r6;\n\
         \x20   bfe.s32 %r7, %r_w, 16, 8; cvt.rn.f32.s32 %f7, %r7;\n\
         \x20   bfe.s32 %r8, %r_w, 24, 8; cvt.rn.f32.s32 %f8, %r8;\n\
         \x20   mul.f32 %f_dot, %f5, %f1;\n\
         \x20   fma.rn.f32 %f_dot, %f6, %f2, %f_dot;\n\
         \x20   fma.rn.f32 %f_dot, %f7, %f3, %f_dot;\n\
         \x20   fma.rn.f32 %f_dot, %f8, %f4, %f_dot;\n\
         \x20   fma.rn.f32 %f_acc, %f_dot, %f_sc, %f_acc;\n\
         \x20   add.u64 %rd11, %rd11, 128;\n\
         \x20   bra L_Q8_LOOP;\n\
         L_Q8_RED:\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_acc, 16, 31, 0xffffffff; add.f32 %f_acc, %f_acc, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_acc, 8,  31, 0xffffffff; add.f32 %f_acc, %f_acc, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_acc, 4,  31, 0xffffffff; add.f32 %f_acc, %f_acc, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_acc, 2,  31, 0xffffffff; add.f32 %f_acc, %f_acc, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_acc, 1,  31, 0xffffffff; add.f32 %f_acc, %f_acc, %f9;\n\
         \x20   and.b32 %r3, %r2, 31;\n\
         \x20   setp.ne.u32 %p3, %r3, 0;\n\
         \x20   @%p3 bra L_Q8_SYNC;\n\
         \x20   shr.u32 %r4, %r2, 5;\n\
         \x20   cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 2;\n\
         \x20   mov.u64 %rd16, smem; add.u64 %rd16, %rd16, %rd15;\n\
         \x20   st.shared.f32 [%rd16], %f_acc;\n\
         L_Q8_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p4, %r2, 0;\n\
         \x20   @%p4 bra L_Q8_DONE;\n\
         \x20   ld.shared.f32 %f10, [smem];   ld.shared.f32 %f11, [smem+4];\n\
         \x20   ld.shared.f32 %f12, [smem+8]; ld.shared.f32 %f13, [smem+12];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f_acc, %f10, %f12;\n\
         \x20   shl.b64 %rd17, %rd8, 2; add.u64 %rd17, %rd4, %rd17;\n\
         \x20   st.global.f32 [%rd17], %f_acc;\n\
         L_Q8_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits 128-thread PTX 8.0 (`sm_80`) bit-exact 6-bit `Q6_K` superblock GEMV.
fn emit_ptx_q6_k_gemv(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_wql,\n\
         \x20   .param .u64 p_wqh,\n\
         \x20   .param .u64 p_s,\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_m,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_qlc,\n\
         \x20   .param .u64 p_qhc,\n\
         \x20   .param .u64 p_scols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem[4];\n\
         \x20   .reg .pred %p<5>;\n\
         \x20   .reg .b16 %h<2>;\n\
         \x20   .reg .b32 %r<14>;\n\
         \x20   .reg .b64 %rd<22>;\n\
         \x20   .reg .f32 %f<16>, %f_acc;\n\
         \x20   ld.param.u64 %rd1, [p_wql];\n\
         \x20   ld.param.u64 %rd2, [p_wqh];\n\
         \x20   ld.param.u64 %rd3, [p_s];\n\
         \x20   ld.param.u64 %rd4, [p_x];\n\
         \x20   ld.param.u64 %rd5, [p_out];\n\
         \x20   ld.param.u64 %rd6, [p_m];\n\
         \x20   ld.param.u64 %rd7, [p_k];\n\
         \x20   ld.param.u64 %rd8, [p_qlc];\n\
         \x20   ld.param.u64 %rd9, [p_qhc];\n\
         \x20   ld.param.u64 %rd10, [p_scols];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd11, %r1;\n\
         \x20   setp.ge.u64 %p1, %rd11, %rd6; @%p1 bra L_Q6_DONE;\n\
         \x20   mul.lo.u64 %rd12, %rd11, %rd8; add.u64 %rd1, %rd1, %rd12;\n\
         \x20   mul.lo.u64 %rd12, %rd11, %rd9; add.u64 %rd2, %rd2, %rd12;\n\
         \x20   mul.lo.u64 %rd12, %rd11, %rd10; shl.b64 %rd12, %rd12, 1; add.u64 %rd3, %rd3, %rd12;\n\
         \x20   mov.u32 %r2, %tid.x; cvt.u64.u32 %rd13, %r2;\n\
         \x20   mov.f32 %f_acc, 0f00000000;\n\
         L_Q6_LOOP:\n\
         \x20   setp.ge.u64 %p2, %rd13, %rd7;\n\
         \x20   @%p2 bra L_Q6_RED;\n\
         \x20   shr.u64 %rd14, %rd13, 1; add.u64 %rd14, %rd1, %rd14; ld.global.u8 %r5, [%rd14];\n\
         \x20   shr.u64 %rd15, %rd13, 2; add.u64 %rd15, %rd2, %rd15; ld.global.u8 %r6, [%rd15];\n\
         \x20   cvt.u32.u64 %r7, %rd13;\n\
         \x20   and.b32 %r8, %r7, 1; shl.b32 %r8, %r8, 2;\n\
         \x20   shr.u32 %r9, %r5, %r8; and.b32 %r9, %r9, 15;\n\
         \x20   and.b32 %r10, %r7, 3; shl.b32 %r10, %r10, 1;\n\
         \x20   shr.u32 %r11, %r6, %r10; and.b32 %r11, %r11, 3;\n\
         \x20   shl.b32 %r11, %r11, 4; or.b32 %r12, %r9, %r11;\n\
         \x20   sub.s32 %r12, %r12, 32;\n\
         \x20   cvt.rn.f32.s32 %f1, %r12;\n\
         \x20   shr.u64 %rd16, %rd13, 4; shl.b64 %rd16, %rd16, 1; add.u64 %rd16, %rd3, %rd16;\n\
         \x20   ld.global.b16 %h1, [%rd16]; cvt.f32.f16 %f2, %h1;\n\
         \x20   shl.b64 %rd17, %rd13, 2; add.u64 %rd17, %rd4, %rd17; ld.global.f32 %f3, [%rd17];\n\
         \x20   mul.f32 %f4, %f1, %f2;\n\
         \x20   fma.rn.f32 %f_acc, %f4, %f3, %f_acc;\n\
         \x20   add.u64 %rd13, %rd13, 128;\n\
         \x20   bra L_Q6_LOOP;\n\
         L_Q6_RED:\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_acc, 16, 31, 0xffffffff; add.f32 %f_acc, %f_acc, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_acc, 8,  31, 0xffffffff; add.f32 %f_acc, %f_acc, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_acc, 4,  31, 0xffffffff; add.f32 %f_acc, %f_acc, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_acc, 2,  31, 0xffffffff; add.f32 %f_acc, %f_acc, %f9;\n\
         \x20   shfl.sync.bfly.b32 %f9, %f_acc, 1,  31, 0xffffffff; add.f32 %f_acc, %f_acc, %f9;\n\
         \x20   and.b32 %r3, %r2, 31;\n\
         \x20   setp.ne.u32 %p3, %r3, 0;\n\
         \x20   @%p3 bra L_Q6_SYNC;\n\
         \x20   shr.u32 %r4, %r2, 5;\n\
         \x20   cvt.u64.u32 %rd18, %r4; shl.b64 %rd18, %rd18, 2;\n\
         \x20   mov.u64 %rd19, smem; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   st.shared.f32 [%rd19], %f_acc;\n\
         L_Q6_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p4, %r2, 0;\n\
         \x20   @%p4 bra L_Q6_DONE;\n\
         \x20   ld.shared.f32 %f10, [smem];   ld.shared.f32 %f11, [smem+4];\n\
         \x20   ld.shared.f32 %f12, [smem+8]; ld.shared.f32 %f13, [smem+12];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f_acc, %f10, %f12;\n\
         \x20   shl.b64 %rd20, %rd11, 2; add.u64 %rd20, %rd5, %rd20;\n\
         \x20   st.global.f32 [%rd20], %f_acc;\n\
         L_Q6_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits PTX 8.0 (`sm_80`) 3D position-offset NeoX RoPE (`grid=(heads, seq_q, 1), block=(128,1,1)`).
fn emit_ptx_rope_3d_pos(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_q,\n\
         \x20   .param .u64 p_cos,\n\
         \x20   .param .u64 p_sin,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_past,\n\
         \x20   .param .u64 p_heads,\n\
         \x20   .param .u64 p_seq,\n\
         \x20   .param .u64 p_half_d\n\
         ) {{\n\
         \x20   .reg .pred %p<4>;\n\
         \x20   .reg .b32 %r<4>;\n\
         \x20   .reg .b64 %rd<20>;\n\
         \x20   .reg .f32 %f<10>;\n\
         \x20   ld.param.u64 %rd1, [p_q];\n\
         \x20   ld.param.u64 %rd2, [p_cos];\n\
         \x20   ld.param.u64 %rd3, [p_sin];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u64 %rd5, [p_past];\n\
         \x20   ld.param.u64 %rd6, [p_heads];\n\
         \x20   ld.param.u64 %rd7, [p_seq];\n\
         \x20   ld.param.u64 %rd8, [p_half_d];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd9, %r1;\n\
         \x20   mov.u32 %r2, %ctaid.y; cvt.u64.u32 %rd10, %r2;\n\
         \x20   setp.ge.u64 %p1, %rd9, %rd6; @%p1 bra L_RP_DONE;\n\
         \x20   setp.ge.u64 %p2, %rd10, %rd7; @%p2 bra L_RP_DONE;\n\
         \x20   shl.b64 %rd11, %rd8, 1;\n\
         \x20   mul.lo.u64 %rd12, %rd9, %rd7; add.u64 %rd12, %rd12, %rd10; mul.lo.u64 %rd12, %rd12, %rd11;\n\
         \x20   shl.b64 %rd12, %rd12, 2;\n\
         \x20   add.u64 %rd1, %rd1, %rd12;\n\
         \x20   add.u64 %rd4, %rd4, %rd12;\n\
         \x20   add.u64 %rd13, %rd5, %rd10; mul.lo.u64 %rd13, %rd13, %rd8; shl.b64 %rd13, %rd13, 2;\n\
         \x20   add.u64 %rd2, %rd2, %rd13;\n\
         \x20   add.u64 %rd3, %rd3, %rd13;\n\
         \x20   shl.b64 %rd14, %rd8, 2;\n\
         \x20   mov.u32 %r3, %tid.x; cvt.u64.u32 %rd15, %r3;\n\
         L_RP_LOOP:\n\
         \x20   setp.ge.u64 %p3, %rd15, %rd8; @%p3 bra L_RP_DONE;\n\
         \x20   shl.b64 %rd16, %rd15, 2;\n\
         \x20   add.u64 %rd17, %rd2, %rd16; ld.global.f32 %f1, [%rd17];\n\
         \x20   add.u64 %rd17, %rd3, %rd16; ld.global.f32 %f2, [%rd17];\n\
         \x20   add.u64 %rd17, %rd1, %rd16; ld.global.f32 %f3, [%rd17];\n\
         \x20   add.u64 %rd18, %rd17, %rd14; ld.global.f32 %f4, [%rd18];\n\
         \x20   mul.f32 %f5, %f3, %f1; mul.f32 %f6, %f4, %f2; sub.f32 %f7, %f5, %f6;\n\
         \x20   mul.f32 %f5, %f3, %f2; fma.rn.f32 %f8, %f4, %f1, %f5;\n\
         \x20   add.u64 %rd17, %rd4, %rd16; st.global.f32 [%rd17], %f7;\n\
         \x20   add.u64 %rd18, %rd17, %rd14; st.global.f32 [%rd18], %f8;\n\
         \x20   add.u64 %rd15, %rd15, 128;\n\
         \x20   bra L_RP_LOOP;\n\
         L_RP_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits PTX 8.0 (`sm_80`) 3D static KV-cache append (`grid=(heads, seq_q, 1), block=(128,1,1)`).
fn emit_ptx_kv_cache_append_3d(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_src,\n\
         \x20   .param .u64 p_cache,\n\
         \x20   .param .u64 p_past,\n\
         \x20   .param .u64 p_heads,\n\
         \x20   .param .u64 p_seq,\n\
         \x20   .param .u64 p_max_seq,\n\
         \x20   .param .u64 p_hd\n\
         ) {{\n\
         \x20   .reg .pred %p<4>;\n\
         \x20   .reg .b32 %r<4>;\n\
         \x20   .reg .b64 %rd<18>;\n\
         \x20   .reg .f32 %f<2>;\n\
         \x20   ld.param.u64 %rd1, [p_src];\n\
         \x20   ld.param.u64 %rd2, [p_cache];\n\
         \x20   ld.param.u64 %rd3, [p_past];\n\
         \x20   ld.param.u64 %rd4, [p_heads];\n\
         \x20   ld.param.u64 %rd5, [p_seq];\n\
         \x20   ld.param.u64 %rd6, [p_max_seq];\n\
         \x20   ld.param.u64 %rd7, [p_hd];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd8, %r1;\n\
         \x20   mov.u32 %r2, %ctaid.y; cvt.u64.u32 %rd9, %r2;\n\
         \x20   setp.ge.u64 %p1, %rd8, %rd4; @%p1 bra L_KV_DONE;\n\
         \x20   setp.ge.u64 %p2, %rd9, %rd5; @%p2 bra L_KV_DONE;\n\
         \x20   mul.lo.u64 %rd10, %rd8, %rd5; add.u64 %rd10, %rd10, %rd9; mul.lo.u64 %rd10, %rd10, %rd7;\n\
         \x20   shl.b64 %rd10, %rd10, 2; add.u64 %rd1, %rd1, %rd10;\n\
         \x20   mul.lo.u64 %rd11, %rd8, %rd6; add.u64 %rd12, %rd3, %rd9; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   mul.lo.u64 %rd11, %rd11, %rd7; shl.b64 %rd11, %rd11, 2; add.u64 %rd2, %rd2, %rd11;\n\
         \x20   mov.u32 %r3, %tid.x; cvt.u64.u32 %rd13, %r3;\n\
         L_KV_LOOP:\n\
         \x20   setp.ge.u64 %p3, %rd13, %rd7; @%p3 bra L_KV_DONE;\n\
         \x20   shl.b64 %rd14, %rd13, 2;\n\
         \x20   add.u64 %rd15, %rd1, %rd14; ld.global.f32 %f1, [%rd15];\n\
         \x20   add.u64 %rd16, %rd2, %rd14; st.global.f32 [%rd16], %f1;\n\
         \x20   add.u64 %rd13, %rd13, 128;\n\
         \x20   bra L_KV_LOOP;\n\
         L_KV_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits PTX 8.0 (`sm_80`) 3D axis-0/1 transpose (`out[a, b, d] = x[b, a, d]`).
fn emit_ptx_transpose_01_3d(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_d0,\n\
         \x20   .param .u64 p_d1,\n\
         \x20   .param .u64 p_d2\n\
         ) {{\n\
         \x20   .reg .pred %p<4>;\n\
         \x20   .reg .b32 %r<4>;\n\
         \x20   .reg .b64 %rd<16>;\n\
         \x20   .reg .f32 %f<2>;\n\
         \x20   ld.param.u64 %rd1, [p_x];\n\
         \x20   ld.param.u64 %rd2, [p_out];\n\
         \x20   ld.param.u64 %rd3, [p_d0];\n\
         \x20   ld.param.u64 %rd4, [p_d1];\n\
         \x20   ld.param.u64 %rd5, [p_d2];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd6, %r1;\n\
         \x20   mov.u32 %r2, %ctaid.y; cvt.u64.u32 %rd7, %r2;\n\
         \x20   setp.ge.u64 %p1, %rd6, %rd4; @%p1 bra L_TR_DONE;\n\
         \x20   setp.ge.u64 %p2, %rd7, %rd3; @%p2 bra L_TR_DONE;\n\
         \x20   mul.lo.u64 %rd8, %rd7, %rd4; add.u64 %rd8, %rd8, %rd6; mul.lo.u64 %rd8, %rd8, %rd5;\n\
         \x20   shl.b64 %rd8, %rd8, 2; add.u64 %rd1, %rd1, %rd8;\n\
         \x20   mul.lo.u64 %rd9, %rd6, %rd3; add.u64 %rd9, %rd9, %rd7; mul.lo.u64 %rd9, %rd9, %rd5;\n\
         \x20   shl.b64 %rd9, %rd9, 2; add.u64 %rd2, %rd2, %rd9;\n\
         \x20   mov.u32 %r3, %tid.x; cvt.u64.u32 %rd10, %r3;\n\
         L_TR_LOOP:\n\
         \x20   setp.ge.u64 %p3, %rd10, %rd5; @%p3 bra L_TR_DONE;\n\
         \x20   shl.b64 %rd11, %rd10, 2;\n\
         \x20   add.u64 %rd12, %rd1, %rd11; ld.global.f32 %f1, [%rd12];\n\
         \x20   add.u64 %rd13, %rd2, %rd11; st.global.f32 [%rd13], %f1;\n\
         \x20   add.u64 %rd10, %rd10, 128;\n\
         \x20   bra L_TR_LOOP;\n\
         L_TR_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits warp-parallel shared-memory PTX 8.0 (`sm_80`) GQA FlashAttention-2 (streaming decode or causal prefill).
/// `grid=(heads, seq_q, 1), block=(32, 1, 1)`, supports any `head_dim <= 256` (`D=64, 128, 256`).
fn emit_ptx_flash_attn_gqa(out: &mut String, func: &Function, causal_past_len: bool) {
    let fname = &func.name;
    let causal_adj = if causal_past_len {
        "    add.u64 %rd10, %rd10, %rd12;\n    add.u64 %rd10, %rd10, 1;\n"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_q,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_v,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_heads,\n\
         \x20   .param .u64 p_seq_q,\n\
         \x20   .param .u64 p_hd,\n\
         \x20   .param .u64 p_k_max_seq,\n\
         \x20   .param .u64 p_kv_groups,\n\
         \x20   .param .u64 p_cache_len,\n\
         \x20   .param .f32 p_scale\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 s_q[256];\n\
         \x20   .shared .align 4 .f32 s_o[256];\n\
         \x20   .reg .pred %p<8>;\n\
         \x20   .reg .b32 %r<6>;\n\
         \x20   .reg .b64 %rd<28>;\n\
         \x20   .reg .f32 %f<18>;\n\
         \x20   ld.param.u64 %rd1, [p_q];\n\
         \x20   ld.param.u64 %rd2, [p_k];\n\
         \x20   ld.param.u64 %rd3, [p_v];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u64 %rd5, [p_heads];\n\
         \x20   ld.param.u64 %rd6, [p_seq_q];\n\
         \x20   ld.param.u64 %rd7, [p_hd];\n\
         \x20   ld.param.u64 %rd8, [p_k_max_seq];\n\
         \x20   ld.param.u64 %rd9, [p_kv_groups];\n\
         \x20   ld.param.u64 %rd10, [p_cache_len];\n\
         \x20   ld.param.f32 %f1, [p_scale];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd11, %r1;\n\
         \x20   mov.u32 %r2, %ctaid.y; cvt.u64.u32 %rd12, %r2;\n\
         \x20   setp.ge.u64 %p1, %rd11, %rd5; @%p1 bra L_FA_DONE;\n\
         \x20   setp.ge.u64 %p2, %rd12, %rd6; @%p2 bra L_FA_DONE;\n\
         {causal_adj}\
         \x20   div.u64 %rd13, %rd11, %rd9;\n\
         \x20   mul.lo.u64 %rd14, %rd11, %rd6; add.u64 %rd14, %rd14, %rd12; mul.lo.u64 %rd14, %rd14, %rd7; shl.b64 %rd14, %rd14, 2;\n\
         \x20   add.u64 %rd1, %rd1, %rd14;\n\
         \x20   add.u64 %rd4, %rd4, %rd14;\n\
         \x20   mul.lo.u64 %rd15, %rd13, %rd8; mul.lo.u64 %rd15, %rd15, %rd7; shl.b64 %rd15, %rd15, 2;\n\
         \x20   add.u64 %rd2, %rd2, %rd15;\n\
         \x20   add.u64 %rd3, %rd3, %rd15;\n\
         \x20   mov.u32 %r3, %tid.x;\n\
         \x20   mov.u64 %rd16, s_q;\n\
         \x20   mov.u64 %rd17, s_o;\n\
         \x20   cvt.u64.u32 %rd18, %r3;\n\
         L_FA_LOADQ:\n\
         \x20   setp.ge.u64 %p3, %rd18, %rd7; @%p3 bra L_FA_J0;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd1, %rd19; ld.global.f32 %f2, [%rd20];\n\
         \x20   add.u64 %rd21, %rd16, %rd19; st.shared.f32 [%rd21], %f2;\n\
         \x20   add.u64 %rd20, %rd3, %rd19; ld.global.f32 %f3, [%rd20];\n\
         \x20   add.u64 %rd21, %rd17, %rd19; st.shared.f32 [%rd21], %f3;\n\
         \x20   add.u64 %rd18, %rd18, 32;\n\
         \x20   bra L_FA_LOADQ;\n\
         L_FA_J0:\n\
         \x20   bar.sync 0;\n\
         \x20   mov.f32 %f4, 0f00000000;\n\
         \x20   cvt.u64.u32 %rd18, %r3;\n\
         L_FA_DOT0:\n\
         \x20   setp.ge.u64 %p3, %rd18, %rd7; @%p3 bra L_FA_RED0;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd16, %rd19; ld.shared.f32 %f2, [%rd20];\n\
         \x20   add.u64 %rd21, %rd2, %rd19; ld.global.f32 %f3, [%rd21];\n\
         \x20   fma.rn.f32 %f4, %f2, %f3, %f4;\n\
         \x20   add.u64 %rd18, %rd18, 32;\n\
         \x20   bra L_FA_DOT0;\n\
         L_FA_RED0:\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   mul.f32 %f6, %f4, %f1;\n\
         \x20   mov.f32 %f7, 0f3F800000;\n\
         \x20   mov.u64 %rd22, 1;\n\
         \x20   shl.b64 %rd23, %rd7, 2;\n\
         L_FA_JLOOP:\n\
         \x20   setp.ge.u64 %p4, %rd22, %rd10; @%p4 bra L_FA_NORM;\n\
         \x20   mul.lo.u64 %rd24, %rd22, %rd23;\n\
         \x20   add.u64 %rd25, %rd2, %rd24;\n\
         \x20   add.u64 %rd26, %rd3, %rd24;\n\
         \x20   mov.f32 %f4, 0f00000000;\n\
         \x20   cvt.u64.u32 %rd18, %r3;\n\
         L_FA_DOTJ:\n\
         \x20   setp.ge.u64 %p5, %rd18, %rd7; @%p5 bra L_FA_REDJ;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd16, %rd19; ld.shared.f32 %f2, [%rd20];\n\
         \x20   add.u64 %rd21, %rd25, %rd19; ld.global.f32 %f3, [%rd21];\n\
         \x20   fma.rn.f32 %f4, %f2, %f3, %f4;\n\
         \x20   add.u64 %rd18, %rd18, 32;\n\
         \x20   bra L_FA_DOTJ;\n\
         L_FA_REDJ:\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   mul.f32 %f8, %f4, %f1;\n\
         \x20   max.f32 %f9, %f6, %f8;\n\
         \x20   sub.f32 %f10, %f6, %f9; mul.f32 %f10, %f10, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10;\n\
         \x20   sub.f32 %f11, %f8, %f9; mul.f32 %f11, %f11, 0f3FB8AA3B; ex2.approx.f32 %f11, %f11;\n\
         \x20   fma.rn.f32 %f7, %f7, %f10, %f11;\n\
         \x20   mov.f32 %f6, %f9;\n\
         \x20   cvt.u64.u32 %rd18, %r3;\n\
         L_FA_ACCV:\n\
         \x20   setp.ge.u64 %p6, %rd18, %rd7; @%p6 bra L_FA_JNEXT;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd17, %rd19; ld.shared.f32 %f12, [%rd20];\n\
         \x20   add.u64 %rd21, %rd26, %rd19; ld.global.f32 %f13, [%rd21];\n\
         \x20   mul.f32 %f12, %f12, %f10;\n\
         \x20   fma.rn.f32 %f12, %f11, %f13, %f12;\n\
         \x20   st.shared.f32 [%rd20], %f12;\n\
         \x20   add.u64 %rd18, %rd18, 32;\n\
         \x20   bra L_FA_ACCV;\n\
         L_FA_JNEXT:\n\
         \x20   add.u64 %rd22, %rd22, 1;\n\
         \x20   bra L_FA_JLOOP;\n\
         L_FA_NORM:\n\
         \x20   rcp.rn.f32 %f14, %f7;\n\
         \x20   cvt.u64.u32 %rd18, %r3;\n\
         L_FA_STORE:\n\
         \x20   setp.ge.u64 %p7, %rd18, %rd7; @%p7 bra L_FA_DONE;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd17, %rd19; ld.shared.f32 %f15, [%rd20];\n\
         \x20   mul.f32 %f15, %f15, %f14;\n\
         \x20   add.u64 %rd21, %rd4, %rd19; st.global.f32 [%rd21], %f15;\n\
         \x20   add.u64 %rd18, %rd18, 32;\n\
         \x20   bra L_FA_STORE;\n\
         L_FA_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits 128-thread vectorized PTX 8.0 (`sm_80`) asymmetric 4-bit `Q4_K` GEMV.
fn emit_ptx_q4_k_gemv(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_w,\n\
         \x20   .param .u64 p_s,\n\
         \x20   .param .u64 p_min,\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_m,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_wcols,\n\
         \x20   .param .u64 p_scols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem[4];\n\
         \x20   .reg .pred %p<5>;\n\
         \x20   .reg .b16 %h<3>;\n\
         \x20   .reg .b32 %r<8>, %r_w, %r_n;\n\
         \x20   .reg .b64 %rd<20>;\n\
         \x20   .reg .f32 %f<16>, %f_dot, %f_q, %f_xs, %f_sc, %f_mn, %f_acc;\n\
         \x20   ld.param.u64 %rd1, [p_w];\n\
         \x20   ld.param.u64 %rd2, [p_s];\n\
         \x20   ld.param.u64 %rd3, [p_min];\n\
         \x20   ld.param.u64 %rd4, [p_x];\n\
         \x20   ld.param.u64 %rd5, [p_out];\n\
         \x20   ld.param.u64 %rd6, [p_m];\n\
         \x20   ld.param.u64 %rd7, [p_k];\n\
         \x20   ld.param.u64 %rd8, [p_wcols];\n\
         \x20   ld.param.u64 %rd9, [p_scols];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd10, %r1;\n\
         \x20   setp.ge.u64 %p1, %rd10, %rd6; @%p1 bra L_Q4KV_DONE;\n\
         \x20   mul.lo.u64 %rd11, %rd10, %rd8; add.u64 %rd1, %rd1, %rd11;\n\
         \x20   mul.lo.u64 %rd11, %rd10, %rd9; shl.b64 %rd11, %rd11, 1;\n\
         \x20   add.u64 %rd2, %rd2, %rd11; add.u64 %rd3, %rd3, %rd11;\n\
         \x20   shr.u64 %rd12, %rd7, 3;\n\
         \x20   mov.u32 %r2, %tid.x; cvt.u64.u32 %rd13, %r2;\n\
         \x20   mov.f32 %f_acc, 0f00000000;\n\
         L_Q4KV_LOOP:\n\
         \x20   setp.ge.u64 %p2, %rd13, %rd12; @%p2 bra L_Q4KV_RED;\n\
         \x20   shl.b64 %rd14, %rd13, 2; add.u64 %rd14, %rd1, %rd14;\n\
         \x20   ld.global.u32 %r_w, [%rd14];\n\
         \x20   shr.u64 %rd15, %rd13, 2; shl.b64 %rd15, %rd15, 1;\n\
         \x20   add.u64 %rd16, %rd2, %rd15; ld.global.b16 %h1, [%rd16]; cvt.f32.f16 %f_sc, %h1;\n\
         \x20   add.u64 %rd16, %rd3, %rd15; ld.global.b16 %h2, [%rd16]; cvt.f32.f16 %f_mn, %h2;\n\
         \x20   shl.b64 %rd17, %rd13, 5; add.u64 %rd17, %rd4, %rd17;\n\
         \x20   ld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd17];\n\
         \x20   ld.global.v4.f32 {{%f5, %f6, %f7, %f8}}, [%rd17+16];"
    );
    emit_q4k_u32_dot8(
        out,
        "%r_w",
        "%f_sc",
        "%f_mn",
        "%f_acc",
        ["%f1", "%f2", "%f3", "%f4", "%f5", "%f6", "%f7", "%f8"],
    );
    let _ = writeln!(out, "    add.u64 %rd13, %rd13, 128;\n    bra L_Q4KV_LOOP;\nL_Q4KV_RED:");
    emit_warp_shfl_sum(out, "%f_acc");
    let _ = writeln!(
        out,
        "    and.b32 %r3, %r2, 31; setp.ne.u32 %p3, %r3, 0; @%p3 bra L_Q4KV_SYNC;\n\
         \x20   shr.u32 %r4, %r2, 5; cvt.u64.u32 %rd18, %r4; shl.b64 %rd18, %rd18, 2;\n\
         \x20   mov.u64 %rd19, smem; add.u64 %rd19, %rd19, %rd18; st.shared.f32 [%rd19], %f_acc;\n\
         L_Q4KV_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p4, %r2, 0; @%p4 bra L_Q4KV_DONE;\n\
         \x20   ld.shared.f32 %f10, [smem]; ld.shared.f32 %f11, [smem+4];\n\
         \x20   ld.shared.f32 %f12, [smem+8]; ld.shared.f32 %f13, [smem+12];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f_acc, %f10, %f12;\n\
         \x20   shl.b64 %rd18, %rd10, 2; add.u64 %rd18, %rd5, %rd18; st.global.f32 [%rd18], %f_acc;\n\
         L_Q4KV_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits 128-thread 4-row weight-reusing PTX 8.0 (`sm_80`) asymmetric 4-bit `Q4_K` GEMM.
fn emit_ptx_q4_k_gemm(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_w,\n\
         \x20   .param .u64 p_s,\n\
         \x20   .param .u64 p_min,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_t,\n\
         \x20   .param .u64 p_m,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_wcols,\n\
         \x20   .param .u64 p_scols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem[16];\n\
         \x20   .reg .pred %p<10>;\n\
         \x20   .reg .b16 %h<3>;\n\
         \x20   .reg .b32 %r<8>, %r_w, %r_n;\n\
         \x20   .reg .b64 %rd<28>, %rd_x<4>, %rd_xt;\n\
         \x20   .reg .f32 %f<16>, %fw<8>, %f_sc, %f_mn, %fa<4>;\n\
         \x20   ld.param.u64 %rd1, [p_x];\n\
         \x20   ld.param.u64 %rd2, [p_w];\n\
         \x20   ld.param.u64 %rd3, [p_s];\n\
         \x20   ld.param.u64 %rd27, [p_min];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u64 %rd5, [p_t];\n\
         \x20   ld.param.u64 %rd6, [p_m];\n\
         \x20   ld.param.u64 %rd7, [p_k];\n\
         \x20   ld.param.u64 %rd8, [p_wcols];\n\
         \x20   ld.param.u64 %rd9, [p_scols];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd10, %r1;\n\
         \x20   mov.u32 %r5, %ctaid.y; cvt.u64.u32 %rd11, %r5; shl.b64 %rd11, %rd11, 2;\n\
         \x20   setp.ge.u64 %p1, %rd10, %rd6; @%p1 bra L_Q4KM_DONE;\n\
         \x20   setp.ge.u64 %p5, %rd11, %rd5; @%p5 bra L_Q4KM_DONE;\n\
         \x20   add.u64 %rd21, %rd11, 1; setp.lt.u64 %p6, %rd21, %rd5;\n\
         \x20   add.u64 %rd22, %rd11, 2; setp.lt.u64 %p7, %rd22, %rd5;\n\
         \x20   add.u64 %rd23, %rd11, 3; setp.lt.u64 %p8, %rd23, %rd5;\n\
         \x20   shl.b64 %rd24, %rd7, 2;\n\
         \x20   mul.lo.u64 %rd12, %rd11, %rd24; add.u64 %rd_x0, %rd1, %rd12;\n\
         \x20   add.u64 %rd_x1, %rd_x0, %rd24; add.u64 %rd_x2, %rd_x1, %rd24; add.u64 %rd_x3, %rd_x2, %rd24;\n\
         \x20   mul.lo.u64 %rd12, %rd10, %rd8; add.u64 %rd2, %rd2, %rd12;\n\
         \x20   mul.lo.u64 %rd12, %rd10, %rd9; shl.b64 %rd12, %rd12, 1;\n\
         \x20   add.u64 %rd3, %rd3, %rd12; add.u64 %rd27, %rd27, %rd12;\n\
         \x20   shr.u64 %rd13, %rd7, 3;\n\
         \x20   mov.u32 %r2, %tid.x; cvt.u64.u32 %rd14, %r2;\n\
         \x20   mov.f32 %fa0, 0f00000000; mov.f32 %fa1, 0f00000000;\n\
         \x20   mov.f32 %fa2, 0f00000000; mov.f32 %fa3, 0f00000000;\n\
         L_Q4KM_LOOP:\n\
         \x20   setp.ge.u64 %p2, %rd14, %rd13; @%p2 bra L_Q4KM_RED;\n\
         \x20   shl.b64 %rd15, %rd14, 2; add.u64 %rd15, %rd2, %rd15; ld.global.u32 %r_w, [%rd15];\n\
         \x20   shr.u64 %rd16, %rd14, 2; shl.b64 %rd16, %rd16, 1;\n\
         \x20   add.u64 %rd26, %rd3, %rd16; ld.global.b16 %h1, [%rd26]; cvt.f32.f16 %f_sc, %h1;\n\
         \x20   add.u64 %rd26, %rd27, %rd16; ld.global.b16 %h2, [%rd26]; cvt.f32.f16 %f_mn, %h2;\n\
         \x20   shl.b64 %rd17, %rd14, 5;"
    );
    emit_q4_unpack8_scaled(out, "%r_w", "%f_sc", Some("%f_mn"));
    emit_t4_accum8(
        out,
        ["%rd_x0", "%rd_x1", "%rd_x2", "%rd_x3"],
        "%rd17",
        ["%p6", "%p7", "%p8"],
        ["%fa0", "%fa1", "%fa2", "%fa3"],
        "Q4KM",
    );
    let _ = writeln!(out, "    add.u64 %rd14, %rd14, 128;\n    bra L_Q4KM_LOOP;\nL_Q4KM_RED:");
    for a in ["%fa0", "%fa1", "%fa2", "%fa3"] {
        emit_warp_shfl_sum(out, a);
    }
    let _ = writeln!(
        out,
        "    and.b32 %r3, %r2, 31; setp.ne.u32 %p3, %r3, 0; @%p3 bra L_Q4KM_SYNC;\n\
         \x20   shr.u32 %r4, %r2, 5; cvt.u64.u32 %rd18, %r4; shl.b64 %rd18, %rd18, 2;\n\
         \x20   mov.u64 %rd19, smem; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   st.shared.f32 [%rd19], %fa0; st.shared.f32 [%rd19+16], %fa1;\n\
         \x20   st.shared.f32 [%rd19+32], %fa2; st.shared.f32 [%rd19+48], %fa3;\n\
         L_Q4KM_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p4, %r2, 0; @%p4 bra L_Q4KM_DONE;\n\
         \x20   shl.b64 %rd25, %rd6, 2;\n\
         \x20   mul.lo.u64 %rd20, %rd11, %rd6; add.u64 %rd20, %rd20, %rd10;\n\
         \x20   shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd4, %rd20;\n\
         \x20   ld.shared.f32 %f10, [smem]; ld.shared.f32 %f11, [smem+4]; ld.shared.f32 %f12, [smem+8]; ld.shared.f32 %f13, [smem+12];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %fa0, %f10, %f12; st.global.f32 [%rd20], %fa0;\n\
         \x20   @!%p6 bra L_Q4KM_DONE;\n\
         \x20   add.u64 %rd20, %rd20, %rd25;\n\
         \x20   ld.shared.f32 %f10, [smem+16]; ld.shared.f32 %f11, [smem+20]; ld.shared.f32 %f12, [smem+24]; ld.shared.f32 %f13, [smem+28];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %fa1, %f10, %f12; st.global.f32 [%rd20], %fa1;\n\
         \x20   @!%p7 bra L_Q4KM_DONE;\n\
         \x20   add.u64 %rd20, %rd20, %rd25;\n\
         \x20   ld.shared.f32 %f10, [smem+32]; ld.shared.f32 %f11, [smem+36]; ld.shared.f32 %f12, [smem+40]; ld.shared.f32 %f13, [smem+44];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %fa2, %f10, %f12; st.global.f32 [%rd20], %fa2;\n\
         \x20   @!%p8 bra L_Q4KM_DONE;\n\
         \x20   add.u64 %rd20, %rd20, %rd25;\n\
         \x20   ld.shared.f32 %f10, [smem+48]; ld.shared.f32 %f11, [smem+52]; ld.shared.f32 %f12, [smem+56]; ld.shared.f32 %f13, [smem+60];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %fa3, %f10, %f12; st.global.f32 [%rd20], %fa3;\n\
         L_Q4KM_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits 128-thread 4-row weight-reusing PTX 8.0 (`sm_80`) 6-bit `Q6_K` GEMM.
fn emit_ptx_q6_k_gemm(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_wql,\n\
         \x20   .param .u64 p_wqh,\n\
         \x20   .param .u64 p_s,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_t,\n\
         \x20   .param .u64 p_m,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_qlc,\n\
         \x20   .param .u64 p_qhc,\n\
         \x20   .param .u64 p_scols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem[16];\n\
         \x20   .reg .pred %p<10>;\n\
         \x20   .reg .b16 %h<2>;\n\
         \x20   .reg .b32 %r<16>;\n\
         \x20   .reg .b64 %rd<28>, %rd_x<4>, %rd_xt;\n\
         \x20   .reg .f32 %f<16>, %fa<4>;\n\
         \x20   ld.param.u64 %rd1, [p_x];\n\
         \x20   ld.param.u64 %rd2, [p_wql];\n\
         \x20   ld.param.u64 %rd3, [p_wqh];\n\
         \x20   ld.param.u64 %rd4, [p_s];\n\
         \x20   ld.param.u64 %rd5, [p_out];\n\
         \x20   ld.param.u64 %rd6, [p_t];\n\
         \x20   ld.param.u64 %rd7, [p_m];\n\
         \x20   ld.param.u64 %rd8, [p_k];\n\
         \x20   ld.param.u64 %rd9, [p_qlc];\n\
         \x20   ld.param.u64 %rd10, [p_qhc];\n\
         \x20   ld.param.u64 %rd11, [p_scols];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd12, %r1;\n\
         \x20   mov.u32 %r14, %ctaid.y; cvt.u64.u32 %rd13, %r14; shl.b64 %rd13, %rd13, 2;\n\
         \x20   setp.ge.u64 %p1, %rd12, %rd7; @%p1 bra L_Q6M_DONE;\n\
         \x20   setp.ge.u64 %p5, %rd13, %rd6; @%p5 bra L_Q6M_DONE;\n\
         \x20   add.u64 %rd21, %rd13, 1; setp.lt.u64 %p6, %rd21, %rd6;\n\
         \x20   add.u64 %rd22, %rd13, 2; setp.lt.u64 %p7, %rd22, %rd6;\n\
         \x20   add.u64 %rd23, %rd13, 3; setp.lt.u64 %p8, %rd23, %rd6;\n\
         \x20   shl.b64 %rd24, %rd8, 2;\n\
         \x20   mul.lo.u64 %rd14, %rd13, %rd24; add.u64 %rd_x0, %rd1, %rd14;\n\
         \x20   add.u64 %rd_x1, %rd_x0, %rd24; add.u64 %rd_x2, %rd_x1, %rd24; add.u64 %rd_x3, %rd_x2, %rd24;\n\
         \x20   mul.lo.u64 %rd14, %rd12, %rd9; add.u64 %rd2, %rd2, %rd14;\n\
         \x20   mul.lo.u64 %rd14, %rd12, %rd10; add.u64 %rd3, %rd3, %rd14;\n\
         \x20   mul.lo.u64 %rd14, %rd12, %rd11; shl.b64 %rd14, %rd14, 1; add.u64 %rd4, %rd4, %rd14;\n\
         \x20   mov.u32 %r2, %tid.x; cvt.u64.u32 %rd15, %r2;\n\
         \x20   mov.f32 %fa0, 0f00000000; mov.f32 %fa1, 0f00000000;\n\
         \x20   mov.f32 %fa2, 0f00000000; mov.f32 %fa3, 0f00000000;\n\
         L_Q6M_LOOP:\n\
         \x20   setp.ge.u64 %p2, %rd15, %rd8; @%p2 bra L_Q6M_RED;\n\
         \x20   shr.u64 %rd16, %rd15, 1; add.u64 %rd16, %rd2, %rd16; ld.global.u8 %r5, [%rd16];\n\
         \x20   shr.u64 %rd17, %rd15, 2; add.u64 %rd17, %rd3, %rd17; ld.global.u8 %r6, [%rd17];\n\
         \x20   cvt.u32.u64 %r7, %rd15;\n\
         \x20   and.b32 %r8, %r7, 1; shl.b32 %r8, %r8, 2; shr.u32 %r9, %r5, %r8; and.b32 %r9, %r9, 15;\n\
         \x20   and.b32 %r10, %r7, 3; shl.b32 %r10, %r10, 1; shr.u32 %r11, %r6, %r10; and.b32 %r11, %r11, 3;\n\
         \x20   shl.b32 %r11, %r11, 4; or.b32 %r12, %r9, %r11; sub.s32 %r12, %r12, 32;\n\
         \x20   cvt.rn.f32.s32 %f1, %r12;\n\
         \x20   shr.u64 %rd18, %rd15, 4; shl.b64 %rd18, %rd18, 1; add.u64 %rd18, %rd4, %rd18;\n\
         \x20   ld.global.b16 %h1, [%rd18]; cvt.f32.f16 %f2, %h1;\n\
         \x20   mul.f32 %f4, %f1, %f2;\n\
         \x20   shl.b64 %rd19, %rd15, 2;\n\
         \x20   add.u64 %rd_xt, %rd_x0, %rd19; ld.global.f32 %f3, [%rd_xt]; fma.rn.f32 %fa0, %f4, %f3, %fa0;\n\
         \x20   @!%p6 bra L_Q6M_S1;\n\
         \x20   add.u64 %rd_xt, %rd_x1, %rd19; ld.global.f32 %f3, [%rd_xt]; fma.rn.f32 %fa1, %f4, %f3, %fa1;\n\
         L_Q6M_S1:\n\
         \x20   @!%p7 bra L_Q6M_S2;\n\
         \x20   add.u64 %rd_xt, %rd_x2, %rd19; ld.global.f32 %f3, [%rd_xt]; fma.rn.f32 %fa2, %f4, %f3, %fa2;\n\
         L_Q6M_S2:\n\
         \x20   @!%p8 bra L_Q6M_S3;\n\
         \x20   add.u64 %rd_xt, %rd_x3, %rd19; ld.global.f32 %f3, [%rd_xt]; fma.rn.f32 %fa3, %f4, %f3, %fa3;\n\
         L_Q6M_S3:\n\
         \x20   add.u64 %rd15, %rd15, 128; bra L_Q6M_LOOP;\n\
         L_Q6M_RED:"
    );
    for a in ["%fa0", "%fa1", "%fa2", "%fa3"] {
        emit_warp_shfl_sum(out, a);
    }
    let _ = writeln!(
        out,
        "    and.b32 %r3, %r2, 31; setp.ne.u32 %p3, %r3, 0; @%p3 bra L_Q6M_SYNC;\n\
         \x20   shr.u32 %r4, %r2, 5; cvt.u64.u32 %rd18, %r4; shl.b64 %rd18, %rd18, 2;\n\
         \x20   mov.u64 %rd19, smem; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   st.shared.f32 [%rd19], %fa0; st.shared.f32 [%rd19+16], %fa1;\n\
         \x20   st.shared.f32 [%rd19+32], %fa2; st.shared.f32 [%rd19+48], %fa3;\n\
         L_Q6M_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p4, %r2, 0; @%p4 bra L_Q6M_DONE;\n\
         \x20   shl.b64 %rd25, %rd7, 2;\n\
         \x20   mul.lo.u64 %rd20, %rd13, %rd7; add.u64 %rd20, %rd20, %rd12;\n\
         \x20   shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd5, %rd20;\n\
         \x20   ld.shared.f32 %f10, [smem]; ld.shared.f32 %f11, [smem+4]; ld.shared.f32 %f12, [smem+8]; ld.shared.f32 %f13, [smem+12];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %fa0, %f10, %f12; st.global.f32 [%rd20], %fa0;\n\
         \x20   @!%p6 bra L_Q6M_DONE;\n\
         \x20   add.u64 %rd20, %rd20, %rd25;\n\
         \x20   ld.shared.f32 %f10, [smem+16]; ld.shared.f32 %f11, [smem+20]; ld.shared.f32 %f12, [smem+24]; ld.shared.f32 %f13, [smem+28];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %fa1, %f10, %f12; st.global.f32 [%rd20], %fa1;\n\
         \x20   @!%p7 bra L_Q6M_DONE;\n\
         \x20   add.u64 %rd20, %rd20, %rd25;\n\
         \x20   ld.shared.f32 %f10, [smem+32]; ld.shared.f32 %f11, [smem+36]; ld.shared.f32 %f12, [smem+40]; ld.shared.f32 %f13, [smem+44];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %fa2, %f10, %f12; st.global.f32 [%rd20], %fa2;\n\
         \x20   @!%p8 bra L_Q6M_DONE;\n\
         \x20   add.u64 %rd20, %rd20, %rd25;\n\
         \x20   ld.shared.f32 %f10, [smem+48]; ld.shared.f32 %f11, [smem+52]; ld.shared.f32 %f12, [smem+56]; ld.shared.f32 %f13, [smem+60];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %fa3, %f10, %f12; st.global.f32 [%rd20], %fa3;\n\
         L_Q6M_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits 128-thread 4-row weight-reusing vectorized PTX 8.0 (`sm_80`) 8-bit `Q8_0` GEMM.
fn emit_ptx_q8_0_gemm(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_w,\n\
         \x20   .param .u64 p_s,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_t,\n\
         \x20   .param .u64 p_m,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_scols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem[16];\n\
         \x20   .reg .pred %p<10>;\n\
         \x20   .reg .b16 %h<2>;\n\
         \x20   .reg .b32 %r<10>, %r_w;\n\
         \x20   .reg .b64 %rd<26>, %rd_x<4>, %rd_xt;\n\
         \x20   .reg .f32 %f<16>, %fw<4>, %f_sc, %fa<4>;\n\
         \x20   ld.param.u64 %rd1, [p_x];\n\
         \x20   ld.param.u64 %rd2, [p_w];\n\
         \x20   ld.param.u64 %rd3, [p_s];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u64 %rd5, [p_t];\n\
         \x20   ld.param.u64 %rd6, [p_m];\n\
         \x20   ld.param.u64 %rd7, [p_k];\n\
         \x20   ld.param.u64 %rd8, [p_scols];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd10, %r1;\n\
         \x20   mov.u32 %r9, %ctaid.y; cvt.u64.u32 %rd11, %r9; shl.b64 %rd11, %rd11, 2;\n\
         \x20   setp.ge.u64 %p1, %rd10, %rd6; @%p1 bra L_Q8M_DONE;\n\
         \x20   setp.ge.u64 %p5, %rd11, %rd5; @%p5 bra L_Q8M_DONE;\n\
         \x20   add.u64 %rd21, %rd11, 1; setp.lt.u64 %p6, %rd21, %rd5;\n\
         \x20   add.u64 %rd22, %rd11, 2; setp.lt.u64 %p7, %rd22, %rd5;\n\
         \x20   add.u64 %rd23, %rd11, 3; setp.lt.u64 %p8, %rd23, %rd5;\n\
         \x20   shl.b64 %rd24, %rd7, 2;\n\
         \x20   mul.lo.u64 %rd12, %rd11, %rd24; add.u64 %rd_x0, %rd1, %rd12;\n\
         \x20   add.u64 %rd_x1, %rd_x0, %rd24; add.u64 %rd_x2, %rd_x1, %rd24; add.u64 %rd_x3, %rd_x2, %rd24;\n\
         \x20   mul.lo.u64 %rd12, %rd10, %rd7; add.u64 %rd2, %rd2, %rd12;\n\
         \x20   mul.lo.u64 %rd12, %rd10, %rd8; shl.b64 %rd12, %rd12, 1; add.u64 %rd3, %rd3, %rd12;\n\
         \x20   shr.u64 %rd13, %rd7, 2;\n\
         \x20   mov.u32 %r2, %tid.x; cvt.u64.u32 %rd14, %r2;\n\
         \x20   mov.f32 %fa0, 0f00000000; mov.f32 %fa1, 0f00000000;\n\
         \x20   mov.f32 %fa2, 0f00000000; mov.f32 %fa3, 0f00000000;\n\
         L_Q8M_LOOP:\n\
         \x20   setp.ge.u64 %p2, %rd14, %rd13; @%p2 bra L_Q8M_RED;\n\
         \x20   shl.b64 %rd15, %rd14, 2; add.u64 %rd15, %rd2, %rd15; ld.global.u32 %r_w, [%rd15];\n\
         \x20   shr.u64 %rd16, %rd14, 3; shl.b64 %rd16, %rd16, 1; add.u64 %rd16, %rd3, %rd16;\n\
         \x20   ld.global.b16 %h1, [%rd16]; cvt.f32.f16 %f_sc, %h1;\n\
         \x20   bfe.s32 %r5, %r_w, 0,  8; cvt.rn.f32.s32 %fw0, %r5; mul.f32 %fw0, %fw0, %f_sc;\n\
         \x20   bfe.s32 %r6, %r_w, 8,  8; cvt.rn.f32.s32 %fw1, %r6; mul.f32 %fw1, %fw1, %f_sc;\n\
         \x20   bfe.s32 %r7, %r_w, 16, 8; cvt.rn.f32.s32 %fw2, %r7; mul.f32 %fw2, %fw2, %f_sc;\n\
         \x20   bfe.s32 %r8, %r_w, 24, 8; cvt.rn.f32.s32 %fw3, %r8; mul.f32 %fw3, %fw3, %f_sc;\n\
         \x20   shl.b64 %rd17, %rd14, 4;\n\
         \x20   add.u64 %rd_xt, %rd_x0, %rd17; ld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd_xt];\n\
         \x20   fma.rn.f32 %fa0, %fw0, %f1, %fa0; fma.rn.f32 %fa0, %fw1, %f2, %fa0; fma.rn.f32 %fa0, %fw2, %f3, %fa0; fma.rn.f32 %fa0, %fw3, %f4, %fa0;\n\
         \x20   @!%p6 bra L_Q8M_S1;\n\
         \x20   add.u64 %rd_xt, %rd_x1, %rd17; ld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd_xt];\n\
         \x20   fma.rn.f32 %fa1, %fw0, %f1, %fa1; fma.rn.f32 %fa1, %fw1, %f2, %fa1; fma.rn.f32 %fa1, %fw2, %f3, %fa1; fma.rn.f32 %fa1, %fw3, %f4, %fa1;\n\
         L_Q8M_S1:\n\
         \x20   @!%p7 bra L_Q8M_S2;\n\
         \x20   add.u64 %rd_xt, %rd_x2, %rd17; ld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd_xt];\n\
         \x20   fma.rn.f32 %fa2, %fw0, %f1, %fa2; fma.rn.f32 %fa2, %fw1, %f2, %fa2; fma.rn.f32 %fa2, %fw2, %f3, %fa2; fma.rn.f32 %fa2, %fw3, %f4, %fa2;\n\
         L_Q8M_S2:\n\
         \x20   @!%p8 bra L_Q8M_S3;\n\
         \x20   add.u64 %rd_xt, %rd_x3, %rd17; ld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd_xt];\n\
         \x20   fma.rn.f32 %fa3, %fw0, %f1, %fa3; fma.rn.f32 %fa3, %fw1, %f2, %fa3; fma.rn.f32 %fa3, %fw2, %f3, %fa3; fma.rn.f32 %fa3, %fw3, %f4, %fa3;\n\
         L_Q8M_S3:\n\
         \x20   add.u64 %rd14, %rd14, 128; bra L_Q8M_LOOP;\n\
         L_Q8M_RED:"
    );
    for a in ["%fa0", "%fa1", "%fa2", "%fa3"] {
        emit_warp_shfl_sum(out, a);
    }
    let _ = writeln!(
        out,
        "    and.b32 %r3, %r2, 31; setp.ne.u32 %p3, %r3, 0; @%p3 bra L_Q8M_SYNC;\n\
         \x20   shr.u32 %r4, %r2, 5; cvt.u64.u32 %rd18, %r4; shl.b64 %rd18, %rd18, 2;\n\
         \x20   mov.u64 %rd19, smem; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   st.shared.f32 [%rd19], %fa0; st.shared.f32 [%rd19+16], %fa1;\n\
         \x20   st.shared.f32 [%rd19+32], %fa2; st.shared.f32 [%rd19+48], %fa3;\n\
         L_Q8M_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p4, %r2, 0; @%p4 bra L_Q8M_DONE;\n\
         \x20   shl.b64 %rd25, %rd6, 2;\n\
         \x20   mul.lo.u64 %rd20, %rd11, %rd6; add.u64 %rd20, %rd20, %rd10;\n\
         \x20   shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd4, %rd20;\n\
         \x20   ld.shared.f32 %f10, [smem]; ld.shared.f32 %f11, [smem+4]; ld.shared.f32 %f12, [smem+8]; ld.shared.f32 %f13, [smem+12];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %fa0, %f10, %f12; st.global.f32 [%rd20], %fa0;\n\
         \x20   @!%p6 bra L_Q8M_DONE;\n\
         \x20   add.u64 %rd20, %rd20, %rd25;\n\
         \x20   ld.shared.f32 %f10, [smem+16]; ld.shared.f32 %f11, [smem+20]; ld.shared.f32 %f12, [smem+24]; ld.shared.f32 %f13, [smem+28];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %fa1, %f10, %f12; st.global.f32 [%rd20], %fa1;\n\
         \x20   @!%p7 bra L_Q8M_DONE;\n\
         \x20   add.u64 %rd20, %rd20, %rd25;\n\
         \x20   ld.shared.f32 %f10, [smem+32]; ld.shared.f32 %f11, [smem+36]; ld.shared.f32 %f12, [smem+40]; ld.shared.f32 %f13, [smem+44];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %fa2, %f10, %f12; st.global.f32 [%rd20], %fa2;\n\
         \x20   @!%p8 bra L_Q8M_DONE;\n\
         \x20   add.u64 %rd20, %rd20, %rd25;\n\
         \x20   ld.shared.f32 %f10, [smem+48]; ld.shared.f32 %f11, [smem+52]; ld.shared.f32 %f12, [smem+56]; ld.shared.f32 %f13, [smem+60];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %fa3, %f10, %f12; st.global.f32 [%rd20], %fa3;\n\
         L_Q8M_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits 128-thread 4-row weight-reusing PTX 8.0 (`sm_80`) fused Gate + Up + SwiGLU batched GEMM.
fn emit_ptx_q4_0_gate_up_swiglu_gemm(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_wg,\n\
         \x20   .param .u64 p_sg,\n\
         \x20   .param .u64 p_wu,\n\
         \x20   .param .u64 p_su,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_t,\n\
         \x20   .param .u64 p_m,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_wcols,\n\
         \x20   .param .u64 p_scols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem[32];\n\
         \x20   .reg .pred %p<10>;\n\
         \x20   .reg .b16 %h<3>;\n\
         \x20   .reg .b32 %r<8>, %r_wg, %r_wu, %r_n;\n\
         \x20   .reg .b64 %rd<28>, %rd_x<4>, %rd_xt;\n\
         \x20   .reg .f32 %f<18>, %fw<8>, %f_scg, %f_scu, %fag<4>, %fau<4>;\n\
         \x20   ld.param.u64 %rd1, [p_x];\n\
         \x20   ld.param.u64 %rd2, [p_wg];\n\
         \x20   ld.param.u64 %rd3, [p_sg];\n\
         \x20   ld.param.u64 %rd4, [p_wu];\n\
         \x20   ld.param.u64 %rd5, [p_su];\n\
         \x20   ld.param.u64 %rd6, [p_out];\n\
         \x20   ld.param.u64 %rd7, [p_t];\n\
         \x20   ld.param.u64 %rd8, [p_m];\n\
         \x20   ld.param.u64 %rd9, [p_k];\n\
         \x20   ld.param.u64 %rd10, [p_wcols];\n\
         \x20   ld.param.u64 %rd11, [p_scols];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd12, %r1;\n\
         \x20   mov.u32 %r5, %ctaid.y; cvt.u64.u32 %rd13, %r5; shl.b64 %rd13, %rd13, 2;\n\
         \x20   setp.ge.u64 %p1, %rd12, %rd8; @%p1 bra L_GUM_DONE;\n\
         \x20   setp.ge.u64 %p5, %rd13, %rd7; @%p5 bra L_GUM_DONE;\n\
         \x20   add.u64 %rd21, %rd13, 1; setp.lt.u64 %p6, %rd21, %rd7;\n\
         \x20   add.u64 %rd22, %rd13, 2; setp.lt.u64 %p7, %rd22, %rd7;\n\
         \x20   add.u64 %rd23, %rd13, 3; setp.lt.u64 %p8, %rd23, %rd7;\n\
         \x20   shl.b64 %rd24, %rd9, 2;\n\
         \x20   mul.lo.u64 %rd14, %rd13, %rd24; add.u64 %rd_x0, %rd1, %rd14;\n\
         \x20   add.u64 %rd_x1, %rd_x0, %rd24; add.u64 %rd_x2, %rd_x1, %rd24; add.u64 %rd_x3, %rd_x2, %rd24;\n\
         \x20   mul.lo.u64 %rd14, %rd12, %rd10; add.u64 %rd2, %rd2, %rd14; add.u64 %rd4, %rd4, %rd14;\n\
         \x20   mul.lo.u64 %rd14, %rd12, %rd11; shl.b64 %rd14, %rd14, 1; add.u64 %rd3, %rd3, %rd14; add.u64 %rd5, %rd5, %rd14;\n\
         \x20   shr.u64 %rd15, %rd9, 3;\n\
         \x20   mov.u32 %r2, %tid.x; cvt.u64.u32 %rd16, %r2;\n\
         \x20   mov.f32 %fag0, 0f00000000; mov.f32 %fag1, 0f00000000; mov.f32 %fag2, 0f00000000; mov.f32 %fag3, 0f00000000;\n\
         \x20   mov.f32 %fau0, 0f00000000; mov.f32 %fau1, 0f00000000; mov.f32 %fau2, 0f00000000; mov.f32 %fau3, 0f00000000;\n\
         L_GUM_LOOP:\n\
         \x20   setp.ge.u64 %p2, %rd16, %rd15; @%p2 bra L_GUM_RED;\n\
         \x20   shl.b64 %rd17, %rd16, 2;\n\
         \x20   add.u64 %rd18, %rd2, %rd17; ld.global.u32 %r_wg, [%rd18];\n\
         \x20   add.u64 %rd18, %rd4, %rd17; ld.global.u32 %r_wu, [%rd18];\n\
         \x20   shr.u64 %rd19, %rd16, 2; shl.b64 %rd19, %rd19, 1;\n\
         \x20   add.u64 %rd20, %rd3, %rd19; ld.global.b16 %h1, [%rd20]; cvt.f32.f16 %f_scg, %h1;\n\
         \x20   add.u64 %rd20, %rd5, %rd19; ld.global.b16 %h2, [%rd20]; cvt.f32.f16 %f_scu, %h2;\n\
         \x20   shl.b64 %rd26, %rd16, 5;"
    );
    emit_q4_unpack8_scaled(out, "%r_wg", "%f_scg", None);
    emit_t4_accum8(
        out,
        ["%rd_x0", "%rd_x1", "%rd_x2", "%rd_x3"],
        "%rd26",
        ["%p6", "%p7", "%p8"],
        ["%fag0", "%fag1", "%fag2", "%fag3"],
        "GUG",
    );
    emit_q4_unpack8_scaled(out, "%r_wu", "%f_scu", None);
    emit_t4_accum8(
        out,
        ["%rd_x0", "%rd_x1", "%rd_x2", "%rd_x3"],
        "%rd26",
        ["%p6", "%p7", "%p8"],
        ["%fau0", "%fau1", "%fau2", "%fau3"],
        "GUU",
    );
    let _ = writeln!(out, "    add.u64 %rd16, %rd16, 128;\n    bra L_GUM_LOOP;\nL_GUM_RED:");
    for a in ["%fag0", "%fag1", "%fag2", "%fag3", "%fau0", "%fau1", "%fau2", "%fau3"] {
        emit_warp_shfl_sum(out, a);
    }
    let _ = writeln!(
        out,
        "    and.b32 %r3, %r2, 31; setp.ne.u32 %p3, %r3, 0; @%p3 bra L_GUM_SYNC;\n\
         \x20   shr.u32 %r4, %r2, 5; cvt.u64.u32 %rd18, %r4; shl.b64 %rd18, %rd18, 2;\n\
         \x20   mov.u64 %rd19, smem; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   st.shared.f32 [%rd19], %fag0; st.shared.f32 [%rd19+16], %fag1; st.shared.f32 [%rd19+32], %fag2; st.shared.f32 [%rd19+48], %fag3;\n\
         \x20   st.shared.f32 [%rd19+64], %fau0; st.shared.f32 [%rd19+80], %fau1; st.shared.f32 [%rd19+96], %fau2; st.shared.f32 [%rd19+112], %fau3;\n\
         L_GUM_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p4, %r2, 0; @%p4 bra L_GUM_DONE;\n\
         \x20   shl.b64 %rd25, %rd8, 2;\n\
         \x20   mul.lo.u64 %rd20, %rd13, %rd8; add.u64 %rd20, %rd20, %rd12; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd6, %rd20;"
    );
    for (row, pred) in [(0usize, None), (1, Some("%p6")), (2, Some("%p7")), (3, Some("%p8"))] {
        if let Some(pr) = pred {
            let _ = writeln!(out, "    @!{pr} bra L_GUM_DONE;\n    add.u64 %rd20, %rd20, %rd25;");
        }
        let goff = row * 16;
        let uoff = 64 + row * 16;
        let _ = writeln!(
            out,
            "    ld.shared.f32 %f10, [smem+{goff}]; ld.shared.f32 %f11, [smem+{}]; ld.shared.f32 %f12, [smem+{}]; ld.shared.f32 %f13, [smem+{}];\n\
             \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f14, %f10, %f12;\n\
             \x20   ld.shared.f32 %f10, [smem+{uoff}]; ld.shared.f32 %f11, [smem+{}]; ld.shared.f32 %f12, [smem+{}]; ld.shared.f32 %f13, [smem+{}];\n\
             \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f15, %f10, %f12;\n\
             \x20   neg.f32 %f16, %f14; mul.f32 %f16, %f16, 0f3FB8AA3B; ex2.approx.f32 %f16, %f16;\n\
             \x20   add.f32 %f16, %f16, 0f3F800000; div.rn.f32 %f17, %f14, %f16; mul.f32 %f17, %f17, %f15;\n\
             \x20   st.global.f32 [%rd20], %f17;",
            goff + 4,
            goff + 8,
            goff + 12,
            uoff + 4,
            uoff + 8,
            uoff + 12
        );
    }
    let _ = writeln!(out, "L_GUM_DONE:\n    ret;\n}}\n");
}

/// Emits 128-thread 4-row weight-reusing PTX 8.0 (`sm_80`) fused Q + K + V batched GEMM.
fn emit_ptx_q4_0_qkv_gemm(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_wq,\n\
         \x20   .param .u64 p_sq,\n\
         \x20   .param .u64 p_wk,\n\
         \x20   .param .u64 p_sk,\n\
         \x20   .param .u64 p_wv,\n\
         \x20   .param .u64 p_sv,\n\
         \x20   .param .u64 p_qo,\n\
         \x20   .param .u64 p_ko,\n\
         \x20   .param .u64 p_vo,\n\
         \x20   .param .u64 p_t,\n\
         \x20   .param .u64 p_mq,\n\
         \x20   .param .u64 p_mkv,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_wcols,\n\
         \x20   .param .u64 p_scols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem[48];\n\
         \x20   .reg .pred %p<11>;\n\
         \x20   .reg .b16 %h<4>;\n\
         \x20   .reg .b32 %r<8>, %r_wq, %r_wk, %r_wv, %r_n;\n\
         \x20   .reg .b64 %rd<34>, %rd_x<4>, %rd_xt;\n\
         \x20   .reg .f32 %f<16>, %fw<8>, %f_scq, %f_sck, %f_scv, %faq<4>, %fak<4>, %fav<4>;\n\
         \x20   ld.param.u64 %rd1, [p_x];\n\
         \x20   ld.param.u64 %rd2, [p_wq];\n\
         \x20   ld.param.u64 %rd3, [p_sq];\n\
         \x20   ld.param.u64 %rd4, [p_wk];\n\
         \x20   ld.param.u64 %rd5, [p_sk];\n\
         \x20   ld.param.u64 %rd6, [p_wv];\n\
         \x20   ld.param.u64 %rd7, [p_sv];\n\
         \x20   ld.param.u64 %rd8, [p_qo];\n\
         \x20   ld.param.u64 %rd9, [p_ko];\n\
         \x20   ld.param.u64 %rd10, [p_vo];\n\
         \x20   ld.param.u64 %rd11, [p_t];\n\
         \x20   ld.param.u64 %rd12, [p_mq];\n\
         \x20   ld.param.u64 %rd13, [p_mkv];\n\
         \x20   ld.param.u64 %rd14, [p_k];\n\
         \x20   ld.param.u64 %rd15, [p_wcols];\n\
         \x20   ld.param.u64 %rd16, [p_scols];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd17, %r1;\n\
         \x20   mov.u32 %r5, %ctaid.y; cvt.u64.u32 %rd18, %r5; shl.b64 %rd18, %rd18, 2;\n\
         \x20   setp.ge.u64 %p1, %rd17, %rd12; @%p1 bra L_QKVM_DONE;\n\
         \x20   setp.ge.u64 %p5, %rd18, %rd11; @%p5 bra L_QKVM_DONE;\n\
         \x20   setp.lt.u64 %p9, %rd17, %rd13;\n\
         \x20   add.u64 %rd21, %rd18, 1; setp.lt.u64 %p6, %rd21, %rd11;\n\
         \x20   add.u64 %rd22, %rd18, 2; setp.lt.u64 %p7, %rd22, %rd11;\n\
         \x20   add.u64 %rd23, %rd18, 3; setp.lt.u64 %p8, %rd23, %rd11;\n\
         \x20   shl.b64 %rd24, %rd14, 2;\n\
         \x20   mul.lo.u64 %rd19, %rd18, %rd24; add.u64 %rd_x0, %rd1, %rd19;\n\
         \x20   add.u64 %rd_x1, %rd_x0, %rd24; add.u64 %rd_x2, %rd_x1, %rd24; add.u64 %rd_x3, %rd_x2, %rd24;\n\
         \x20   mul.lo.u64 %rd19, %rd17, %rd15;\n\
         \x20   add.u64 %rd2, %rd2, %rd19; add.u64 %rd4, %rd4, %rd19; add.u64 %rd6, %rd6, %rd19;\n\
         \x20   mul.lo.u64 %rd19, %rd17, %rd16; shl.b64 %rd19, %rd19, 1;\n\
         \x20   add.u64 %rd3, %rd3, %rd19; add.u64 %rd5, %rd5, %rd19; add.u64 %rd7, %rd7, %rd19;\n\
         \x20   shr.u64 %rd20, %rd14, 3;\n\
         \x20   mov.u32 %r2, %tid.x; cvt.u64.u32 %rd25, %r2;\n\
         \x20   mov.f32 %faq0, 0f00000000; mov.f32 %faq1, 0f00000000; mov.f32 %faq2, 0f00000000; mov.f32 %faq3, 0f00000000;\n\
         \x20   mov.f32 %fak0, 0f00000000; mov.f32 %fak1, 0f00000000; mov.f32 %fak2, 0f00000000; mov.f32 %fak3, 0f00000000;\n\
         \x20   mov.f32 %fav0, 0f00000000; mov.f32 %fav1, 0f00000000; mov.f32 %fav2, 0f00000000; mov.f32 %fav3, 0f00000000;\n\
         L_QKVM_LOOP:\n\
         \x20   setp.ge.u64 %p2, %rd25, %rd20; @%p2 bra L_QKVM_RED;\n\
         \x20   shl.b64 %rd26, %rd25, 2;\n\
         \x20   add.u64 %rd27, %rd2, %rd26; ld.global.u32 %r_wq, [%rd27];\n\
         \x20   shr.u64 %rd28, %rd25, 2; shl.b64 %rd28, %rd28, 1;\n\
         \x20   add.u64 %rd29, %rd3, %rd28; ld.global.b16 %h1, [%rd29]; cvt.f32.f16 %f_scq, %h1;\n\
         \x20   shl.b64 %rd30, %rd25, 5;"
    );
    emit_q4_unpack8_scaled(out, "%r_wq", "%f_scq", None);
    emit_t4_accum8(
        out,
        ["%rd_x0", "%rd_x1", "%rd_x2", "%rd_x3"],
        "%rd30",
        ["%p6", "%p7", "%p8"],
        ["%faq0", "%faq1", "%faq2", "%faq3"],
        "QKVQ",
    );
    let _ = writeln!(
        out,
        "    @!%p9 bra L_QKVM_NEXT;\n\
         \x20   add.u64 %rd27, %rd4, %rd26; ld.global.u32 %r_wk, [%rd27];\n\
         \x20   add.u64 %rd27, %rd6, %rd26; ld.global.u32 %r_wv, [%rd27];\n\
         \x20   add.u64 %rd29, %rd5, %rd28; ld.global.b16 %h2, [%rd29]; cvt.f32.f16 %f_sck, %h2;\n\
         \x20   add.u64 %rd29, %rd7, %rd28; ld.global.b16 %h3, [%rd29]; cvt.f32.f16 %f_scv, %h3;"
    );
    emit_q4_unpack8_scaled(out, "%r_wk", "%f_sck", None);
    emit_t4_accum8(
        out,
        ["%rd_x0", "%rd_x1", "%rd_x2", "%rd_x3"],
        "%rd30",
        ["%p6", "%p7", "%p8"],
        ["%fak0", "%fak1", "%fak2", "%fak3"],
        "QKVK",
    );
    emit_q4_unpack8_scaled(out, "%r_wv", "%f_scv", None);
    emit_t4_accum8(
        out,
        ["%rd_x0", "%rd_x1", "%rd_x2", "%rd_x3"],
        "%rd30",
        ["%p6", "%p7", "%p8"],
        ["%fav0", "%fav1", "%fav2", "%fav3"],
        "QKVV",
    );
    let _ = writeln!(out, "L_QKVM_NEXT:\n    add.u64 %rd25, %rd25, 128;\n    bra L_QKVM_LOOP;\nL_QKVM_RED:");
    for a in [
        "%faq0", "%faq1", "%faq2", "%faq3", "%fak0", "%fak1", "%fak2", "%fak3", "%fav0", "%fav1",
        "%fav2", "%fav3",
    ] {
        emit_warp_shfl_sum(out, a);
    }
    let _ = writeln!(
        out,
        "    and.b32 %r3, %r2, 31; setp.ne.u32 %p3, %r3, 0; @%p3 bra L_QKVM_SYNC;\n\
         \x20   shr.u32 %r4, %r2, 5; cvt.u64.u32 %rd27, %r4; shl.b64 %rd27, %rd27, 2;\n\
         \x20   mov.u64 %rd28, smem; add.u64 %rd28, %rd28, %rd27;\n\
         \x20   st.shared.f32 [%rd28], %faq0; st.shared.f32 [%rd28+16], %faq1; st.shared.f32 [%rd28+32], %faq2; st.shared.f32 [%rd28+48], %faq3;\n\
         \x20   st.shared.f32 [%rd28+64], %fak0; st.shared.f32 [%rd28+80], %fak1; st.shared.f32 [%rd28+96], %fak2; st.shared.f32 [%rd28+112], %fak3;\n\
         \x20   st.shared.f32 [%rd28+128], %fav0; st.shared.f32 [%rd28+144], %fav1; st.shared.f32 [%rd28+160], %fav2; st.shared.f32 [%rd28+176], %fav3;\n\
         L_QKVM_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p4, %r2, 0; @%p4 bra L_QKVM_DONE;\n\
         \x20   shl.b64 %rd31, %rd12, 2;\n\
         \x20   mul.lo.u64 %rd29, %rd18, %rd12; add.u64 %rd29, %rd29, %rd17; shl.b64 %rd29, %rd29, 2; add.u64 %rd29, %rd8, %rd29;"
    );
    for (row, pred) in [(0usize, None), (1, Some("%p6")), (2, Some("%p7")), (3, Some("%p8"))] {
        if let Some(pr) = pred {
            let _ = writeln!(out, "    @!{pr} bra L_QKVM_KV;\n    add.u64 %rd29, %rd29, %rd31;");
        }
        let off = row * 16;
        let _ = writeln!(
            out,
            "    ld.shared.f32 %f10, [smem+{off}]; ld.shared.f32 %f11, [smem+{}]; ld.shared.f32 %f12, [smem+{}]; ld.shared.f32 %f13, [smem+{}];\n\
             \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f14, %f10, %f12; st.global.f32 [%rd29], %f14;",
            off + 4,
            off + 8,
            off + 12
        );
    }
    let _ = writeln!(
        out,
        "L_QKVM_KV:\n\
         \x20   @!%p9 bra L_QKVM_DONE;\n\
         \x20   shl.b64 %rd32, %rd13, 2;\n\
         \x20   mul.lo.u64 %rd29, %rd18, %rd13; add.u64 %rd29, %rd29, %rd17; shl.b64 %rd29, %rd29, 2;\n\
         \x20   add.u64 %rd33, %rd10, %rd29; add.u64 %rd29, %rd9, %rd29;"
    );
    for (row, pred) in [(0usize, None), (1, Some("%p6")), (2, Some("%p7")), (3, Some("%p8"))] {
        if let Some(pr) = pred {
            let _ = writeln!(
                out,
                "    @!{pr} bra L_QKVM_DONE;\n    add.u64 %rd29, %rd29, %rd32; add.u64 %rd33, %rd33, %rd32;"
            );
        }
        let koff = 64 + row * 16;
        let voff = 128 + row * 16;
        let _ = writeln!(
            out,
            "    ld.shared.f32 %f10, [smem+{koff}]; ld.shared.f32 %f11, [smem+{}]; ld.shared.f32 %f12, [smem+{}]; ld.shared.f32 %f13, [smem+{}];\n\
             \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f14, %f10, %f12; st.global.f32 [%rd29], %f14;\n\
             \x20   ld.shared.f32 %f10, [smem+{voff}]; ld.shared.f32 %f11, [smem+{}]; ld.shared.f32 %f12, [smem+{}]; ld.shared.f32 %f13, [smem+{}];\n\
             \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f14, %f10, %f12; st.global.f32 [%rd33], %f14;",
            koff + 4,
            koff + 8,
            koff + 12,
            voff + 4,
            voff + 8,
            voff + 12
        );
    }
    let _ = writeln!(out, "L_QKVM_DONE:\n    ret;\n}}\n");
}

/// Emits 128-thread vectorized PTX 8.0 (`sm_80`) fused asymmetric `Q4_K` Gate + Up + SwiGLU decode GEMV.
fn emit_ptx_q4_k_gate_up_swiglu_gemv(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_wg,\n\
         \x20   .param .u64 p_sg,\n\
         \x20   .param .u64 p_mg,\n\
         \x20   .param .u64 p_wu,\n\
         \x20   .param .u64 p_su,\n\
         \x20   .param .u64 p_mu,\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_m,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_wcols,\n\
         \x20   .param .u64 p_scols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem[8];\n\
         \x20   .reg .pred %p<5>;\n\
         \x20   .reg .b16 %h<5>;\n\
         \x20   .reg .b32 %r<8>, %r_wg, %r_wu, %r_n;\n\
         \x20   .reg .b64 %rd<25>;\n\
         \x20   .reg .f32 %f<18>, %f_dot, %f_q, %f_xs, %f_scg, %f_mng, %f_scu, %f_mnu, %f_ag, %f_au;\n\
         \x20   ld.param.u64 %rd1, [p_wg];\n\
         \x20   ld.param.u64 %rd2, [p_sg];\n\
         \x20   ld.param.u64 %rd22, [p_mg];\n\
         \x20   ld.param.u64 %rd3, [p_wu];\n\
         \x20   ld.param.u64 %rd4, [p_su];\n\
         \x20   ld.param.u64 %rd23, [p_mu];\n\
         \x20   ld.param.u64 %rd5, [p_x];\n\
         \x20   ld.param.u64 %rd6, [p_out];\n\
         \x20   ld.param.u64 %rd7, [p_m];\n\
         \x20   ld.param.u64 %rd8, [p_k];\n\
         \x20   ld.param.u64 %rd9, [p_wcols];\n\
         \x20   ld.param.u64 %rd10, [p_scols];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd11, %r1;\n\
         \x20   setp.ge.u64 %p1, %rd11, %rd7; @%p1 bra L_Q4KGU_DONE;\n\
         \x20   mul.lo.u64 %rd12, %rd11, %rd9; add.u64 %rd1, %rd1, %rd12; add.u64 %rd3, %rd3, %rd12;\n\
         \x20   mul.lo.u64 %rd12, %rd11, %rd10; shl.b64 %rd12, %rd12, 1;\n\
         \x20   add.u64 %rd2, %rd2, %rd12; add.u64 %rd22, %rd22, %rd12;\n\
         \x20   add.u64 %rd4, %rd4, %rd12; add.u64 %rd23, %rd23, %rd12;\n\
         \x20   shr.u64 %rd13, %rd8, 3;\n\
         \x20   mov.u32 %r2, %tid.x; cvt.u64.u32 %rd14, %r2;\n\
         \x20   mov.f32 %f_ag, 0f00000000;\n\
         \x20   mov.f32 %f_au, 0f00000000;\n\
         L_Q4KGU_LOOP:\n\
         \x20   setp.ge.u64 %p2, %rd14, %rd13; @%p2 bra L_Q4KGU_RED;\n\
         \x20   shl.b64 %rd15, %rd14, 2;\n\
         \x20   add.u64 %rd16, %rd1, %rd15; ld.global.u32 %r_wg, [%rd16];\n\
         \x20   add.u64 %rd16, %rd3, %rd15; ld.global.u32 %r_wu, [%rd16];\n\
         \x20   shr.u64 %rd17, %rd14, 2; shl.b64 %rd17, %rd17, 1;\n\
         \x20   add.u64 %rd18, %rd2, %rd17; ld.global.b16 %h1, [%rd18]; cvt.f32.f16 %f_scg, %h1;\n\
         \x20   add.u64 %rd18, %rd22, %rd17; ld.global.b16 %h2, [%rd18]; cvt.f32.f16 %f_mng, %h2;\n\
         \x20   add.u64 %rd18, %rd4, %rd17; ld.global.b16 %h3, [%rd18]; cvt.f32.f16 %f_scu, %h3;\n\
         \x20   add.u64 %rd18, %rd23, %rd17; ld.global.b16 %h4, [%rd18]; cvt.f32.f16 %f_mnu, %h4;\n\
         \x20   shl.b64 %rd19, %rd14, 5; add.u64 %rd19, %rd5, %rd19;\n\
         \x20   ld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd19];\n\
         \x20   ld.global.v4.f32 {{%f5, %f6, %f7, %f8}}, [%rd19+16];"
    );
    emit_q4k_u32_dot8(
        out,
        "%r_wg",
        "%f_scg",
        "%f_mng",
        "%f_ag",
        ["%f1", "%f2", "%f3", "%f4", "%f5", "%f6", "%f7", "%f8"],
    );
    emit_q4k_u32_dot8(
        out,
        "%r_wu",
        "%f_scu",
        "%f_mnu",
        "%f_au",
        ["%f1", "%f2", "%f3", "%f4", "%f5", "%f6", "%f7", "%f8"],
    );
    let _ = writeln!(out, "    add.u64 %rd14, %rd14, 128;\n    bra L_Q4KGU_LOOP;\nL_Q4KGU_RED:");
    emit_warp_shfl_sum(out, "%f_ag");
    emit_warp_shfl_sum(out, "%f_au");
    let _ = writeln!(
        out,
        "    and.b32 %r3, %r2, 31; setp.ne.u32 %p3, %r3, 0; @%p3 bra L_Q4KGU_SYNC;\n\
         \x20   shr.u32 %r4, %r2, 5; cvt.u64.u32 %rd20, %r4; shl.b64 %rd20, %rd20, 2;\n\
         \x20   mov.u64 %rd21, smem; add.u64 %rd21, %rd21, %rd20;\n\
         \x20   st.shared.f32 [%rd21], %f_ag; st.shared.f32 [%rd21+16], %f_au;\n\
         L_Q4KGU_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p4, %r2, 0; @%p4 bra L_Q4KGU_DONE;\n\
         \x20   ld.shared.f32 %f10, [smem]; ld.shared.f32 %f11, [smem+4];\n\
         \x20   ld.shared.f32 %f12, [smem+8]; ld.shared.f32 %f13, [smem+12];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f_ag, %f10, %f12;\n\
         \x20   ld.shared.f32 %f10, [smem+16]; ld.shared.f32 %f11, [smem+20];\n\
         \x20   ld.shared.f32 %f12, [smem+24]; ld.shared.f32 %f13, [smem+28];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f_au, %f10, %f12;\n\
         \x20   neg.f32 %f14, %f_ag; mul.f32 %f14, %f14, 0f3FB8AA3B; ex2.approx.f32 %f14, %f14;\n\
         \x20   add.f32 %f14, %f14, 0f3F800000; div.rn.f32 %f15, %f_ag, %f14; mul.f32 %f16, %f15, %f_au;\n\
         \x20   shl.b64 %rd20, %rd11, 2; add.u64 %rd20, %rd6, %rd20; st.global.f32 [%rd20], %f16;\n\
         L_Q4KGU_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits 128-thread 4-row weight-reusing PTX 8.0 (`sm_80`) fused asymmetric `Q4_K` Gate + Up + SwiGLU GEMM.
fn emit_ptx_q4_k_gate_up_swiglu_gemm(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_wg,\n\
         \x20   .param .u64 p_sg,\n\
         \x20   .param .u64 p_mg,\n\
         \x20   .param .u64 p_wu,\n\
         \x20   .param .u64 p_su,\n\
         \x20   .param .u64 p_mu,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_t,\n\
         \x20   .param .u64 p_m,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_wcols,\n\
         \x20   .param .u64 p_scols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem[32];\n\
         \x20   .reg .pred %p<10>;\n\
         \x20   .reg .b16 %h<5>;\n\
         \x20   .reg .b32 %r<8>, %r_wg, %r_wu, %r_n;\n\
         \x20   .reg .b64 %rd<31>, %rd_x<4>, %rd_xt;\n\
         \x20   .reg .f32 %f<18>, %fw<8>, %f_scg, %f_mng, %f_scu, %f_mnu, %fag<4>, %fau<4>;\n\
         \x20   ld.param.u64 %rd1, [p_x];\n\
         \x20   ld.param.u64 %rd2, [p_wg];\n\
         \x20   ld.param.u64 %rd3, [p_sg];\n\
         \x20   ld.param.u64 %rd28, [p_mg];\n\
         \x20   ld.param.u64 %rd4, [p_wu];\n\
         \x20   ld.param.u64 %rd5, [p_su];\n\
         \x20   ld.param.u64 %rd29, [p_mu];\n\
         \x20   ld.param.u64 %rd6, [p_out];\n\
         \x20   ld.param.u64 %rd7, [p_t];\n\
         \x20   ld.param.u64 %rd8, [p_m];\n\
         \x20   ld.param.u64 %rd9, [p_k];\n\
         \x20   ld.param.u64 %rd10, [p_wcols];\n\
         \x20   ld.param.u64 %rd11, [p_scols];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd12, %r1;\n\
         \x20   mov.u32 %r5, %ctaid.y; cvt.u64.u32 %rd13, %r5; shl.b64 %rd13, %rd13, 2;\n\
         \x20   setp.ge.u64 %p1, %rd12, %rd8; @%p1 bra L_Q4KGUM_DONE;\n\
         \x20   setp.ge.u64 %p5, %rd13, %rd7; @%p5 bra L_Q4KGUM_DONE;\n\
         \x20   add.u64 %rd21, %rd13, 1; setp.lt.u64 %p6, %rd21, %rd7;\n\
         \x20   add.u64 %rd22, %rd13, 2; setp.lt.u64 %p7, %rd22, %rd7;\n\
         \x20   add.u64 %rd23, %rd13, 3; setp.lt.u64 %p8, %rd23, %rd7;\n\
         \x20   shl.b64 %rd24, %rd9, 2;\n\
         \x20   mul.lo.u64 %rd14, %rd13, %rd24; add.u64 %rd_x0, %rd1, %rd14;\n\
         \x20   add.u64 %rd_x1, %rd_x0, %rd24; add.u64 %rd_x2, %rd_x1, %rd24; add.u64 %rd_x3, %rd_x2, %rd24;\n\
         \x20   mul.lo.u64 %rd14, %rd12, %rd10; add.u64 %rd2, %rd2, %rd14; add.u64 %rd4, %rd4, %rd14;\n\
         \x20   mul.lo.u64 %rd14, %rd12, %rd11; shl.b64 %rd14, %rd14, 1;\n\
         \x20   add.u64 %rd3, %rd3, %rd14; add.u64 %rd28, %rd28, %rd14;\n\
         \x20   add.u64 %rd5, %rd5, %rd14; add.u64 %rd29, %rd29, %rd14;\n\
         \x20   shr.u64 %rd15, %rd9, 3;\n\
         \x20   mov.u32 %r2, %tid.x; cvt.u64.u32 %rd16, %r2;\n\
         \x20   mov.f32 %fag0, 0f00000000; mov.f32 %fag1, 0f00000000; mov.f32 %fag2, 0f00000000; mov.f32 %fag3, 0f00000000;\n\
         \x20   mov.f32 %fau0, 0f00000000; mov.f32 %fau1, 0f00000000; mov.f32 %fau2, 0f00000000; mov.f32 %fau3, 0f00000000;\n\
         L_Q4KGUM_LOOP:\n\
         \x20   setp.ge.u64 %p2, %rd16, %rd15; @%p2 bra L_Q4KGUM_RED;\n\
         \x20   shl.b64 %rd17, %rd16, 2;\n\
         \x20   add.u64 %rd18, %rd2, %rd17; ld.global.u32 %r_wg, [%rd18];\n\
         \x20   add.u64 %rd18, %rd4, %rd17; ld.global.u32 %r_wu, [%rd18];\n\
         \x20   shr.u64 %rd19, %rd16, 2; shl.b64 %rd19, %rd19, 1;\n\
         \x20   add.u64 %rd20, %rd3, %rd19; ld.global.b16 %h1, [%rd20]; cvt.f32.f16 %f_scg, %h1;\n\
         \x20   add.u64 %rd20, %rd28, %rd19; ld.global.b16 %h2, [%rd20]; cvt.f32.f16 %f_mng, %h2;\n\
         \x20   add.u64 %rd20, %rd5, %rd19; ld.global.b16 %h3, [%rd20]; cvt.f32.f16 %f_scu, %h3;\n\
         \x20   add.u64 %rd20, %rd29, %rd19; ld.global.b16 %h4, [%rd20]; cvt.f32.f16 %f_mnu, %h4;\n\
         \x20   shl.b64 %rd26, %rd16, 5;"
    );
    emit_q4_unpack8_scaled(out, "%r_wg", "%f_scg", Some("%f_mng"));
    emit_t4_accum8(
        out,
        ["%rd_x0", "%rd_x1", "%rd_x2", "%rd_x3"],
        "%rd26",
        ["%p6", "%p7", "%p8"],
        ["%fag0", "%fag1", "%fag2", "%fag3"],
        "Q4KGUG",
    );
    emit_q4_unpack8_scaled(out, "%r_wu", "%f_scu", Some("%f_mnu"));
    emit_t4_accum8(
        out,
        ["%rd_x0", "%rd_x1", "%rd_x2", "%rd_x3"],
        "%rd26",
        ["%p6", "%p7", "%p8"],
        ["%fau0", "%fau1", "%fau2", "%fau3"],
        "Q4KGUU",
    );
    let _ = writeln!(out, "    add.u64 %rd16, %rd16, 128;\n    bra L_Q4KGUM_LOOP;\nL_Q4KGUM_RED:");
    for a in ["%fag0", "%fag1", "%fag2", "%fag3", "%fau0", "%fau1", "%fau2", "%fau3"] {
        emit_warp_shfl_sum(out, a);
    }
    let _ = writeln!(
        out,
        "    and.b32 %r3, %r2, 31; setp.ne.u32 %p3, %r3, 0; @%p3 bra L_Q4KGUM_SYNC;\n\
         \x20   shr.u32 %r4, %r2, 5; cvt.u64.u32 %rd18, %r4; shl.b64 %rd18, %rd18, 2;\n\
         \x20   mov.u64 %rd19, smem; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   st.shared.f32 [%rd19], %fag0; st.shared.f32 [%rd19+16], %fag1; st.shared.f32 [%rd19+32], %fag2; st.shared.f32 [%rd19+48], %fag3;\n\
         \x20   st.shared.f32 [%rd19+64], %fau0; st.shared.f32 [%rd19+80], %fau1; st.shared.f32 [%rd19+96], %fau2; st.shared.f32 [%rd19+112], %fau3;\n\
         L_Q4KGUM_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p4, %r2, 0; @%p4 bra L_Q4KGUM_DONE;\n\
         \x20   shl.b64 %rd25, %rd8, 2;\n\
         \x20   mul.lo.u64 %rd20, %rd13, %rd8; add.u64 %rd20, %rd20, %rd12; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd6, %rd20;"
    );
    for (row, pred) in [(0usize, None), (1, Some("%p6")), (2, Some("%p7")), (3, Some("%p8"))] {
        if let Some(pr) = pred {
            let _ = writeln!(out, "    @!{pr} bra L_Q4KGUM_DONE;\n    add.u64 %rd20, %rd20, %rd25;");
        }
        let goff = row * 16;
        let uoff = 64 + row * 16;
        let _ = writeln!(
            out,
            "    ld.shared.f32 %f10, [smem+{goff}]; ld.shared.f32 %f11, [smem+{}]; ld.shared.f32 %f12, [smem+{}]; ld.shared.f32 %f13, [smem+{}];\n\
             \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f14, %f10, %f12;\n\
             \x20   ld.shared.f32 %f10, [smem+{uoff}]; ld.shared.f32 %f11, [smem+{}]; ld.shared.f32 %f12, [smem+{}]; ld.shared.f32 %f13, [smem+{}];\n\
             \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f15, %f10, %f12;\n\
             \x20   neg.f32 %f16, %f14; mul.f32 %f16, %f16, 0f3FB8AA3B; ex2.approx.f32 %f16, %f16;\n\
             \x20   add.f32 %f16, %f16, 0f3F800000; div.rn.f32 %f17, %f14, %f16; mul.f32 %f17, %f17, %f15;\n\
             \x20   st.global.f32 [%rd20], %f17;",
            goff + 4,
            goff + 8,
            goff + 12,
            uoff + 4,
            uoff + 8,
            uoff + 12
        );
    }
    let _ = writeln!(out, "L_Q4KGUM_DONE:\n    ret;\n}}\n");
}

/// Emits 128-thread vectorized PTX 8.0 (`sm_80`) fused asymmetric `Q4_K` Q + K + V decode GEMV.
fn emit_ptx_q4_k_qkv_gemv(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_wq, .param .u64 p_sq, .param .u64 p_mq,\n\
         \x20   .param .u64 p_wk, .param .u64 p_sk, .param .u64 p_mk,\n\
         \x20   .param .u64 p_wv, .param .u64 p_sv, .param .u64 p_mv,\n\
         \x20   .param .u64 p_x, .param .u64 p_qo, .param .u64 p_ko, .param .u64 p_vo,\n\
         \x20   .param .u64 p_mq_dim, .param .u64 p_mkv_dim, .param .u64 p_k, .param .u64 p_wcols, .param .u64 p_scols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem[12];\n\
         \x20   .reg .pred %p<7>;\n\
         \x20   .reg .b16 %h<7>;\n\
         \x20   .reg .b32 %r<8>, %r_wq, %r_wk, %r_wv, %r_n;\n\
         \x20   .reg .b64 %rd<32>;\n\
         \x20   .reg .f32 %f<16>, %f_dot, %f_q, %f_xs, %f_scq, %f_mnq, %f_sck, %f_mnk, %f_scv, %f_mnv, %f_aq, %f_ak, %f_av;\n\
         \x20   ld.param.u64 %rd1, [p_wq]; ld.param.u64 %rd2, [p_sq]; ld.param.u64 %rd28, [p_mq];\n\
         \x20   ld.param.u64 %rd3, [p_wk]; ld.param.u64 %rd4, [p_sk]; ld.param.u64 %rd29, [p_mk];\n\
         \x20   ld.param.u64 %rd5, [p_wv]; ld.param.u64 %rd6, [p_sv]; ld.param.u64 %rd30, [p_mv];\n\
         \x20   ld.param.u64 %rd7, [p_x]; ld.param.u64 %rd8, [p_qo]; ld.param.u64 %rd9, [p_ko]; ld.param.u64 %rd10, [p_vo];\n\
         \x20   ld.param.u64 %rd11, [p_mq_dim]; ld.param.u64 %rd12, [p_mkv_dim]; ld.param.u64 %rd13, [p_k];\n\
         \x20   ld.param.u64 %rd14, [p_wcols]; ld.param.u64 %rd15, [p_scols];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd16, %r1;\n\
         \x20   setp.ge.u64 %p1, %rd16, %rd11; @%p1 bra L_Q4KQKV_DONE;\n\
         \x20   setp.lt.u64 %p6, %rd16, %rd12;\n\
         \x20   mul.lo.u64 %rd17, %rd16, %rd14;\n\
         \x20   add.u64 %rd1, %rd1, %rd17; add.u64 %rd3, %rd3, %rd17; add.u64 %rd5, %rd5, %rd17;\n\
         \x20   mul.lo.u64 %rd17, %rd16, %rd15; shl.b64 %rd17, %rd17, 1;\n\
         \x20   add.u64 %rd2, %rd2, %rd17; add.u64 %rd28, %rd28, %rd17;\n\
         \x20   add.u64 %rd4, %rd4, %rd17; add.u64 %rd29, %rd29, %rd17;\n\
         \x20   add.u64 %rd6, %rd6, %rd17; add.u64 %rd30, %rd30, %rd17;\n\
         \x20   shr.u64 %rd18, %rd13, 3;\n\
         \x20   mov.u32 %r2, %tid.x; cvt.u64.u32 %rd19, %r2;\n\
         \x20   mov.f32 %f_aq, 0f00000000; mov.f32 %f_ak, 0f00000000; mov.f32 %f_av, 0f00000000;\n\
         L_Q4KQKV_LOOP:\n\
         \x20   setp.ge.u64 %p2, %rd19, %rd18; @%p2 bra L_Q4KQKV_RED;\n\
         \x20   shl.b64 %rd20, %rd19, 2;\n\
         \x20   add.u64 %rd21, %rd1, %rd20; ld.global.u32 %r_wq, [%rd21];\n\
         \x20   shr.u64 %rd22, %rd19, 2; shl.b64 %rd22, %rd22, 1;\n\
         \x20   add.u64 %rd23, %rd2, %rd22; ld.global.b16 %h1, [%rd23]; cvt.f32.f16 %f_scq, %h1;\n\
         \x20   add.u64 %rd23, %rd28, %rd22; ld.global.b16 %h4, [%rd23]; cvt.f32.f16 %f_mnq, %h4;\n\
         \x20   shl.b64 %rd24, %rd19, 5; add.u64 %rd24, %rd7, %rd24;\n\
         \x20   ld.global.v4.f32 {{%f1, %f2, %f3, %f4}}, [%rd24];\n\
         \x20   ld.global.v4.f32 {{%f5, %f6, %f7, %f8}}, [%rd24+16];"
    );
    emit_q4k_u32_dot8(
        out,
        "%r_wq",
        "%f_scq",
        "%f_mnq",
        "%f_aq",
        ["%f1", "%f2", "%f3", "%f4", "%f5", "%f6", "%f7", "%f8"],
    );
    let _ = writeln!(
        out,
        "    @!%p6 bra L_Q4KQKV_NEXT;\n\
         \x20   add.u64 %rd21, %rd3, %rd20; ld.global.u32 %r_wk, [%rd21];\n\
         \x20   add.u64 %rd21, %rd5, %rd20; ld.global.u32 %r_wv, [%rd21];\n\
         \x20   add.u64 %rd23, %rd4, %rd22; ld.global.b16 %h2, [%rd23]; cvt.f32.f16 %f_sck, %h2;\n\
         \x20   add.u64 %rd23, %rd29, %rd22; ld.global.b16 %h5, [%rd23]; cvt.f32.f16 %f_mnk, %h5;\n\
         \x20   add.u64 %rd23, %rd6, %rd22; ld.global.b16 %h3, [%rd23]; cvt.f32.f16 %f_scv, %h3;\n\
         \x20   add.u64 %rd23, %rd30, %rd22; ld.global.b16 %h6, [%rd23]; cvt.f32.f16 %f_mnv, %h6;"
    );
    emit_q4k_u32_dot8(
        out,
        "%r_wk",
        "%f_sck",
        "%f_mnk",
        "%f_ak",
        ["%f1", "%f2", "%f3", "%f4", "%f5", "%f6", "%f7", "%f8"],
    );
    emit_q4k_u32_dot8(
        out,
        "%r_wv",
        "%f_scv",
        "%f_mnv",
        "%f_av",
        ["%f1", "%f2", "%f3", "%f4", "%f5", "%f6", "%f7", "%f8"],
    );
    let _ = writeln!(out, "L_Q4KQKV_NEXT:\n    add.u64 %rd19, %rd19, 128;\n    bra L_Q4KQKV_LOOP;\nL_Q4KQKV_RED:");
    emit_warp_shfl_sum(out, "%f_aq");
    emit_warp_shfl_sum(out, "%f_ak");
    emit_warp_shfl_sum(out, "%f_av");
    let _ = writeln!(
        out,
        "    and.b32 %r3, %r2, 31; setp.ne.u32 %p3, %r3, 0; @%p3 bra L_Q4KQKV_SYNC;\n\
         \x20   shr.u32 %r4, %r2, 5; cvt.u64.u32 %rd25, %r4; shl.b64 %rd25, %rd25, 2;\n\
         \x20   mov.u64 %rd26, smem; add.u64 %rd26, %rd26, %rd25;\n\
         \x20   st.shared.f32 [%rd26], %f_aq; st.shared.f32 [%rd26+16], %f_ak; st.shared.f32 [%rd26+32], %f_av;\n\
         L_Q4KQKV_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p4, %r2, 0; @%p4 bra L_Q4KQKV_DONE;\n\
         \x20   shl.b64 %rd27, %rd16, 2;\n\
         \x20   ld.shared.f32 %f10, [smem]; ld.shared.f32 %f11, [smem+4];\n\
         \x20   ld.shared.f32 %f12, [smem+8]; ld.shared.f32 %f13, [smem+12];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f_aq, %f10, %f12;\n\
         \x20   add.u64 %rd25, %rd8, %rd27; st.global.f32 [%rd25], %f_aq;\n\
         \x20   @!%p6 bra L_Q4KQKV_DONE;\n\
         \x20   ld.shared.f32 %f10, [smem+16]; ld.shared.f32 %f11, [smem+20];\n\
         \x20   ld.shared.f32 %f12, [smem+24]; ld.shared.f32 %f13, [smem+28];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f_ak, %f10, %f12;\n\
         \x20   add.u64 %rd25, %rd9, %rd27; st.global.f32 [%rd25], %f_ak;\n\
         \x20   ld.shared.f32 %f10, [smem+32]; ld.shared.f32 %f11, [smem+36];\n\
         \x20   ld.shared.f32 %f12, [smem+40]; ld.shared.f32 %f13, [smem+44];\n\
         \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f_av, %f10, %f12;\n\
         \x20   add.u64 %rd25, %rd10, %rd27; st.global.f32 [%rd25], %f_av;\n\
         L_Q4KQKV_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits 128-thread 4-row weight-reusing PTX 8.0 (`sm_80`) fused asymmetric `Q4_K` Q + K + V batched GEMM.
fn emit_ptx_q4_k_qkv_gemm(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_wq, .param .u64 p_sq, .param .u64 p_mq,\n\
         \x20   .param .u64 p_wk, .param .u64 p_sk, .param .u64 p_mk,\n\
         \x20   .param .u64 p_wv, .param .u64 p_sv, .param .u64 p_mv,\n\
         \x20   .param .u64 p_qo, .param .u64 p_ko, .param .u64 p_vo,\n\
         \x20   .param .u64 p_t, .param .u64 p_mq_dim, .param .u64 p_mkv_dim, .param .u64 p_k, .param .u64 p_wcols, .param .u64 p_scols\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 smem[48];\n\
         \x20   .reg .pred %p<11>;\n\
         \x20   .reg .b16 %h<7>;\n\
         \x20   .reg .b32 %r<8>, %r_wq, %r_wk, %r_wv, %r_n;\n\
         \x20   .reg .b64 %rd<37>, %rd_x<4>, %rd_xt;\n\
         \x20   .reg .f32 %f<16>, %fw<8>, %f_scq, %f_mnq, %f_sck, %f_mnk, %f_scv, %f_mnv, %faq<4>, %fak<4>, %fav<4>;\n\
         \x20   ld.param.u64 %rd1, [p_x];\n\
         \x20   ld.param.u64 %rd2, [p_wq]; ld.param.u64 %rd3, [p_sq]; ld.param.u64 %rd34, [p_mq];\n\
         \x20   ld.param.u64 %rd4, [p_wk]; ld.param.u64 %rd5, [p_sk]; ld.param.u64 %rd35, [p_mk];\n\
         \x20   ld.param.u64 %rd6, [p_wv]; ld.param.u64 %rd7, [p_sv]; ld.param.u64 %rd36, [p_mv];\n\
         \x20   ld.param.u64 %rd8, [p_qo]; ld.param.u64 %rd9, [p_ko]; ld.param.u64 %rd10, [p_vo];\n\
         \x20   ld.param.u64 %rd11, [p_t]; ld.param.u64 %rd12, [p_mq_dim]; ld.param.u64 %rd13, [p_mkv_dim];\n\
         \x20   ld.param.u64 %rd14, [p_k]; ld.param.u64 %rd15, [p_wcols]; ld.param.u64 %rd16, [p_scols];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd17, %r1;\n\
         \x20   mov.u32 %r5, %ctaid.y; cvt.u64.u32 %rd18, %r5; shl.b64 %rd18, %rd18, 2;\n\
         \x20   setp.ge.u64 %p1, %rd17, %rd12; @%p1 bra L_Q4KQKVM_DONE;\n\
         \x20   setp.ge.u64 %p5, %rd18, %rd11; @%p5 bra L_Q4KQKVM_DONE;\n\
         \x20   setp.lt.u64 %p9, %rd17, %rd13;\n\
         \x20   add.u64 %rd21, %rd18, 1; setp.lt.u64 %p6, %rd21, %rd11;\n\
         \x20   add.u64 %rd22, %rd18, 2; setp.lt.u64 %p7, %rd22, %rd11;\n\
         \x20   add.u64 %rd23, %rd18, 3; setp.lt.u64 %p8, %rd23, %rd11;\n\
         \x20   shl.b64 %rd24, %rd14, 2;\n\
         \x20   mul.lo.u64 %rd19, %rd18, %rd24; add.u64 %rd_x0, %rd1, %rd19;\n\
         \x20   add.u64 %rd_x1, %rd_x0, %rd24; add.u64 %rd_x2, %rd_x1, %rd24; add.u64 %rd_x3, %rd_x2, %rd24;\n\
         \x20   mul.lo.u64 %rd19, %rd17, %rd15;\n\
         \x20   add.u64 %rd2, %rd2, %rd19; add.u64 %rd4, %rd4, %rd19; add.u64 %rd6, %rd6, %rd19;\n\
         \x20   mul.lo.u64 %rd19, %rd17, %rd16; shl.b64 %rd19, %rd19, 1;\n\
         \x20   add.u64 %rd3, %rd3, %rd19; add.u64 %rd34, %rd34, %rd19;\n\
         \x20   add.u64 %rd5, %rd5, %rd19; add.u64 %rd35, %rd35, %rd19;\n\
         \x20   add.u64 %rd7, %rd7, %rd19; add.u64 %rd36, %rd36, %rd19;\n\
         \x20   shr.u64 %rd20, %rd14, 3;\n\
         \x20   mov.u32 %r2, %tid.x; cvt.u64.u32 %rd25, %r2;\n\
         \x20   mov.f32 %faq0, 0f00000000; mov.f32 %faq1, 0f00000000; mov.f32 %faq2, 0f00000000; mov.f32 %faq3, 0f00000000;\n\
         \x20   mov.f32 %fak0, 0f00000000; mov.f32 %fak1, 0f00000000; mov.f32 %fak2, 0f00000000; mov.f32 %fak3, 0f00000000;\n\
         \x20   mov.f32 %fav0, 0f00000000; mov.f32 %fav1, 0f00000000; mov.f32 %fav2, 0f00000000; mov.f32 %fav3, 0f00000000;\n\
         L_Q4KQKVM_LOOP:\n\
         \x20   setp.ge.u64 %p2, %rd25, %rd20; @%p2 bra L_Q4KQKVM_RED;\n\
         \x20   shl.b64 %rd26, %rd25, 2;\n\
         \x20   add.u64 %rd27, %rd2, %rd26; ld.global.u32 %r_wq, [%rd27];\n\
         \x20   shr.u64 %rd28, %rd25, 2; shl.b64 %rd28, %rd28, 1;\n\
         \x20   add.u64 %rd29, %rd3, %rd28; ld.global.b16 %h1, [%rd29]; cvt.f32.f16 %f_scq, %h1;\n\
         \x20   add.u64 %rd29, %rd34, %rd28; ld.global.b16 %h4, [%rd29]; cvt.f32.f16 %f_mnq, %h4;\n\
         \x20   shl.b64 %rd30, %rd25, 5;"
    );
    emit_q4_unpack8_scaled(out, "%r_wq", "%f_scq", Some("%f_mnq"));
    emit_t4_accum8(
        out,
        ["%rd_x0", "%rd_x1", "%rd_x2", "%rd_x3"],
        "%rd30",
        ["%p6", "%p7", "%p8"],
        ["%faq0", "%faq1", "%faq2", "%faq3"],
        "Q4KQKVQ",
    );
    let _ = writeln!(
        out,
        "    @!%p9 bra L_Q4KQKVM_NEXT;\n\
         \x20   add.u64 %rd27, %rd4, %rd26; ld.global.u32 %r_wk, [%rd27];\n\
         \x20   add.u64 %rd27, %rd6, %rd26; ld.global.u32 %r_wv, [%rd27];\n\
         \x20   add.u64 %rd29, %rd5, %rd28; ld.global.b16 %h2, [%rd29]; cvt.f32.f16 %f_sck, %h2;\n\
         \x20   add.u64 %rd29, %rd35, %rd28; ld.global.b16 %h5, [%rd29]; cvt.f32.f16 %f_mnk, %h5;\n\
         \x20   add.u64 %rd29, %rd7, %rd28; ld.global.b16 %h3, [%rd29]; cvt.f32.f16 %f_scv, %h3;\n\
         \x20   add.u64 %rd29, %rd36, %rd28; ld.global.b16 %h6, [%rd29]; cvt.f32.f16 %f_mnv, %h6;"
    );
    emit_q4_unpack8_scaled(out, "%r_wk", "%f_sck", Some("%f_mnk"));
    emit_t4_accum8(
        out,
        ["%rd_x0", "%rd_x1", "%rd_x2", "%rd_x3"],
        "%rd30",
        ["%p6", "%p7", "%p8"],
        ["%fak0", "%fak1", "%fak2", "%fak3"],
        "Q4KQKVK",
    );
    emit_q4_unpack8_scaled(out, "%r_wv", "%f_scv", Some("%f_mnv"));
    emit_t4_accum8(
        out,
        ["%rd_x0", "%rd_x1", "%rd_x2", "%rd_x3"],
        "%rd30",
        ["%p6", "%p7", "%p8"],
        ["%fav0", "%fav1", "%fav2", "%fav3"],
        "Q4KQKVV",
    );
    let _ = writeln!(out, "L_Q4KQKVM_NEXT:\n    add.u64 %rd25, %rd25, 128;\n    bra L_Q4KQKVM_LOOP;\nL_Q4KQKVM_RED:");
    for a in [
        "%faq0", "%faq1", "%faq2", "%faq3", "%fak0", "%fak1", "%fak2", "%fak3", "%fav0", "%fav1",
        "%fav2", "%fav3",
    ] {
        emit_warp_shfl_sum(out, a);
    }
    let _ = writeln!(
        out,
        "    and.b32 %r3, %r2, 31; setp.ne.u32 %p3, %r3, 0; @%p3 bra L_Q4KQKVM_SYNC;\n\
         \x20   shr.u32 %r4, %r2, 5; cvt.u64.u32 %rd27, %r4; shl.b64 %rd27, %rd27, 2;\n\
         \x20   mov.u64 %rd28, smem; add.u64 %rd28, %rd28, %rd27;\n\
         \x20   st.shared.f32 [%rd28], %faq0; st.shared.f32 [%rd28+16], %faq1; st.shared.f32 [%rd28+32], %faq2; st.shared.f32 [%rd28+48], %faq3;\n\
         \x20   st.shared.f32 [%rd28+64], %fak0; st.shared.f32 [%rd28+80], %fak1; st.shared.f32 [%rd28+96], %fak2; st.shared.f32 [%rd28+112], %fak3;\n\
         \x20   st.shared.f32 [%rd28+128], %fav0; st.shared.f32 [%rd28+144], %fav1; st.shared.f32 [%rd28+160], %fav2; st.shared.f32 [%rd28+176], %fav3;\n\
         L_Q4KQKVM_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p4, %r2, 0; @%p4 bra L_Q4KQKVM_DONE;\n\
         \x20   shl.b64 %rd31, %rd12, 2;\n\
         \x20   mul.lo.u64 %rd29, %rd18, %rd12; add.u64 %rd29, %rd29, %rd17; shl.b64 %rd29, %rd29, 2; add.u64 %rd29, %rd8, %rd29;"
    );
    for (row, pred) in [(0usize, None), (1, Some("%p6")), (2, Some("%p7")), (3, Some("%p8"))] {
        if let Some(pr) = pred {
            let _ = writeln!(out, "    @!{pr} bra L_Q4KQKVM_KV;\n    add.u64 %rd29, %rd29, %rd31;");
        }
        let off = row * 16;
        let _ = writeln!(
            out,
            "    ld.shared.f32 %f10, [smem+{off}]; ld.shared.f32 %f11, [smem+{}]; ld.shared.f32 %f12, [smem+{}]; ld.shared.f32 %f13, [smem+{}];\n\
             \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f14, %f10, %f12; st.global.f32 [%rd29], %f14;",
            off + 4,
            off + 8,
            off + 12
        );
    }
    let _ = writeln!(
        out,
        "L_Q4KQKVM_KV:\n\
         \x20   @!%p9 bra L_Q4KQKVM_DONE;\n\
         \x20   shl.b64 %rd32, %rd13, 2;\n\
         \x20   mul.lo.u64 %rd29, %rd18, %rd13; add.u64 %rd29, %rd29, %rd17; shl.b64 %rd29, %rd29, 2;\n\
         \x20   add.u64 %rd33, %rd10, %rd29; add.u64 %rd29, %rd9, %rd29;"
    );
    for (row, pred) in [(0usize, None), (1, Some("%p6")), (2, Some("%p7")), (3, Some("%p8"))] {
        if let Some(pr) = pred {
            let _ = writeln!(
                out,
                "    @!{pr} bra L_Q4KQKVM_DONE;\n    add.u64 %rd29, %rd29, %rd32; add.u64 %rd33, %rd33, %rd32;"
            );
        }
        let koff = 64 + row * 16;
        let voff = 128 + row * 16;
        let _ = writeln!(
            out,
            "    ld.shared.f32 %f10, [smem+{koff}]; ld.shared.f32 %f11, [smem+{}]; ld.shared.f32 %f12, [smem+{}]; ld.shared.f32 %f13, [smem+{}];\n\
             \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f14, %f10, %f12; st.global.f32 [%rd29], %f14;\n\
             \x20   ld.shared.f32 %f10, [smem+{voff}]; ld.shared.f32 %f11, [smem+{}]; ld.shared.f32 %f12, [smem+{}]; ld.shared.f32 %f13, [smem+{}];\n\
             \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f14, %f10, %f12; st.global.f32 [%rd33], %f14;",
            koff + 4,
            koff + 8,
            koff + 12,
            voff + 4,
            voff + 8,
            voff + 12
        );
    }
    let _ = writeln!(out, "L_Q4KQKVM_DONE:\n    ret;\n}}\n");
}

/// Emits 1-dispatch PTX 8.0 (`sm_80`) fused batched NeoX RoPE (Q+K) + KV-pool append across all `B` slots.
/// `grid = (b_len, max(n_heads, n_kv_heads), 1), block = (128, 1, 1)`.
fn emit_ptx_batched_rope_kv_append(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_q,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_v,\n\
         \x20   .param .u64 p_cos,\n\
         \x20   .param .u64 p_sin,\n\
         \x20   .param .u64 p_sids,\n\
         \x20   .param .u64 p_pos,\n\
         \x20   .param .u64 p_qrot,\n\
         \x20   .param .u64 p_kpool,\n\
         \x20   .param .u64 p_vpool,\n\
         \x20   .param .u64 p_b,\n\
         \x20   .param .u64 p_nh,\n\
         \x20   .param .u64 p_nkvh,\n\
         \x20   .param .u64 p_hd,\n\
         \x20   .param .u64 p_maxslots,\n\
         \x20   .param .u64 p_maxseq\n\
         ) {{\n\
         \x20   .reg .pred %p<8>;\n\
         \x20   .reg .b32 %r<6>;\n\
         \x20   .reg .b64 %rd<36>;\n\
         \x20   .reg .f32 %f<12>;\n\
         \x20   ld.param.u64 %rd1, [p_q];\n\
         \x20   ld.param.u64 %rd2, [p_k];\n\
         \x20   ld.param.u64 %rd3, [p_v];\n\
         \x20   ld.param.u64 %rd4, [p_cos];\n\
         \x20   ld.param.u64 %rd5, [p_sin];\n\
         \x20   ld.param.u64 %rd6, [p_sids];\n\
         \x20   ld.param.u64 %rd7, [p_pos];\n\
         \x20   ld.param.u64 %rd8, [p_qrot];\n\
         \x20   ld.param.u64 %rd9, [p_kpool];\n\
         \x20   ld.param.u64 %rd10, [p_vpool];\n\
         \x20   ld.param.u64 %rd11, [p_b];\n\
         \x20   ld.param.u64 %rd12, [p_nh];\n\
         \x20   ld.param.u64 %rd13, [p_nkvh];\n\
         \x20   ld.param.u64 %rd14, [p_hd];\n\
         \x20   ld.param.u64 %rd15, [p_maxslots];\n\
         \x20   ld.param.u64 %rd16, [p_maxseq];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd17, %r1;\n\
         \x20   mov.u32 %r2, %ctaid.y; cvt.u64.u32 %rd18, %r2;\n\
         \x20   setp.ge.u64 %p1, %rd17, %rd11; @%p1 bra L_BRK_DONE;\n\
         \x20   shl.b64 %rd19, %rd17, 2;\n\
         \x20   add.u64 %rd20, %rd6, %rd19; ld.global.s32 %r3, [%rd20]; cvt.s64.s32 %rd21, %r3;\n\
         \x20   add.u64 %rd20, %rd7, %rd19; ld.global.s32 %r4, [%rd20]; cvt.s64.s32 %rd22, %r4;\n\
         \x20   setp.ge.u64 %p2, %rd21, %rd15; @%p2 bra L_BRK_DONE;\n\
         \x20   setp.ge.u64 %p3, %rd22, %rd16; @%p3 bra L_BRK_DONE;\n\
         \x20   shr.u64 %rd23, %rd14, 1;\n\
         \x20   setp.lt.u64 %p4, %rd18, %rd12;\n\
         \x20   setp.lt.u64 %p5, %rd18, %rd13;\n\
         \x20   mul.lo.u64 %rd24, %rd22, %rd23; shl.b64 %rd24, %rd24, 2;\n\
         \x20   add.u64 %rd4, %rd4, %rd24; add.u64 %rd5, %rd5, %rd24;\n\
         \x20   mul.lo.u64 %rd25, %rd17, %rd12; add.u64 %rd25, %rd25, %rd18; mul.lo.u64 %rd25, %rd25, %rd14; shl.b64 %rd25, %rd25, 2;\n\
         \x20   add.u64 %rd1, %rd1, %rd25; add.u64 %rd8, %rd8, %rd25;\n\
         \x20   mul.lo.u64 %rd26, %rd17, %rd13; add.u64 %rd26, %rd26, %rd18; mul.lo.u64 %rd26, %rd26, %rd14; shl.b64 %rd26, %rd26, 2;\n\
         \x20   add.u64 %rd2, %rd2, %rd26; add.u64 %rd3, %rd3, %rd26;\n\
         \x20   mul.lo.u64 %rd27, %rd21, %rd13; add.u64 %rd27, %rd27, %rd18;\n\
         \x20   mul.lo.u64 %rd27, %rd27, %rd16; add.u64 %rd27, %rd27, %rd22;\n\
         \x20   mul.lo.u64 %rd27, %rd27, %rd14; shl.b64 %rd27, %rd27, 2;\n\
         \x20   add.u64 %rd9, %rd9, %rd27; add.u64 %rd10, %rd10, %rd27;\n\
         \x20   shl.b64 %rd28, %rd23, 2;\n\
         \x20   mov.u32 %r5, %tid.x; cvt.u64.u32 %rd29, %r5;\n\
         L_BRK_LOOP:\n\
         \x20   setp.ge.u64 %p6, %rd29, %rd23; @%p6 bra L_BRK_DONE;\n\
         \x20   shl.b64 %rd30, %rd29, 2;\n\
         \x20   add.u64 %rd31, %rd30, %rd28;\n\
         \x20   add.u64 %rd32, %rd4, %rd30; ld.global.f32 %f1, [%rd32];\n\
         \x20   add.u64 %rd32, %rd5, %rd30; ld.global.f32 %f2, [%rd32];\n\
         \x20   neg.f32 %f3, %f2;\n\
         \x20   @!%p4 bra L_BRK_KV;\n\
         \x20   add.u64 %rd33, %rd1, %rd30; ld.global.f32 %f4, [%rd33];\n\
         \x20   add.u64 %rd33, %rd1, %rd31; ld.global.f32 %f5, [%rd33];\n\
         \x20   mul.f32 %f6, %f4, %f1; fma.rn.f32 %f6, %f5, %f3, %f6;\n\
         \x20   mul.f32 %f7, %f4, %f2; fma.rn.f32 %f7, %f5, %f1, %f7;\n\
         \x20   add.u64 %rd34, %rd8, %rd30; st.global.f32 [%rd34], %f6;\n\
         \x20   add.u64 %rd34, %rd8, %rd31; st.global.f32 [%rd34], %f7;\n\
         L_BRK_KV:\n\
         \x20   @!%p5 bra L_BRK_NEXT;\n\
         \x20   add.u64 %rd33, %rd2, %rd30; ld.global.f32 %f4, [%rd33];\n\
         \x20   add.u64 %rd33, %rd2, %rd31; ld.global.f32 %f5, [%rd33];\n\
         \x20   mul.f32 %f6, %f4, %f1; fma.rn.f32 %f6, %f5, %f3, %f6;\n\
         \x20   mul.f32 %f7, %f4, %f2; fma.rn.f32 %f7, %f5, %f1, %f7;\n\
         \x20   add.u64 %rd34, %rd9, %rd30; st.global.f32 [%rd34], %f6;\n\
         \x20   add.u64 %rd34, %rd9, %rd31; st.global.f32 [%rd34], %f7;\n\
         \x20   add.u64 %rd33, %rd3, %rd30; ld.global.f32 %f8, [%rd33];\n\
         \x20   add.u64 %rd33, %rd3, %rd31; ld.global.f32 %f9, [%rd33];\n\
         \x20   add.u64 %rd34, %rd10, %rd30; st.global.f32 [%rd34], %f8;\n\
         \x20   add.u64 %rd34, %rd10, %rd31; st.global.f32 [%rd34], %f9;\n\
         L_BRK_NEXT:\n\
         \x20   add.u64 %rd29, %rd29, 128;\n\
         \x20   bra L_BRK_LOOP;\n\
         L_BRK_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits 1-dispatch warp-parallel shared-mem PTX 8.0 (`sm_80`) batched GQA FlashAttention-2 decode.
/// `grid = (n_heads, b_len, 1), block = (32, 1, 1)`, supports any `head_dim <= 256`.
fn emit_ptx_batched_flash_attn_gqa_decode(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_q,\n\
         \x20   .param .u64 p_kpool,\n\
         \x20   .param .u64 p_vpool,\n\
         \x20   .param .u64 p_sids,\n\
         \x20   .param .u64 p_pos,\n\
         \x20   .param .u64 p_att,\n\
         \x20   .param .u64 p_b,\n\
         \x20   .param .u64 p_nh,\n\
         \x20   .param .u64 p_nkvh,\n\
         \x20   .param .u64 p_kvg,\n\
         \x20   .param .u64 p_hd,\n\
         \x20   .param .u64 p_maxslots,\n\
         \x20   .param .u64 p_maxseq,\n\
         \x20   .param .f32 p_scale\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 s_q[256];\n\
         \x20   .shared .align 4 .f32 s_o[256];\n\
         \x20   .reg .pred %p<10>;\n\
         \x20   .reg .b32 %r<8>;\n\
         \x20   .reg .b64 %rd<34>;\n\
         \x20   .reg .f32 %f<18>;\n\
         \x20   ld.param.u64 %rd1, [p_q];\n\
         \x20   ld.param.u64 %rd2, [p_kpool];\n\
         \x20   ld.param.u64 %rd3, [p_vpool];\n\
         \x20   ld.param.u64 %rd29, [p_sids];\n\
         \x20   ld.param.u64 %rd30, [p_pos];\n\
         \x20   ld.param.u64 %rd4, [p_att];\n\
         \x20   ld.param.u64 %rd6, [p_b];\n\
         \x20   ld.param.u64 %rd5, [p_nh];\n\
         \x20   ld.param.u64 %rd31, [p_nkvh];\n\
         \x20   ld.param.u64 %rd9, [p_kvg];\n\
         \x20   ld.param.u64 %rd7, [p_hd];\n\
         \x20   ld.param.u64 %rd32, [p_maxslots];\n\
         \x20   ld.param.u64 %rd8, [p_maxseq];\n\
         \x20   ld.param.f32 %f1, [p_scale];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd11, %r1;\n\
         \x20   mov.u32 %r2, %ctaid.y; cvt.u64.u32 %rd12, %r2;\n\
         \x20   setp.ge.u64 %p1, %rd11, %rd5; @%p1 bra L_BFA_DONE;\n\
         \x20   setp.ge.u64 %p2, %rd12, %rd6; @%p2 bra L_BFA_DONE;\n\
         \x20   shl.b64 %rd33, %rd12, 2;\n\
         \x20   add.u64 %rd27, %rd29, %rd33; ld.global.s32 %r4, [%rd27]; cvt.s64.s32 %rd27, %r4;\n\
         \x20   add.u64 %rd28, %rd30, %rd33; ld.global.s32 %r5, [%rd28]; cvt.s64.s32 %rd28, %r5;\n\
         \x20   setp.ge.u64 %p8, %rd27, %rd32; @%p8 bra L_BFA_DONE;\n\
         \x20   setp.ge.u64 %p9, %rd28, %rd8;  @%p9 bra L_BFA_DONE;\n\
         \x20   add.u64 %rd10, %rd28, 1;\n\
         \x20   div.u64 %rd13, %rd11, %rd9;\n\
         \x20   mul.lo.u64 %rd14, %rd12, %rd5; add.u64 %rd14, %rd14, %rd11; mul.lo.u64 %rd14, %rd14, %rd7; shl.b64 %rd14, %rd14, 2;\n\
         \x20   add.u64 %rd1, %rd1, %rd14;\n\
         \x20   add.u64 %rd4, %rd4, %rd14;\n\
         \x20   mul.lo.u64 %rd15, %rd27, %rd31; add.u64 %rd15, %rd15, %rd13;\n\
         \x20   mul.lo.u64 %rd15, %rd15, %rd8; mul.lo.u64 %rd15, %rd15, %rd7; shl.b64 %rd15, %rd15, 2;\n\
         \x20   add.u64 %rd2, %rd2, %rd15;\n\
         \x20   add.u64 %rd3, %rd3, %rd15;\n\
         \x20   mov.u32 %r3, %tid.x;\n\
         \x20   mov.u64 %rd16, s_q;\n\
         \x20   mov.u64 %rd17, s_o;\n\
         \x20   cvt.u64.u32 %rd18, %r3;\n\
         L_BFA_LOADQ:\n\
         \x20   setp.ge.u64 %p3, %rd18, %rd7; @%p3 bra L_BFA_J0;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd1, %rd19; ld.global.f32 %f2, [%rd20];\n\
         \x20   add.u64 %rd21, %rd16, %rd19; st.shared.f32 [%rd21], %f2;\n\
         \x20   add.u64 %rd20, %rd3, %rd19; ld.global.f32 %f3, [%rd20];\n\
         \x20   add.u64 %rd21, %rd17, %rd19; st.shared.f32 [%rd21], %f3;\n\
         \x20   add.u64 %rd18, %rd18, 32;\n\
         \x20   bra L_BFA_LOADQ;\n\
         L_BFA_J0:\n\
         \x20   bar.sync 0;\n\
         \x20   mov.f32 %f4, 0f00000000;\n\
         \x20   cvt.u64.u32 %rd18, %r3;\n\
         L_BFA_DOT0:\n\
         \x20   setp.ge.u64 %p3, %rd18, %rd7; @%p3 bra L_BFA_RED0;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd16, %rd19; ld.shared.f32 %f2, [%rd20];\n\
         \x20   add.u64 %rd21, %rd2, %rd19; ld.global.f32 %f3, [%rd21];\n\
         \x20   fma.rn.f32 %f4, %f2, %f3, %f4;\n\
         \x20   add.u64 %rd18, %rd18, 32;\n\
         \x20   bra L_BFA_DOT0;\n\
         L_BFA_RED0:\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   mul.f32 %f6, %f4, %f1;\n\
         \x20   mov.f32 %f7, 0f3F800000;\n\
         \x20   mov.u64 %rd22, 1;\n\
         \x20   shl.b64 %rd23, %rd7, 2;\n\
         L_BFA_JLOOP:\n\
         \x20   setp.ge.u64 %p4, %rd22, %rd10; @%p4 bra L_BFA_NORM;\n\
         \x20   mul.lo.u64 %rd24, %rd22, %rd23;\n\
         \x20   add.u64 %rd25, %rd2, %rd24;\n\
         \x20   add.u64 %rd26, %rd3, %rd24;\n\
         \x20   mov.f32 %f4, 0f00000000;\n\
         \x20   cvt.u64.u32 %rd18, %r3;\n\
         L_BFA_DOTJ:\n\
         \x20   setp.ge.u64 %p5, %rd18, %rd7; @%p5 bra L_BFA_REDJ;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd16, %rd19; ld.shared.f32 %f2, [%rd20];\n\
         \x20   add.u64 %rd21, %rd25, %rd19; ld.global.f32 %f3, [%rd21];\n\
         \x20   fma.rn.f32 %f4, %f2, %f3, %f4;\n\
         \x20   add.u64 %rd18, %rd18, 32;\n\
         \x20   bra L_BFA_DOTJ;\n\
         L_BFA_REDJ:\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   mul.f32 %f8, %f4, %f1;\n\
         \x20   max.f32 %f9, %f6, %f8;\n\
         \x20   sub.f32 %f10, %f6, %f9; mul.f32 %f10, %f10, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10;\n\
         \x20   sub.f32 %f11, %f8, %f9; mul.f32 %f11, %f11, 0f3FB8AA3B; ex2.approx.f32 %f11, %f11;\n\
         \x20   fma.rn.f32 %f7, %f7, %f10, %f11;\n\
         \x20   mov.f32 %f6, %f9;\n\
         \x20   cvt.u64.u32 %rd18, %r3;\n\
         L_BFA_ACCV:\n\
         \x20   setp.ge.u64 %p6, %rd18, %rd7; @%p6 bra L_BFA_JNEXT;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd17, %rd19; ld.shared.f32 %f12, [%rd20];\n\
         \x20   add.u64 %rd21, %rd26, %rd19; ld.global.f32 %f13, [%rd21];\n\
         \x20   mul.f32 %f12, %f12, %f10;\n\
         \x20   fma.rn.f32 %f12, %f11, %f13, %f12;\n\
         \x20   st.shared.f32 [%rd20], %f12;\n\
         \x20   add.u64 %rd18, %rd18, 32;\n\
         \x20   bra L_BFA_ACCV;\n\
         L_BFA_JNEXT:\n\
         \x20   add.u64 %rd22, %rd22, 1;\n\
         \x20   bra L_BFA_JLOOP;\n\
         L_BFA_NORM:\n\
         \x20   rcp.rn.f32 %f14, %f7;\n\
         \x20   cvt.u64.u32 %rd18, %r3;\n\
         L_BFA_STORE:\n\
         \x20   setp.ge.u64 %p7, %rd18, %rd7; @%p7 bra L_BFA_DONE;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd17, %rd19; ld.shared.f32 %f15, [%rd20];\n\
         \x20   mul.f32 %f15, %f15, %f14;\n\
         \x20   add.u64 %rd21, %rd4, %rd19; st.global.f32 [%rd21], %f15;\n\
         \x20   add.u64 %rd18, %rd18, 32;\n\
         \x20   bra L_BFA_STORE;\n\
         L_BFA_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits warp-parallel shared-mem PTX 8.0 (`sm_80`) GQA Tree-Attention FlashAttention-2.
/// `grid = (heads, seq_q, 1), block = (32, 1, 1)`, supports any `head_dim <= 256`.
fn emit_ptx_flash_attn_gqa_tree(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_q,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_v,\n\
         \x20   .param .u64 p_mask,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_heads,\n\
         \x20   .param .u64 p_seq_q,\n\
         \x20   .param .u64 p_hd,\n\
         \x20   .param .u64 p_k_max_seq,\n\
         \x20   .param .u64 p_kv_groups,\n\
         \x20   .param .u64 p_past_len,\n\
         \x20   .param .f32 p_scale\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 s_q[256];\n\
         \x20   .shared .align 4 .f32 s_o[256];\n\
         \x20   .reg .pred %p<12>;\n\
         \x20   .reg .b32 %r<8>;\n\
         \x20   .reg .b64 %rd<32>;\n\
         \x20   .reg .f32 %f<18>;\n\
         \x20   ld.param.u64 %rd1, [p_q];\n\
         \x20   ld.param.u64 %rd2, [p_k];\n\
         \x20   ld.param.u64 %rd3, [p_v];\n\
         \x20   ld.param.u64 %rd27, [p_mask];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u64 %rd5, [p_heads];\n\
         \x20   ld.param.u64 %rd6, [p_seq_q];\n\
         \x20   ld.param.u64 %rd7, [p_hd];\n\
         \x20   ld.param.u64 %rd8, [p_k_max_seq];\n\
         \x20   ld.param.u64 %rd9, [p_kv_groups];\n\
         \x20   ld.param.u64 %rd10, [p_past_len];\n\
         \x20   ld.param.f32 %f1, [p_scale];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd11, %r1;\n\
         \x20   mov.u32 %r2, %ctaid.y; cvt.u64.u32 %rd12, %r2;\n\
         \x20   setp.ge.u64 %p1, %rd11, %rd5; @%p1 bra L_FT_DONE;\n\
         \x20   setp.ge.u64 %p2, %rd12, %rd6; @%p2 bra L_FT_DONE;\n\
         \x20   div.u64 %rd13, %rd11, %rd9;\n\
         \x20   mul.lo.u64 %rd14, %rd11, %rd6; add.u64 %rd14, %rd14, %rd12; mul.lo.u64 %rd14, %rd14, %rd7; shl.b64 %rd14, %rd14, 2;\n\
         \x20   add.u64 %rd1, %rd1, %rd14; add.u64 %rd4, %rd4, %rd14;\n\
         \x20   mul.lo.u64 %rd15, %rd13, %rd8; mul.lo.u64 %rd15, %rd15, %rd7; shl.b64 %rd15, %rd15, 2;\n\
         \x20   add.u64 %rd2, %rd2, %rd15; add.u64 %rd3, %rd3, %rd15;\n\
         \x20   mul.lo.u64 %rd28, %rd12, %rd6; shl.b64 %rd28, %rd28, 2; add.u64 %rd27, %rd27, %rd28;\n\
         \x20   mov.u32 %r3, %tid.x;\n\
         \x20   mov.u64 %rd16, s_q; mov.u64 %rd17, s_o;\n\
         \x20   cvt.u64.u32 %rd18, %r3;\n\
         L_FT_LOADQ:\n\
         \x20   setp.ge.u64 %p3, %rd18, %rd7; @%p3 bra L_FT_J0;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd1, %rd19; ld.global.f32 %f2, [%rd20];\n\
         \x20   add.u64 %rd21, %rd16, %rd19; st.shared.f32 [%rd21], %f2;\n\
         \x20   add.u64 %rd20, %rd3, %rd19; ld.global.f32 %f3, [%rd20];\n\
         \x20   add.u64 %rd21, %rd17, %rd19; st.shared.f32 [%rd21], %f3;\n\
         \x20   add.u64 %rd18, %rd18, 32; bra L_FT_LOADQ;\n\
         L_FT_J0:\n\
         \x20   bar.sync 0;\n\
         \x20   mov.f32 %f4, 0f00000000;\n\
         \x20   cvt.u64.u32 %rd18, %r3;\n\
         L_FT_DOT0:\n\
         \x20   setp.ge.u64 %p3, %rd18, %rd7; @%p3 bra L_FT_RED0;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd16, %rd19; ld.shared.f32 %f2, [%rd20];\n\
         \x20   add.u64 %rd21, %rd2, %rd19; ld.global.f32 %f3, [%rd21];\n\
         \x20   fma.rn.f32 %f4, %f2, %f3, %f4;\n\
         \x20   add.u64 %rd18, %rd18, 32; bra L_FT_DOT0;\n\
         L_FT_RED0:\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   mul.f32 %f6, %f4, %f1;\n\
         \x20   mov.f32 %f7, 0f3F800000;\n\
         \x20   mov.u64 %rd22, 1;\n\
         \x20   shl.b64 %rd23, %rd7, 2;\n\
         L_FT_JLOOP:\n\
         \x20   setp.ge.u64 %p4, %rd22, %rd10; @%p4 bra L_FT_TINIT;\n\
         \x20   mul.lo.u64 %rd24, %rd22, %rd23;\n\
         \x20   add.u64 %rd25, %rd2, %rd24; add.u64 %rd26, %rd3, %rd24;\n\
         \x20   mov.f32 %f4, 0f00000000; cvt.u64.u32 %rd18, %r3;\n\
         L_FT_DOTJ:\n\
         \x20   setp.ge.u64 %p5, %rd18, %rd7; @%p5 bra L_FT_REDJ;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd16, %rd19; ld.shared.f32 %f2, [%rd20];\n\
         \x20   add.u64 %rd21, %rd25, %rd19; ld.global.f32 %f3, [%rd21];\n\
         \x20   fma.rn.f32 %f4, %f2, %f3, %f4;\n\
         \x20   add.u64 %rd18, %rd18, 32; bra L_FT_DOTJ;\n\
         L_FT_REDJ:\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   mul.f32 %f8, %f4, %f1; max.f32 %f9, %f6, %f8;\n\
         \x20   sub.f32 %f10, %f6, %f9; mul.f32 %f10, %f10, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10;\n\
         \x20   sub.f32 %f11, %f8, %f9; mul.f32 %f11, %f11, 0f3FB8AA3B; ex2.approx.f32 %f11, %f11;\n\
         \x20   fma.rn.f32 %f7, %f7, %f10, %f11; mov.f32 %f6, %f9;\n\
         \x20   cvt.u64.u32 %rd18, %r3;\n\
         L_FT_ACCV:\n\
         \x20   setp.ge.u64 %p6, %rd18, %rd7; @%p6 bra L_FT_JNEXT;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd17, %rd19; ld.shared.f32 %f12, [%rd20];\n\
         \x20   add.u64 %rd21, %rd26, %rd19; ld.global.f32 %f13, [%rd21];\n\
         \x20   mul.f32 %f12, %f12, %f10; fma.rn.f32 %f12, %f11, %f13, %f12;\n\
         \x20   st.shared.f32 [%rd20], %f12;\n\
         \x20   add.u64 %rd18, %rd18, 32; bra L_FT_ACCV;\n\
         L_FT_JNEXT:\n\
         \x20   add.u64 %rd22, %rd22, 1; bra L_FT_JLOOP;\n\
         L_FT_TINIT:\n\
         \x20   mov.u64 %rd29, 0;\n\
         L_FT_TLOOP:\n\
         \x20   setp.ge.u64 %p8, %rd29, %rd6; @%p8 bra L_FT_NORM;\n\
         \x20   shl.b64 %rd30, %rd29, 2; add.u64 %rd30, %rd27, %rd30; ld.global.s32 %r4, [%rd30];\n\
         \x20   setp.eq.s32 %p9, %r4, 0; @%p9 bra L_FT_TNEXT;\n\
         \x20   add.u64 %rd31, %rd10, %rd29; mul.lo.u64 %rd24, %rd31, %rd23;\n\
         \x20   add.u64 %rd25, %rd2, %rd24; add.u64 %rd26, %rd3, %rd24;\n\
         \x20   mov.f32 %f4, 0f00000000; cvt.u64.u32 %rd18, %r3;\n\
         L_FT_TDOT:\n\
         \x20   setp.ge.u64 %p10, %rd18, %rd7; @%p10 bra L_FT_TRED;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd16, %rd19; ld.shared.f32 %f2, [%rd20];\n\
         \x20   add.u64 %rd21, %rd25, %rd19; ld.global.f32 %f3, [%rd21];\n\
         \x20   fma.rn.f32 %f4, %f2, %f3, %f4;\n\
         \x20   add.u64 %rd18, %rd18, 32; bra L_FT_TDOT;\n\
         L_FT_TRED:\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   mul.f32 %f8, %f4, %f1; max.f32 %f9, %f6, %f8;\n\
         \x20   sub.f32 %f10, %f6, %f9; mul.f32 %f10, %f10, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10;\n\
         \x20   sub.f32 %f11, %f8, %f9; mul.f32 %f11, %f11, 0f3FB8AA3B; ex2.approx.f32 %f11, %f11;\n\
         \x20   fma.rn.f32 %f7, %f7, %f10, %f11; mov.f32 %f6, %f9;\n\
         \x20   cvt.u64.u32 %rd18, %r3;\n\
         L_FT_TACCV:\n\
         \x20   setp.ge.u64 %p11, %rd18, %rd7; @%p11 bra L_FT_TNEXT;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd17, %rd19; ld.shared.f32 %f12, [%rd20];\n\
         \x20   add.u64 %rd21, %rd26, %rd19; ld.global.f32 %f13, [%rd21];\n\
         \x20   mul.f32 %f12, %f12, %f10; fma.rn.f32 %f12, %f11, %f13, %f12;\n\
         \x20   st.shared.f32 [%rd20], %f12;\n\
         \x20   add.u64 %rd18, %rd18, 32; bra L_FT_TACCV;\n\
         L_FT_TNEXT:\n\
         \x20   add.u64 %rd29, %rd29, 1; bra L_FT_TLOOP;\n\
         L_FT_NORM:\n\
         \x20   rcp.rn.f32 %f14, %f7;\n\
         \x20   cvt.u64.u32 %rd18, %r3;\n\
         L_FT_STORE:\n\
         \x20   setp.ge.u64 %p7, %rd18, %rd7; @%p7 bra L_FT_DONE;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd17, %rd19; ld.shared.f32 %f15, [%rd20];\n\
         \x20   mul.f32 %f15, %f15, %f14;\n\
         \x20   add.u64 %rd21, %rd4, %rd19; st.global.f32 [%rd21], %f15;\n\
         \x20   add.u64 %rd18, %rd18, 32; bra L_FT_STORE;\n\
         L_FT_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits 1-warp-per-block32 PTX 8.0 (`sm_80`) 4x-compressed `q8_0` KV-cache quantize + append.
/// `grid = (h_kv, t_q, n_blk), block = (32, 1, 1)`.
fn emit_ptx_kv_cache_append_q8_0_3d(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_src,\n\
         \x20   .param .u64 p_dq8,\n\
         \x20   .param .u64 p_ds,\n\
         \x20   .param .u64 p_past,\n\
         \x20   .param .u64 p_hkv,\n\
         \x20   .param .u64 p_tq,\n\
         \x20   .param .u64 p_mseq,\n\
         \x20   .param .u64 p_nblk\n\
         ) {{\n\
         \x20   .reg .pred %p<7>;\n\
         \x20   .reg .b16 %h<2>;\n\
         \x20   .reg .b32 %r<8>;\n\
         \x20   .reg .b64 %rd<20>;\n\
         \x20   .reg .f32 %f<10>;\n\
         \x20   ld.param.u64 %rd1, [p_src];\n\
         \x20   ld.param.u64 %rd2, [p_dq8];\n\
         \x20   ld.param.u64 %rd3, [p_ds];\n\
         \x20   ld.param.u64 %rd4, [p_past];\n\
         \x20   ld.param.u64 %rd5, [p_hkv];\n\
         \x20   ld.param.u64 %rd6, [p_tq];\n\
         \x20   ld.param.u64 %rd7, [p_mseq];\n\
         \x20   ld.param.u64 %rd8, [p_nblk];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd9, %r1;\n\
         \x20   mov.u32 %r2, %ctaid.y; cvt.u64.u32 %rd10, %r2;\n\
         \x20   mov.u32 %r3, %ctaid.z; cvt.u64.u32 %rd11, %r3;\n\
         \x20   setp.ge.u64 %p1, %rd9, %rd5; @%p1 bra L_KQ8_DONE;\n\
         \x20   setp.ge.u64 %p2, %rd10, %rd6; @%p2 bra L_KQ8_DONE;\n\
         \x20   setp.ge.u64 %p3, %rd11, %rd8; @%p3 bra L_KQ8_DONE;\n\
         \x20   mov.u32 %r4, %tid.x; cvt.u64.u32 %rd12, %r4;\n\
         \x20   shl.b64 %rd13, %rd8, 5;\n\
         \x20   shl.b64 %rd14, %rd11, 5; add.u64 %rd14, %rd14, %rd12;\n\
         \x20   mul.lo.u64 %rd15, %rd9, %rd6; add.u64 %rd15, %rd15, %rd10; mul.lo.u64 %rd15, %rd15, %rd13; add.u64 %rd15, %rd15, %rd14;\n\
         \x20   shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd1, %rd15;\n\
         \x20   ld.global.f32 %f1, [%rd15];\n\
         \x20   abs.f32 %f2, %f1;\n\
         \x20   shfl.sync.bfly.b32 %f3, %f2, 16, 31, 0xffffffff; max.f32 %f2, %f2, %f3;\n\
         \x20   shfl.sync.bfly.b32 %f3, %f2, 8,  31, 0xffffffff; max.f32 %f2, %f2, %f3;\n\
         \x20   shfl.sync.bfly.b32 %f3, %f2, 4,  31, 0xffffffff; max.f32 %f2, %f2, %f3;\n\
         \x20   shfl.sync.bfly.b32 %f3, %f2, 2,  31, 0xffffffff; max.f32 %f2, %f2, %f3;\n\
         \x20   shfl.sync.bfly.b32 %f3, %f2, 1,  31, 0xffffffff; max.f32 %f2, %f2, %f3;\n\
         \x20   mul.f32 %f4, %f2, 0f3C010204;\n\
         \x20   add.u64 %rd16, %rd4, %rd10;\n\
         \x20   mul.lo.u64 %rd17, %rd9, %rd7; add.u64 %rd17, %rd17, %rd16;\n\
         \x20   mul.lo.u64 %rd18, %rd17, %rd13; add.u64 %rd18, %rd18, %rd14; add.u64 %rd18, %rd2, %rd18;\n\
         \x20   mul.lo.u64 %rd19, %rd17, %rd8; add.u64 %rd19, %rd19, %rd11; shl.b64 %rd19, %rd19, 1; add.u64 %rd19, %rd3, %rd19;\n\
         \x20   setp.le.f32 %p4, %f4, 0f00000000;\n\
         \x20   @%p4 bra L_KQ8_ZERO;\n\
         \x20   setp.ne.u32 %p5, %r4, 0; @%p5 bra L_KQ8_QVAL;\n\
         \x20   cvt.rn.f16.f32 %h1, %f4; st.global.b16 [%rd19], %h1;\n\
         L_KQ8_QVAL:\n\
         \x20   div.rn.f32 %f5, %f1, %f4;\n\
         \x20   setp.ge.f32 %p6, %f5, 0f00000000;\n\
         \x20   selp.f32 %f6, 0f3F000000, 0fBF000000, %p6;\n\
         \x20   add.f32 %f5, %f5, %f6;\n\
         \x20   cvt.rzi.s32.f32 %r5, %f5;\n\
         \x20   min.s32 %r5, %r5, 127;\n\
         \x20   max.s32 %r5, %r5, -127;\n\
         \x20   st.global.s8 [%rd18], %r5;\n\
         \x20   bra L_KQ8_DONE;\n\
         L_KQ8_ZERO:\n\
         \x20   setp.ne.u32 %p5, %r4, 0; @%p5 bra L_KQ8_ZST;\n\
         \x20   mov.f32 %f7, 0f3F800000; cvt.rn.f16.f32 %h1, %f7; st.global.b16 [%rd19], %h1;\n\
         L_KQ8_ZST:\n\
         \x20   mov.s32 %r5, 0; st.global.s8 [%rd18], %r5;\n\
         L_KQ8_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emits warp-parallel shared-mem PTX 8.0 (`sm_80`) GQA FlashAttention-2 reading 4x-compressed `q8_0` KV caches.
/// `grid = (heads, seq_q, 1), block = (32, 1, 1)`, supports any `head_dim <= 256` (`head_dim % 32 == 0`).
fn emit_ptx_flash_attn_gqa_decode_q8_0(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n\
         \x20   .param .u64 p_q,\n\
         \x20   .param .u64 p_kq8,\n\
         \x20   .param .u64 p_ks,\n\
         \x20   .param .u64 p_vq8,\n\
         \x20   .param .u64 p_vs,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_heads,\n\
         \x20   .param .u64 p_seq_q,\n\
         \x20   .param .u64 p_hd,\n\
         \x20   .param .u64 p_k_max_seq,\n\
         \x20   .param .u64 p_kv_groups,\n\
         \x20   .param .u64 p_cache_len,\n\
         \x20   .param .f32 p_scale\n\
         ) {{\n\
         \x20   .shared .align 4 .f32 s_q[256];\n\
         \x20   .shared .align 4 .f32 s_o[256];\n\
         \x20   .reg .pred %p<8>;\n\
         \x20   .reg .b16 %h<2>;\n\
         \x20   .reg .b32 %r<8>;\n\
         \x20   .reg .b64 %rd<36>;\n\
         \x20   .reg .f32 %f<18>;\n\
         \x20   ld.param.u64 %rd1, [p_q];\n\
         \x20   ld.param.u64 %rd2, [p_kq8];\n\
         \x20   ld.param.u64 %rd27, [p_ks];\n\
         \x20   ld.param.u64 %rd3, [p_vq8];\n\
         \x20   ld.param.u64 %rd28, [p_vs];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u64 %rd5, [p_heads];\n\
         \x20   ld.param.u64 %rd6, [p_seq_q];\n\
         \x20   ld.param.u64 %rd7, [p_hd];\n\
         \x20   ld.param.u64 %rd8, [p_k_max_seq];\n\
         \x20   ld.param.u64 %rd9, [p_kv_groups];\n\
         \x20   ld.param.u64 %rd10, [p_cache_len];\n\
         \x20   ld.param.f32 %f1, [p_scale];\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd11, %r1;\n\
         \x20   mov.u32 %r2, %ctaid.y; cvt.u64.u32 %rd12, %r2;\n\
         \x20   setp.ge.u64 %p1, %rd11, %rd5; @%p1 bra L_FAQ8_DONE;\n\
         \x20   setp.ge.u64 %p2, %rd12, %rd6; @%p2 bra L_FAQ8_DONE;\n\
         \x20   div.u64 %rd13, %rd11, %rd9;\n\
         \x20   shr.u64 %rd29, %rd7, 5;\n\
         \x20   mul.lo.u64 %rd14, %rd11, %rd6; add.u64 %rd14, %rd14, %rd12; mul.lo.u64 %rd14, %rd14, %rd7; shl.b64 %rd14, %rd14, 2;\n\
         \x20   add.u64 %rd1, %rd1, %rd14; add.u64 %rd4, %rd4, %rd14;\n\
         \x20   mul.lo.u64 %rd15, %rd13, %rd8; mul.lo.u64 %rd15, %rd15, %rd7;\n\
         \x20   add.u64 %rd2, %rd2, %rd15; add.u64 %rd3, %rd3, %rd15;\n\
         \x20   mul.lo.u64 %rd30, %rd13, %rd8; mul.lo.u64 %rd30, %rd30, %rd29; shl.b64 %rd30, %rd30, 1;\n\
         \x20   add.u64 %rd27, %rd27, %rd30; add.u64 %rd28, %rd28, %rd30;\n\
         \x20   mov.u32 %r3, %tid.x;\n\
         \x20   mov.u64 %rd16, s_q; mov.u64 %rd17, s_o;\n\
         \x20   cvt.u64.u32 %rd18, %r3;\n\
         L_FAQ8_LOADQ:\n\
         \x20   setp.ge.u64 %p3, %rd18, %rd7; @%p3 bra L_FAQ8_J0;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd1, %rd19; ld.global.f32 %f2, [%rd20];\n\
         \x20   add.u64 %rd21, %rd16, %rd19; st.shared.f32 [%rd21], %f2;\n\
         \x20   add.u64 %rd20, %rd3, %rd18; ld.global.s8 %r4, [%rd20]; cvt.rn.f32.s32 %f3, %r4;\n\
         \x20   shr.u64 %rd31, %rd18, 5; shl.b64 %rd31, %rd31, 1; add.u64 %rd31, %rd28, %rd31;\n\
         \x20   ld.global.b16 %h1, [%rd31]; cvt.f32.f16 %f16, %h1; mul.f32 %f3, %f3, %f16;\n\
         \x20   add.u64 %rd21, %rd17, %rd19; st.shared.f32 [%rd21], %f3;\n\
         \x20   add.u64 %rd18, %rd18, 32; bra L_FAQ8_LOADQ;\n\
         L_FAQ8_J0:\n\
         \x20   bar.sync 0;\n\
         \x20   mov.f32 %f4, 0f00000000; cvt.u64.u32 %rd18, %r3;\n\
         L_FAQ8_DOT0:\n\
         \x20   setp.ge.u64 %p3, %rd18, %rd7; @%p3 bra L_FAQ8_RED0;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd16, %rd19; ld.shared.f32 %f2, [%rd20];\n\
         \x20   add.u64 %rd21, %rd2, %rd18; ld.global.s8 %r4, [%rd21]; cvt.rn.f32.s32 %f3, %r4;\n\
         \x20   shr.u64 %rd31, %rd18, 5; shl.b64 %rd31, %rd31, 1; add.u64 %rd31, %rd27, %rd31;\n\
         \x20   ld.global.b16 %h1, [%rd31]; cvt.f32.f16 %f16, %h1; mul.f32 %f3, %f3, %f16;\n\
         \x20   fma.rn.f32 %f4, %f2, %f3, %f4;\n\
         \x20   add.u64 %rd18, %rd18, 32; bra L_FAQ8_DOT0;\n\
         L_FAQ8_RED0:\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   mul.f32 %f6, %f4, %f1; mov.f32 %f7, 0f3F800000;\n\
         \x20   mov.u64 %rd22, 1;\n\
         \x20   shl.b64 %rd32, %rd29, 1;\n\
         L_FAQ8_JLOOP:\n\
         \x20   setp.ge.u64 %p4, %rd22, %rd10; @%p4 bra L_FAQ8_NORM;\n\
         \x20   mul.lo.u64 %rd24, %rd22, %rd7;\n\
         \x20   add.u64 %rd25, %rd2, %rd24; add.u64 %rd26, %rd3, %rd24;\n\
         \x20   mul.lo.u64 %rd33, %rd22, %rd32;\n\
         \x20   add.u64 %rd34, %rd27, %rd33; add.u64 %rd35, %rd28, %rd33;\n\
         \x20   mov.f32 %f4, 0f00000000; cvt.u64.u32 %rd18, %r3;\n\
         L_FAQ8_DOTJ:\n\
         \x20   setp.ge.u64 %p5, %rd18, %rd7; @%p5 bra L_FAQ8_REDJ;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd16, %rd19; ld.shared.f32 %f2, [%rd20];\n\
         \x20   add.u64 %rd21, %rd25, %rd18; ld.global.s8 %r4, [%rd21]; cvt.rn.f32.s32 %f3, %r4;\n\
         \x20   shr.u64 %rd31, %rd18, 5; shl.b64 %rd31, %rd31, 1; add.u64 %rd31, %rd34, %rd31;\n\
         \x20   ld.global.b16 %h1, [%rd31]; cvt.f32.f16 %f16, %h1; mul.f32 %f3, %f3, %f16;\n\
         \x20   fma.rn.f32 %f4, %f2, %f3, %f4;\n\
         \x20   add.u64 %rd18, %rd18, 32; bra L_FAQ8_DOTJ;\n\
         L_FAQ8_REDJ:\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   shfl.sync.bfly.b32 %f5, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f5;\n\
         \x20   mul.f32 %f8, %f4, %f1; max.f32 %f9, %f6, %f8;\n\
         \x20   sub.f32 %f10, %f6, %f9; mul.f32 %f10, %f10, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10;\n\
         \x20   sub.f32 %f11, %f8, %f9; mul.f32 %f11, %f11, 0f3FB8AA3B; ex2.approx.f32 %f11, %f11;\n\
         \x20   fma.rn.f32 %f7, %f7, %f10, %f11; mov.f32 %f6, %f9;\n\
         \x20   cvt.u64.u32 %rd18, %r3;\n\
         L_FAQ8_ACCV:\n\
         \x20   setp.ge.u64 %p6, %rd18, %rd7; @%p6 bra L_FAQ8_JNEXT;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd17, %rd19; ld.shared.f32 %f12, [%rd20];\n\
         \x20   add.u64 %rd21, %rd26, %rd18; ld.global.s8 %r4, [%rd21]; cvt.rn.f32.s32 %f13, %r4;\n\
         \x20   shr.u64 %rd31, %rd18, 5; shl.b64 %rd31, %rd31, 1; add.u64 %rd31, %rd35, %rd31;\n\
         \x20   ld.global.b16 %h1, [%rd31]; cvt.f32.f16 %f16, %h1; mul.f32 %f13, %f13, %f16;\n\
         \x20   mul.f32 %f12, %f12, %f10; fma.rn.f32 %f12, %f11, %f13, %f12;\n\
         \x20   st.shared.f32 [%rd20], %f12;\n\
         \x20   add.u64 %rd18, %rd18, 32; bra L_FAQ8_ACCV;\n\
         L_FAQ8_JNEXT:\n\
         \x20   add.u64 %rd22, %rd22, 1; bra L_FAQ8_JLOOP;\n\
         L_FAQ8_NORM:\n\
         \x20   rcp.rn.f32 %f14, %f7;\n\
         \x20   cvt.u64.u32 %rd18, %r3;\n\
         L_FAQ8_STORE:\n\
         \x20   setp.ge.u64 %p7, %rd18, %rd7; @%p7 bra L_FAQ8_DONE;\n\
         \x20   shl.b64 %rd19, %rd18, 2;\n\
         \x20   add.u64 %rd20, %rd17, %rd19; ld.shared.f32 %f15, [%rd20];\n\
         \x20   mul.f32 %f15, %f15, %f14;\n\
         \x20   add.u64 %rd21, %rd4, %rd19; st.global.f32 [%rd21], %f15;\n\
         \x20   add.u64 %rd18, %rd18, 32; bra L_FAQ8_STORE;\n\
         L_FAQ8_DONE:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Detects a 1D race-free `gpu_grid` or `prange` kernel eligible for direct PTX lowering
/// (1D `Slice`/`MutSlice` of uniform `f64` or `f32` + scalar params, single parallel loop).
fn detect_cuda_1d_kernel<'a>(
    func: &'a Function,
    vt: &HashMap<String, Ty>,
) -> Option<(Vec<(&'a str, &'a Expr)>, &'a str, &'a [Stmt], ElemTy)> {
    let has_gpu = func
        .requires
        .iter()
        .any(|(e, _)| matches!(e, Expr::Call { name, .. } if name == "gpu_grid"));

    let mut elem: Option<ElemTy> = None;
    let mut has_mut = false;
    let mut bound_flt_vars: HashSet<&str> = HashSet::new();
    for p in &func.params {
        match p.ty {
            Ty::Slice(e @ (ElemTy::F64 | ElemTy::F32)) => {
                if let Some(prev) = elem {
                    if prev != e {
                        return None;
                    }
                } else {
                    elem = Some(e);
                }
            }
            Ty::MutSlice(e @ (ElemTy::F64 | ElemTy::F32)) => {
                has_mut = true;
                if let Some(prev) = elem {
                    if prev != e {
                        return None;
                    }
                } else {
                    elem = Some(e);
                }
            }
            Ty::F64 | Ty::F32 => {
                bound_flt_vars.insert(p.name.as_str());
            }
            Ty::I64 | Ty::I32 => {}
            _ => return None,
        }
    }
    let elem_ty = elem?;
    if !has_mut {
        return None;
    }

    let mut pre_lets: Vec<(&'a str, &'a Expr)> = Vec::new();
    for stmt in &func.body {
        match stmt {
            Stmt::Let { name, value, .. } => {
                if matches!(vt.get(name), Some(Ty::F64 | Ty::F32))
                    && is_ptx_scalar_expr(value)
                    && expr_vars_bound(value, &bound_flt_vars)
                {
                    pre_lets.push((name.as_str(), value));
                    bound_flt_vars.insert(name.as_str());
                }
            }
            Stmt::ForRange {
                var,
                parallel,
                body,
                ..
            } if *parallel || has_gpu => {
                if body.iter().all(is_ptx_lowerable_stmt) {
                    let mut scoped = bound_flt_vars.clone();
                    let mut ok = true;
                    for s in body {
                        match s {
                            Stmt::Let { name, value, .. } => {
                                if !expr_vars_bound(value, &scoped) {
                                    ok = false;
                                    break;
                                }
                                scoped.insert(name.as_str());
                            }
                            Stmt::IndexAssign { value, .. } => {
                                if !expr_vars_bound(value, &scoped) {
                                    ok = false;
                                    break;
                                }
                            }
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        return Some((pre_lets, var.as_str(), body.as_slice(), elem_ty));
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn is_ptx_scalar_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Int(_, _) | Expr::Float(_, _) | Expr::Var(_, _) => true,
        Expr::UnaryOp {
            op: UnaryOp::Neg,
            expr,
            ..
        } => is_ptx_scalar_expr(expr),
        Expr::BinOp {
            op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div,
            lhs,
            rhs,
            ..
        } => is_ptx_scalar_expr(lhs) && is_ptx_scalar_expr(rhs),
        Expr::Call { name, args, .. } => match name.as_str() {
            "max" | "min" if args.len() == 2 => {
                is_ptx_scalar_expr(&args[0]) && is_ptx_scalar_expr(&args[1])
            }
            "abs" | "sqrt" | "exp" | "log" | "f64" | "f32" | "float" if args.len() == 1 => {
                is_ptx_scalar_expr(&args[0])
            }
            _ => false,
        },
        _ => false,
    }
}

fn expr_vars_bound(expr: &Expr, bound: &HashSet<&str>) -> bool {
    match expr {
        Expr::Int(_, _) | Expr::Float(_, _) | Expr::Index { .. } => true,
        Expr::Var(v, _) => bound.contains(v.as_str()),
        Expr::UnaryOp { expr, .. } => expr_vars_bound(expr, bound),
        Expr::BinOp { lhs, rhs, .. } => {
            expr_vars_bound(lhs, bound) && expr_vars_bound(rhs, bound)
        }
        Expr::Call { args, .. } => args.iter().all(|a| expr_vars_bound(a, bound)),
        _ => false,
    }
}

fn is_ptx_lowerable_stmt(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Let { value, .. } => is_ptx_lowerable_expr(value),
        Stmt::IndexAssign { value, .. } => is_ptx_lowerable_expr(value),
        _ => false,
    }
}

fn is_ptx_lowerable_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Int(_, _) | Expr::Float(_, _) | Expr::Var(_, _) => true,
        Expr::Index { .. } => true,
        Expr::UnaryOp {
            op: UnaryOp::Neg,
            expr,
            ..
        } => is_ptx_lowerable_expr(expr),
        Expr::BinOp {
            op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div,
            lhs,
            rhs,
            ..
        } => is_ptx_lowerable_expr(lhs) && is_ptx_lowerable_expr(rhs),
        Expr::Call { name, args, .. } => match name.as_str() {
            "max" | "min" if args.len() == 2 => {
                is_ptx_lowerable_expr(&args[0]) && is_ptx_lowerable_expr(&args[1])
            }
            "abs" | "sqrt" | "exp" | "log" | "f64" | "f32" | "float" if args.len() == 1 => {
                is_ptx_lowerable_expr(&args[0])
            }
            _ => false,
        },
        _ => false,
    }
}

fn emit_ptx_1d_kernel(
    out: &mut String,
    func: &Function,
    pre_lets: &[(&str, &Expr)],
    tid_var: &str,
    body: &[Stmt],
    elem_ty: ElemTy,
    _vt: &HashMap<String, Ty>,
) {
    let (ptx_ty, reg_pfx, shift_bits) = match elem_ty {
        ElemTy::F32 => ("f32", "%f", 2u32),
        _ => ("f64", "%fd", 3u32),
    };

    let mut ptx_params = Vec::new();
    for p in &func.params {
        match p.ty {
            Ty::Slice(_) | Ty::MutSlice(_) => {
                ptx_params.push(format!(".param .u64 param_{}", p.name));
            }
            Ty::F64 => ptx_params.push(format!(".param .f64 param_{}", p.name)),
            Ty::F32 => ptx_params.push(format!(".param .f32 param_{}", p.name)),
            Ty::I64 => ptx_params.push(format!(".param .s64 param_{}", p.name)),
            Ty::I32 => ptx_params.push(format!(".param .s32 param_{}", p.name)),
            _ => {}
        }
    }
    ptx_params.push(".param .s64 param_grid_n".into());

    let _ = writeln!(
        out,
        ".visible .entry {}(\n    {}\n) {{",
        func.name,
        ptx_params.join(",\n    ")
    );

    let mut body_out = String::new();
    let _ = writeln!(&mut body_out, "    // Global thread id `{tid_var}` = ctaid.x * ntid.x + tid.x");
    let _ = writeln!(&mut body_out, "    mov.u32     %r1, %ctaid.x;");
    let _ = writeln!(&mut body_out, "    mov.u32     %r2, %ntid.x;");
    let _ = writeln!(&mut body_out, "    mov.u32     %r3, %tid.x;");
    let _ = writeln!(&mut body_out, "    mad.lo.s32  %r4, %r1, %r2, %r3;");
    let _ = writeln!(&mut body_out, "    cvt.s64.s32 %rd1, %r4;");
    let _ = writeln!(&mut body_out, "    ld.param.s64 %rd2, [param_grid_n];");
    let _ = writeln!(&mut body_out, "    setp.ge.s64 %p1, %rd1, %rd2;");
    let _ = writeln!(&mut body_out, "    @%p1 bra    DONE;");
    let _ = writeln!(&mut body_out, "    shl.b64     %rd3, %rd1, {shift_bits};");

    let mut ptr_regs: HashMap<String, String> = HashMap::new();
    let mut flt_regs: HashMap<String, String> = HashMap::new();
    let mut next_rd = 4usize;
    let mut next_flt = 1usize;

    for p in &func.params {
        match p.ty {
            Ty::Slice(_) | Ty::MutSlice(_) => {
                let r = format!("%rd{next_rd}");
                next_rd += 1;
                let _ = writeln!(&mut body_out, "    ld.param.u64 {r}, [param_{}];", p.name);
                ptr_regs.insert(p.name.clone(), r);
            }
            Ty::F64 if elem_ty == ElemTy::F64 => {
                let r = format!("{reg_pfx}{next_flt}");
                next_flt += 1;
                let _ = writeln!(&mut body_out, "    ld.param.f64 {r}, [param_{}];", p.name);
                flt_regs.insert(p.name.clone(), r);
            }
            Ty::F32 if elem_ty == ElemTy::F32 => {
                let r = format!("{reg_pfx}{next_flt}");
                next_flt += 1;
                let _ = writeln!(&mut body_out, "    ld.param.f32 {r}, [param_{}];", p.name);
                flt_regs.insert(p.name.clone(), r);
            }
            _ => {}
        }
    }

    for (lname, lval) in pre_lets {
        let r = emit_ptx_expr(
            &mut body_out,
            lval,
            elem_ty,
            &ptr_regs,
            &flt_regs,
            &mut next_rd,
            &mut next_flt,
        );
        flt_regs.insert((*lname).to_string(), r);
    }

    for stmt in body {
        match stmt {
            Stmt::Let { name, value, .. } => {
                let r = emit_ptx_expr(
                    &mut body_out,
                    value,
                    elem_ty,
                    &ptr_regs,
                    &flt_regs,
                    &mut next_rd,
                    &mut next_flt,
                );
                flt_regs.insert(name.clone(), r);
            }
            Stmt::IndexAssign { buf, value, .. } => {
                let val_r = emit_ptx_expr(
                    &mut body_out,
                    value,
                    elem_ty,
                    &ptr_regs,
                    &flt_regs,
                    &mut next_rd,
                    &mut next_flt,
                );
                if let Some(base_r) = ptr_regs.get(buf) {
                    let addr_r = format!("%rd{next_rd}");
                    next_rd += 1;
                    let _ = writeln!(&mut body_out, "    add.u64     {addr_r}, {base_r}, %rd3;");
                    let _ = writeln!(
                        &mut body_out,
                        "    st.global.{ptx_ty} [{addr_r}], {val_r};    // PAR_RACE_FREE injective store"
                    );
                }
            }
            _ => {}
        }
    }

    let rd_count = next_rd.max(8);
    let flt_count = next_flt.max(8);
    let _ = writeln!(out, "    .reg .pred %p<4>;");
    let _ = writeln!(out, "    .reg .b32  %r<8>;");
    let _ = writeln!(out, "    .reg .b64  %rd<{rd_count}>;");
    let _ = writeln!(out, "    .reg .{ptx_ty}  {reg_pfx}<{flt_count}>;");
    if elem_ty == ElemTy::F64 {
        let _ = writeln!(out, "    .reg .f32  %ft<4>;");
    }
    let _ = writeln!(out);
    out.push_str(&body_out);
    let _ = writeln!(out, "DONE:\n    ret;\n}}\n");
}

fn alloc_flt_reg(reg_pfx: &str, next_flt: &mut usize) -> String {
    let r = format!("{reg_pfx}{}", *next_flt);
    *next_flt += 1;
    r
}

fn emit_ptx_expr(
    out: &mut String,
    expr: &Expr,
    elem_ty: ElemTy,
    ptr_regs: &HashMap<String, String>,
    flt_regs: &HashMap<String, String>,
    next_rd: &mut usize,
    next_flt: &mut usize,
) -> String {
    let (ptx_ty, reg_pfx) = match elem_ty {
        ElemTy::F32 => ("f32", "%f"),
        _ => ("f64", "%fd"),
    };
    match expr {
        Expr::Var(v, _) => flt_regs.get(v).cloned().unwrap_or_else(|| {
            let r = alloc_flt_reg(reg_pfx, next_flt);
            let _ = writeln!(out, "    mov.{ptx_ty}     {r}, 0.0;");
            r
        }),
        Expr::Float(v, _) => {
            let r = alloc_flt_reg(reg_pfx, next_flt);
            let lit = if elem_ty == ElemTy::F32 {
                format!("0f{:08X}", (*v as f32).to_bits())
            } else {
                format!("0d{:016X}", v.to_bits())
            };
            let _ = writeln!(out, "    mov.{ptx_ty}     {r}, {lit};");
            r
        }
        Expr::Int(v, _) => {
            let r = alloc_flt_reg(reg_pfx, next_flt);
            let lit = if elem_ty == ElemTy::F32 {
                format!("0f{:08X}", (*v as f32).to_bits())
            } else {
                format!("0d{:016X}", (*v as f64).to_bits())
            };
            let _ = writeln!(out, "    mov.{ptx_ty}     {r}, {lit};");
            r
        }
        Expr::Index { buf, .. } => {
            let r = alloc_flt_reg(reg_pfx, next_flt);
            if let Some(base_r) = ptr_regs.get(buf) {
                let addr_r = format!("%rd{}", *next_rd);
                *next_rd += 1;
                let _ = writeln!(out, "    add.u64     {addr_r}, {base_r}, %rd3;");
                let _ = writeln!(out, "    ld.global.{ptx_ty} {r}, [{addr_r}];");
            } else {
                let _ = writeln!(out, "    mov.{ptx_ty}     {r}, 0.0;");
            }
            r
        }
        Expr::UnaryOp {
            op: UnaryOp::Neg,
            expr,
            ..
        } => {
            let a = emit_ptx_expr(out, expr, elem_ty, ptr_regs, flt_regs, next_rd, next_flt);
            let r = alloc_flt_reg(reg_pfx, next_flt);
            let _ = writeln!(out, "    neg.{ptx_ty}     {r}, {a};");
            r
        }
        Expr::BinOp { op, lhs, rhs, .. } => {
            let a = emit_ptx_expr(out, lhs, elem_ty, ptr_regs, flt_regs, next_rd, next_flt);
            let b = emit_ptx_expr(out, rhs, elem_ty, ptr_regs, flt_regs, next_rd, next_flt);
            let r = alloc_flt_reg(reg_pfx, next_flt);
            let inst = match op {
                BinOp::Add => format!("add.{ptx_ty}"),
                BinOp::Sub => format!("sub.{ptx_ty}"),
                BinOp::Mul => format!("mul.{ptx_ty}"),
                BinOp::Div => format!("div.rn.{ptx_ty}"),
                _ => format!("add.{ptx_ty}"),
            };
            let _ = writeln!(out, "    {inst:<11} {r}, {a}, {b};");
            r
        }
        Expr::Call { name, args, .. } => match name.as_str() {
            "max" if args.len() == 2 => {
                let a = emit_ptx_expr(out, &args[0], elem_ty, ptr_regs, flt_regs, next_rd, next_flt);
                let b = emit_ptx_expr(out, &args[1], elem_ty, ptr_regs, flt_regs, next_rd, next_flt);
                let r = alloc_flt_reg(reg_pfx, next_flt);
                let _ = writeln!(out, "    max.{ptx_ty}     {r}, {a}, {b};");
                r
            }
            "min" if args.len() == 2 => {
                let a = emit_ptx_expr(out, &args[0], elem_ty, ptr_regs, flt_regs, next_rd, next_flt);
                let b = emit_ptx_expr(out, &args[1], elem_ty, ptr_regs, flt_regs, next_rd, next_flt);
                let r = alloc_flt_reg(reg_pfx, next_flt);
                let _ = writeln!(out, "    min.{ptx_ty}     {r}, {a}, {b};");
                r
            }
            "abs" if args.len() == 1 => {
                let a = emit_ptx_expr(out, &args[0], elem_ty, ptr_regs, flt_regs, next_rd, next_flt);
                let r = alloc_flt_reg(reg_pfx, next_flt);
                let _ = writeln!(out, "    abs.{ptx_ty}     {r}, {a};");
                r
            }
            "sqrt" if args.len() == 1 => {
                let a = emit_ptx_expr(out, &args[0], elem_ty, ptr_regs, flt_regs, next_rd, next_flt);
                let r = alloc_flt_reg(reg_pfx, next_flt);
                let _ = writeln!(out, "    sqrt.rn.{ptx_ty} {r}, {a};");
                r
            }
            "exp" if args.len() == 1 => {
                let a = emit_ptx_expr(out, &args[0], elem_ty, ptr_regs, flt_regs, next_rd, next_flt);
                let r = alloc_flt_reg(reg_pfx, next_flt);
                if elem_ty == ElemTy::F32 {
                    let s = alloc_flt_reg(reg_pfx, next_flt);
                    let _ = writeln!(out, "    mul.f32     {s}, {a}, 0f3FB8AA3B;");
                    let _ = writeln!(out, "    ex2.approx.f32 {r}, {s};");
                } else {
                    let _ = writeln!(out, "    // exp(f64) lowered via f32 log2e + ex2.approx");
                    let _ = writeln!(out, "    cvt.rn.f32.f64 %ft1, {a};");
                    let _ = writeln!(out, "    mul.f32        %ft1, %ft1, 0f3FB8AA3B;");
                    let _ = writeln!(out, "    ex2.approx.f32 %ft1, %ft1;");
                    let _ = writeln!(out, "    cvt.f64.f32    {r}, %ft1;");
                }
                r
            }
            "log" if args.len() == 1 => {
                let a = emit_ptx_expr(out, &args[0], elem_ty, ptr_regs, flt_regs, next_rd, next_flt);
                let r = alloc_flt_reg(reg_pfx, next_flt);
                if elem_ty == ElemTy::F32 {
                    let s = alloc_flt_reg(reg_pfx, next_flt);
                    let _ = writeln!(out, "    lg2.approx.f32 {s}, {a};");
                    let _ = writeln!(out, "    mul.f32        {r}, {s}, 0f3F317218;");
                } else {
                    let _ = writeln!(out, "    cvt.rn.f32.f64 %ft1, {a};");
                    let _ = writeln!(out, "    lg2.approx.f32 %ft1, %ft1;");
                    let _ = writeln!(out, "    mul.f32        %ft1, %ft1, 0f3F317218;");
                    let _ = writeln!(out, "    cvt.f64.f32    {r}, %ft1;");
                }
                r
            }
            "f64" | "f32" | "float" if args.len() == 1 => {
                emit_ptx_expr(out, &args[0], elem_ty, ptr_regs, flt_regs, next_rd, next_flt)
            }
            _ => {
                let r = alloc_flt_reg(reg_pfx, next_flt);
                let _ = writeln!(out, "    mov.{ptx_ty}     {r}, 0.0;");
                r
            }
        },
        _ => {
            let r = alloc_flt_reg(reg_pfx, next_flt);
            let _ = writeln!(out, "    mov.{ptx_ty}     {r}, 0.0;");
            r
        }
    }
}

fn c_escape_string_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 64);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n\"\n\""),
            '\r' => {}
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

// CUDA's host wrapper and its embedded C fallback share one C signature.
// The two-byte F16 representation can be native _Float16 or software bits.
use crate::codegen_c_kernels::c_elem as c_elem_ty;

fn c_ret_ty(ty: Ty) -> &'static str {
    crate::codegen_c_kernels::c_scalar(ty)
}

fn c_param_sig_and_args(func: &Function) -> (String, String) {
    let mut sigs = Vec::new();
    let mut args = Vec::new();
    for p in &func.params {
        match p.ty {
            Ty::Slice(e) => {
                sigs.push(format!("const {} *{}", c_elem_ty(e), p.name));
                sigs.push(format!("size_t {}_len", p.name));
                args.push(p.name.clone());
                args.push(format!("{}_len", p.name));
            }
            Ty::MutSlice(e) => {
                sigs.push(format!("{} *{}", c_elem_ty(e), p.name));
                sigs.push(format!("size_t {}_len", p.name));
                args.push(p.name.clone());
                args.push(format!("{}_len", p.name));
            }
            Ty::Slice2D(e) => {
                sigs.push(format!("const {} *{}", c_elem_ty(e), p.name));
                sigs.push(format!("size_t {}_rows", p.name));
                sigs.push(format!("size_t {}_cols", p.name));
                args.push(p.name.clone());
                args.push(format!("{}_rows", p.name));
                args.push(format!("{}_cols", p.name));
            }
            Ty::MutSlice2D(e) => {
                sigs.push(format!("{} *{}", c_elem_ty(e), p.name));
                sigs.push(format!("size_t {}_rows", p.name));
                sigs.push(format!("size_t {}_cols", p.name));
                args.push(p.name.clone());
                args.push(format!("{}_rows", p.name));
                args.push(format!("{}_cols", p.name));
            }
            Ty::Slice3D(e) => {
                sigs.push(format!("const {} *{}", c_elem_ty(e), p.name));
                sigs.push(format!("size_t {}_d0", p.name));
                sigs.push(format!("size_t {}_d1", p.name));
                sigs.push(format!("size_t {}_d2", p.name));
                args.push(p.name.clone());
                args.push(format!("{}_d0", p.name));
                args.push(format!("{}_d1", p.name));
                args.push(format!("{}_d2", p.name));
            }
            Ty::MutSlice3D(e) => {
                sigs.push(format!("{} *{}", c_elem_ty(e), p.name));
                sigs.push(format!("size_t {}_d0", p.name));
                sigs.push(format!("size_t {}_d1", p.name));
                sigs.push(format!("size_t {}_d2", p.name));
                args.push(p.name.clone());
                args.push(format!("{}_d0", p.name));
                args.push(format!("{}_d1", p.name));
                args.push(format!("{}_d2", p.name));
            }
            Ty::F64 => {
                sigs.push(format!("double {}", p.name));
                args.push(p.name.clone());
            }
            Ty::F32 => {
                sigs.push(format!("float {}", p.name));
                args.push(p.name.clone());
            }
            Ty::F16 => {
                sigs.push(format!("{} {}", c_elem_ty(ElemTy::F16), p.name));
                args.push(p.name.clone());
            }
            Ty::BF16 => {
                sigs.push(format!("{} {}", c_elem_ty(ElemTy::BF16), p.name));
                args.push(p.name.clone());
            }
            Ty::I64 => {
                sigs.push(format!("int64_t {}", p.name));
                args.push(p.name.clone());
            }
            Ty::I32 => {
                sigs.push(format!("int32_t {}", p.name));
                args.push(p.name.clone());
            }
            Ty::I16 => {
                sigs.push(format!("int16_t {}", p.name));
                args.push(p.name.clone());
            }
            Ty::I8 => {
                sigs.push(format!("int8_t {}", p.name));
                args.push(p.name.clone());
            }
            Ty::U64 => {
                sigs.push(format!("uint64_t {}", p.name));
                args.push(p.name.clone());
            }
            Ty::U32 => {
                sigs.push(format!("uint32_t {}", p.name));
                args.push(p.name.clone());
            }
            Ty::U16 => {
                sigs.push(format!("uint16_t {}", p.name));
                args.push(p.name.clone());
            }
            Ty::U8 => {
                sigs.push(format!("uint8_t {}", p.name));
                args.push(p.name.clone());
            }
            Ty::Bool => {
                sigs.push(format!("bool {}", p.name));
                args.push(p.name.clone());
            }
            Ty::Void => {}
        }
    }
    for (idx, &t) in func.ret_tuple.iter().enumerate() {
        sigs.push(format!("{} *_pyr_ret_{idx}", c_ret_ty(t)));
        args.push(format!("_pyr_ret_{idx}"));
    }
    (sigs.join(", "), args.join(", "))
}

fn emit_cuda_c_runtime(
    module: &Module,
    ptx_src: &str,
    ptx_sha256: &str,
    hopper_ptx_src: Option<&str>,
    ada_ptx_src: Option<&str>,
    gpu_kernel_names: &[String],
    gpu_kinds: &HashMap<String, CudaKernelKind>,
) -> String {
    let mut out = String::new();
    let escaped_ptx = c_escape_string_literal(ptx_src);
    let ptx_len = ptx_src.len();
    let hopper_str = hopper_ptx_src.unwrap_or("");
    let escaped_hopper_ptx = c_escape_string_literal(hopper_str);
    let hopper_ptx_len = hopper_str.len();
    let ada_str = ada_ptx_src.unwrap_or("");
    let escaped_ada_ptx = c_escape_string_literal(ada_str);
    let ada_ptx_len = ada_str.len();

    let _ = writeln!(
        &mut out,
        "/*\n\
         * Nytro v3.0.0 - Zero-Dependency Dynamic `libcuda` Driver API PTX Runtime\n\
         * Loads `libcuda.so.1` via `dlopen` (zero CUDA SDK headers), JIT-loads verified PTX,\n\
         * caches persistent VRAM pinned weights/KV pools, supports deferred-sync batching,\n\
         * and falls back transparently to verified C11 CPU kernels when no NVIDIA GPU exists.\n\
         */\n\
         #ifdef _WIN32\n\
         #define WIN32_LEAN_AND_MEAN\n\
         #include <windows.h>\n\
         #define pyr_cuda_dlopen(p) ((void *)LoadLibraryA(p))\n\
         #define pyr_cuda_dlsym(h, s) ((void *)GetProcAddress((HMODULE)(h), (s)))\n\
         static SRWLOCK g_cuda_mutex = SRWLOCK_INIT;\n\
         static inline void pyr_cuda_lock(void) {{ AcquireSRWLockExclusive(&g_cuda_mutex); }}\n\
         static inline void pyr_cuda_unlock(void) {{ ReleaseSRWLockExclusive(&g_cuda_mutex); }}\n\
         #define PYR_CUDA_ATOMIC_INC(v) ((void)InterlockedIncrement64((volatile LONG64 *)&(v)))\n\
         #else\n\
         #include <dlfcn.h>\n\
         #include <pthread.h>\n\
         #define pyr_cuda_dlopen(p) dlopen((p), RTLD_LAZY)\n\
         #define pyr_cuda_dlsym(h, s) dlsym((h), (s))\n\
         static pthread_mutex_t g_cuda_mutex = PTHREAD_MUTEX_INITIALIZER;\n\
         static inline void pyr_cuda_lock(void) {{ pthread_mutex_lock(&g_cuda_mutex); }}\n\
         static inline void pyr_cuda_unlock(void) {{ pthread_mutex_unlock(&g_cuda_mutex); }}\n\
         #define PYR_CUDA_ATOMIC_INC(v) ((void)__atomic_fetch_add(&(v), 1ULL, __ATOMIC_RELAXED))\n\
         #endif\n\
         #include <stdio.h>\n\
         #include <stdlib.h>\n\n\
         typedef int PyrCUresult;\n\
         typedef int PyrCUdevice;\n\
         typedef void *PyrCUcontext;\n\
         typedef void *PyrCUmodule;\n\
         typedef void *PyrCUfunction;\n\
         typedef void *PyrCUstream;\n\
         typedef void *PyrCUgraph;\n\
         typedef void *PyrCUgraphExec;\n\
         typedef uint64_t PyrCUdeviceptr;\n\
         typedef PyrCUresult (*pyr_cuInit_t)(unsigned int);\n\
         typedef PyrCUresult (*pyr_cuDeviceGetCount_t)(int *);\n\
         typedef PyrCUresult (*pyr_cuDeviceGet_t)(PyrCUdevice *, int);\n\
         typedef PyrCUresult (*pyr_cuDeviceGetName_t)(char *, int, PyrCUdevice);\n\
         typedef PyrCUresult (*pyr_cuDeviceGetAttribute_t)(int *, int, PyrCUdevice);\n\
         typedef PyrCUresult (*pyr_cuCtxCreate_t)(PyrCUcontext *, unsigned int, PyrCUdevice);\n\
         typedef PyrCUresult (*pyr_cuCtxGetCurrent_t)(PyrCUcontext *);\n\
         typedef PyrCUresult (*pyr_cuCtxSetCurrent_t)(PyrCUcontext);\n\
         typedef PyrCUresult (*pyr_cuCtxSetLimit_t)(int, size_t);\n\
         typedef PyrCUresult (*pyr_cuDevicePrimaryCtxRetain_t)(PyrCUcontext *, PyrCUdevice);\n\
         typedef PyrCUresult (*pyr_cuModuleLoadDataEx_t)(PyrCUmodule *, const void *, unsigned int, int *, void **);\n\
         typedef PyrCUresult (*pyr_cuModuleGetFunction_t)(PyrCUfunction *, PyrCUmodule, const char *);\n\
         typedef PyrCUresult (*pyr_cuMemAlloc_t)(PyrCUdeviceptr *, size_t);\n\
         typedef PyrCUresult (*pyr_cuMemcpyHtoD_t)(PyrCUdeviceptr, const void *, size_t);\n\
         typedef PyrCUresult (*pyr_cuMemcpyDtoH_t)(void *, PyrCUdeviceptr, size_t);\n\
         typedef PyrCUresult (*pyr_cuMemsetD32Async_t)(PyrCUdeviceptr, unsigned int, size_t, PyrCUstream);\n\
         typedef PyrCUresult (*pyr_cuMemsetD32_t)(PyrCUdeviceptr, unsigned int, size_t);\n\
         typedef PyrCUresult (*pyr_cuLaunchKernel_t)(PyrCUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, void *, void **, void **);\n\
         /* cuda.h ABI: CUlaunchConfig / CUlaunchAttribute (64-byte, 8-aligned value union) */\n\
         #define CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION 6\n\
         #define PYR_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES 3\n\
         typedef struct {{ int id; union {{ char pad[64]; void *align; int programmaticStreamSerializationAllowed; }} value; }} PyrCUlaunchAttribute;\n\
         typedef struct {{\n\
             unsigned int gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes;\n\
             PyrCUstream hStream;\n\
             PyrCUlaunchAttribute *attrs;\n\
             unsigned int numAttrs;\n\
         }} PyrCUlaunchConfig;\n\
         typedef PyrCUresult (*pyr_cuLaunchKernelEx_t)(const PyrCUlaunchConfig *, PyrCUfunction, void **, void **);\n\
         typedef PyrCUresult (*pyr_cuFuncGetAttribute_t)(int *, int, PyrCUfunction);\n\
         typedef PyrCUresult (*pyr_cuCtxSynchronize_t)(void);\n\
         typedef PyrCUresult (*pyr_cuMemFree_t)(PyrCUdeviceptr);\n\
         typedef PyrCUresult (*pyr_cuStreamCreate_t)(PyrCUstream *, unsigned int);\n\
         typedef PyrCUresult (*pyr_cuStreamSynchronize_t)(PyrCUstream);\n\
         typedef PyrCUresult (*pyr_cuStreamIsCapturing_t)(PyrCUstream, int *);\n\
         typedef PyrCUresult (*pyr_cuStreamBeginCapture_t)(PyrCUstream, unsigned int);\n\
         typedef PyrCUresult (*pyr_cuStreamEndCapture_t)(PyrCUstream, PyrCUgraph *);\n\
         typedef PyrCUresult (*pyr_cuGraphInstantiateWithFlags_t)(PyrCUgraphExec *, PyrCUgraph, uint64_t);\n\
         typedef PyrCUresult (*pyr_cuGraphLaunch_t)(PyrCUgraphExec, PyrCUstream);\n\
         typedef PyrCUresult (*pyr_cuGraphDestroy_t)(PyrCUgraph);\n\
         typedef PyrCUresult (*pyr_cuGraphExecDestroy_t)(PyrCUgraphExec);\n\n\
         static const char PYR_PTX_SRC[] =\n{escaped_ptx};\n\
         static const size_t PYR_PTX_BYTES = {ptx_len};\n\
         static const char PYR_PTX_SHA256[] = \"{ptx_sha256}\";\n\
         static const char PYR_PTX_SM90A_SRC[] =\n{escaped_hopper_ptx};\n\
         static const size_t PYR_PTX_SM90A_BYTES = {hopper_ptx_len};\n\
         static const char PYR_PTX_SM89_SRC[] =\n{escaped_ada_ptx};\n\
         static const size_t PYR_PTX_SM89_BYTES = {ada_ptx_len};\n\n\
         #define PYR_CUDA_MAX_DEVS 16\n\
         #define PYR_CUDA_REDUCE_SCRATCH_BYTES 65536u\n\
         typedef struct {{\n\
             int inited;\n\
             int avail;\n\
             int sm_count;\n\
             int cc_major;\n\
             int cc_minor;\n\
             int hopper_loaded;\n\
             int ada_loaded;\n\
             int graphs_supported;\n\
             int pdl_active;\n\
             char dev_name[128];\n\
             PyrCUcontext ctx;\n\
             PyrCUmodule mod;\n\
             PyrCUmodule mod_sm90a;\n\
             PyrCUmodule mod_sm89;\n\
             PyrCUstream stream;\n\
             PyrCUdeviceptr reduce_scratch;\n\
             size_t reduce_scratch_cap;\n\
             PyrCUdeviceptr scan_scratch;\n\
             size_t scan_scratch_cap;\n\
             uint32_t scan_gen;\n\
             PyrCUdeviceptr ws_scratch;\n\
             size_t ws_scratch_cap;\n\
         }} PyrCudaDevState;\n\
         static PyrCudaDevState g_cuda_devs[PYR_CUDA_MAX_DEVS];\n\
         static int g_cuda_driver_inited = 0;\n\
         static int g_cuda_driver_ok = 0;\n\
         static int g_cuda_dev_count = 0;\n\
         static char g_cuda_last_err[256] = \"\";\n\
         static uint64_t g_cuda_dispatches = 0;\n\
         static uint64_t g_cuda_cpu_fallbacks = 0;\n\
         static uint64_t g_cuda_batch_commits = 0;\n\
         static uint64_t g_cuda_graphs_captured = 0;\n\
         static uint64_t g_cuda_graph_replays = 0;\n\
         static uint64_t g_cuda_device_finite_unchecked = 0;\n\
         static int g_cuda_batch_depth = 0;\n\
         static int g_cuda_capturing = 0;\n\
         static void *g_cuda_dl = NULL;\n\
         #if defined(_MSC_VER)\n\
         #define PYR_CUDA_TLS __declspec(thread)\n\
         #else\n\
         #define PYR_CUDA_TLS __thread\n\
         #endif\n\
         static PYR_CUDA_TLS int g_cuda_cur_dev = 0;\n\
         static PYR_CUDA_TLS int g_cuda_live_dev_id = -1;\n\
         static PYR_CUDA_TLS PyrCUstream g_cuda_active_stream = NULL;\n\
         static PYR_CUDA_TLS int g_cuda_active_stream_set = 0;\n\
         #define g_cuda_avail (g_cuda_devs[g_cuda_cur_dev].avail)\n\
         #define g_cuda_sm_count (g_cuda_devs[g_cuda_cur_dev].sm_count)\n\
         #define g_cuda_cc_major (g_cuda_devs[g_cuda_cur_dev].cc_major)\n\
         #define g_cuda_cc_minor (g_cuda_devs[g_cuda_cur_dev].cc_minor)\n\
         #define g_cuda_hopper_loaded (g_cuda_devs[g_cuda_cur_dev].hopper_loaded)\n\
         #define g_cuda_ada_loaded (g_cuda_devs[g_cuda_cur_dev].ada_loaded)\n\
         #define g_cuda_graphs_supported (g_cuda_devs[g_cuda_cur_dev].graphs_supported)\n\
         #define g_cuda_dev_name (g_cuda_devs[g_cuda_cur_dev].dev_name)\n\
         #define g_cuda_ctx (g_cuda_devs[g_cuda_cur_dev].ctx)\n\
         #define g_cuda_mod (g_cuda_devs[g_cuda_cur_dev].mod)\n\
         #define g_cuda_mod_sm90a (g_cuda_devs[g_cuda_cur_dev].mod_sm90a)\n\
         #define g_cuda_mod_sm89 (g_cuda_devs[g_cuda_cur_dev].mod_sm89)\n\
         #define g_cuda_stream (g_cuda_devs[g_cuda_cur_dev].stream)\n\
         #define g_cuda_reduce_scratch (g_cuda_devs[g_cuda_cur_dev].reduce_scratch)\n\
         #define g_cuda_scan_scratch (g_cuda_devs[g_cuda_cur_dev].scan_scratch)\n\
         #define g_cuda_scan_scratch_cap (g_cuda_devs[g_cuda_cur_dev].scan_scratch_cap)\n\
         #define g_cuda_scan_gen (g_cuda_devs[g_cuda_cur_dev].scan_gen)\n\
         #define g_cuda_ws_scratch (g_cuda_devs[g_cuda_cur_dev].ws_scratch)\n\
         #define g_cuda_ws_scratch_cap (g_cuda_devs[g_cuda_cur_dev].ws_scratch_cap)\n\
         #define PYR_CUDA_LIVE_DEV_MAX 32\n\
         static PYR_CUDA_TLS uintptr_t g_cuda_live_dev_ptrs[PYR_CUDA_LIVE_DEV_MAX];\n\
         static PYR_CUDA_TLS int g_cuda_live_dev_count = 0;\n\
         static PYR_CUDA_TLS int g_cuda_live_dev_all_device = 0;\n\
         static PYR_CUDA_TLS int g_cuda_live_dev_failed = 0;\n\
         static uint64_t g_cuda_zero_copy_dev_dispatches = 0;\n\
         static inline void pyr_cuda_set_active_stream(uint64_t stream_ptr) {{\n\
             g_cuda_active_stream = (PyrCUstream)(uintptr_t)stream_ptr;\n\
             g_cuda_active_stream_set = 1;\n\
         }}\n\
         static inline int pyr_cuda_active_stream_is_set(void) {{\n\
             return g_cuda_active_stream_set;\n\
         }}\n\
         static inline uint64_t pyr_cuda_active_stream_u64(void) {{\n\
             return (uint64_t)(uintptr_t)g_cuda_active_stream;\n\
         }}\n\
         static inline PyrCUstream pyr_cuda_active_stream(void) {{\n\
             if (g_cuda_active_stream_set) return g_cuda_active_stream;\n\
             return g_cuda_stream;\n\
         }}\n\
         static inline int pyr_cuda_note_device_finite_unchecked(void) {{\n\
             PYR_CUDA_ATOMIC_INC(g_cuda_device_finite_unchecked);\n\
             const char *sf = getenv(\"NYTRO_CUDA_STRICT_FINITE\");\n\
             return (sf && sf[0] == '1' && sf[1] == '\\0') ? 1 : 0;\n\
         }}\n\
         static inline void pyr_cuda_live_dev_reset(void) {{\n\
             g_cuda_live_dev_count = 0;\n\
             g_cuda_live_dev_all_device = 0;\n\
             g_cuda_live_dev_failed = 0;\n\
             g_cuda_live_dev_id = -1;\n\
         }}\n\
         static inline void pyr_cuda_live_dev_register(const void *ptr) {{\n\
             if (ptr && g_cuda_live_dev_count < PYR_CUDA_LIVE_DEV_MAX) {{\n\
                 g_cuda_live_dev_ptrs[g_cuda_live_dev_count++] = (uintptr_t)ptr;\n\
             }}\n\
         }}\n\
         static inline void pyr_cuda_live_dev_set_all_device(int all_dev) {{\n\
             g_cuda_live_dev_all_device = all_dev;\n\
         }}\n\
         static inline void pyr_cuda_live_dev_set_device(int dev_id) {{\n\
             g_cuda_live_dev_id = dev_id;\n\
         }}\n\
         static inline int pyr_cuda_live_dev_take_error(void) {{\n\
             int e = g_cuda_live_dev_failed;\n\
             g_cuda_live_dev_failed = 0;\n\
             return e;\n\
         }}\n\
         static inline int pyr_cuda_is_live_dev_ptr(const void *ptr) {{\n\
             if (g_cuda_live_dev_count == 0 || !ptr) return 0;\n\
             uintptr_t p = (uintptr_t)ptr;\n\
             for (int i = 0; i < g_cuda_live_dev_count; i++) {{\n\
                 if (g_cuda_live_dev_ptrs[i] == p) return 1;\n\
             }}\n\
             return 0;\n\
         }}\n\
         static pyr_cuStreamCreate_t p_cuStreamCreate = NULL;\n\
         static pyr_cuStreamSynchronize_t p_cuStreamSynchronize = NULL;\n\
         static pyr_cuStreamIsCapturing_t p_cuStreamIsCapturing = NULL;\n\
         static pyr_cuStreamBeginCapture_t p_cuStreamBeginCapture = NULL;\n\
         static pyr_cuStreamEndCapture_t p_cuStreamEndCapture = NULL;\n\
         static pyr_cuGraphInstantiateWithFlags_t p_cuGraphInstantiateWithFlags = NULL;\n\
         static pyr_cuGraphLaunch_t p_cuGraphLaunch = NULL;\n\
         static pyr_cuGraphDestroy_t p_cuGraphDestroy = NULL;\n\
         static pyr_cuGraphExecDestroy_t p_cuGraphExecDestroy = NULL;\n\
         #define PYR_CUDA_GRAPH_CAP 64\n\
         typedef struct {{ int active; int64_t key; PyrCUgraphExec exec; }} PyrCudaGraphEntry;\n\
         static PyrCudaGraphEntry g_cuda_graphs[PYR_CUDA_GRAPH_CAP];\n\
         static pyr_cuInit_t p_cuInit = NULL;\n\
         static pyr_cuDeviceGetCount_t p_cuDeviceGetCount = NULL;\n\
         static pyr_cuDeviceGet_t p_cuDeviceGet = NULL;\n\
         static pyr_cuDeviceGetName_t p_cuDeviceGetName = NULL;\n\
         static pyr_cuDeviceGetAttribute_t p_cuDeviceGetAttribute = NULL;\n\
         static pyr_cuCtxCreate_t p_cuCtxCreate = NULL;\n\
         static pyr_cuCtxGetCurrent_t p_cuCtxGetCurrent = NULL;\n\
         static pyr_cuCtxSetCurrent_t p_cuCtxSetCurrent = NULL;\n\
         static pyr_cuCtxSetLimit_t p_cuCtxSetLimit = NULL;\n\
         static pyr_cuDevicePrimaryCtxRetain_t p_cuDevicePrimaryCtxRetain = NULL;\n\
         static pyr_cuModuleLoadDataEx_t p_cuModuleLoadDataEx = NULL;\n\
         static pyr_cuModuleGetFunction_t p_cuModuleGetFunction = NULL;\n\
         static pyr_cuMemAlloc_t p_cuMemAlloc = NULL;\n\
         static pyr_cuMemcpyHtoD_t p_cuMemcpyHtoD = NULL;\n\
         static pyr_cuMemcpyDtoH_t p_cuMemcpyDtoH = NULL;\n\
         static pyr_cuMemsetD32Async_t p_cuMemsetD32Async = NULL;\n\
         static pyr_cuMemsetD32_t p_cuMemsetD32 = NULL;\n\
         static pyr_cuLaunchKernel_t p_cuLaunchKernel = NULL;\n\
         static pyr_cuLaunchKernelEx_t p_cuLaunchKernelEx = NULL;\n\
         static pyr_cuFuncGetAttribute_t p_cuFuncGetAttribute = NULL;\n\
         static uint64_t g_cuda_pdl_launches = 0;\n\
         static pyr_cuCtxSynchronize_t p_cuCtxSynchronize = NULL;\n\
         static pyr_cuMemFree_t p_cuMemFree = NULL;\n\n\
         /* Single launch path. `pdl_active` is set only when every module on this device was loaded from\n\
          * text whose entries begin with `griddepcontrol.wait`; without that wait a PDL launch could read\n\
          * its predecessor's output too early. No host sync, no heap: safe inside CUDA Graph capture. */\n\
         static inline PyrCUresult pyr_cuda_launch(PyrCUfunction fn, unsigned int gx, unsigned int gy, unsigned int gz,\n\
             unsigned int bx, unsigned int by, unsigned int bz, unsigned int shmem, PyrCUstream st, void **params, void **extra) {{\n\
             if (g_cuda_devs[g_cuda_cur_dev].pdl_active) {{\n\
                 PyrCUlaunchAttribute at = {{ CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, {{ {{ 0 }} }} }};\n\
                 at.value.programmaticStreamSerializationAllowed = 1;\n\
                 PyrCUlaunchConfig cfg = {{ gx, gy, gz, bx, by, bz, shmem, st, &at, 1u }};\n\
                 PYR_CUDA_ATOMIC_INC(g_cuda_pdl_launches);\n\
                 return p_cuLaunchKernelEx(&cfg, fn, params, extra);\n\
             }}\n\
             return p_cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, shmem, st, params, extra);\n\
         }}\n\n\
         static int pyr_cuda_pdl_requested(void) {{\n\
             const char *e = getenv(\"NYTRO_CUDA_PDL\");\n\
             if (e && (e[0] == '0' || e[0] == '1') && e[1] == '\\0') return e[0] == '1';\n\
             return PYR_CUDA_PDL_DEFAULT;\n\
         }}\n\n\
         /* Insert `griddepcontrol.wait` ahead of the first instruction of every entry and retarget to sm_90. */\n\
         static char *pyr_cuda_pdl_text(const char *src, size_t len, const PyrPtxMeta *m) {{\n\
             static const char w[] = \"griddepcontrol.wait;\\n    \";\n\
             const size_t wn = sizeof(w) - 1;\n\
             char *buf = (char *)malloc(len + m->n * wn + 1);\n\
             if (!buf) return NULL;\n\
             size_t s = 0, d = 0;\n\
             for (size_t i = 0; i < m->n; i++) {{\n\
                 memcpy(buf + d, src + s, m->waits[i] - s); d += m->waits[i] - s; s = m->waits[i];\n\
                 memcpy(buf + d, w, wn); d += wn;\n\
             }}\n\
             memcpy(buf + d, src + s, len - s); buf[d + len - s] = '\\0';\n\
             if (m->target >= 0) {{ buf[m->target] = '9'; buf[m->target + 1] = '0'; }}\n\
             return buf;\n\
         }}\n\n\
         static PyrCUresult pyr_cuda_load_ptx(PyrCUmodule *mod, const char *src, size_t len, const PyrPtxMeta *m, int pdl, char *err, size_t err_cap) {{\n\
             int opts[2] = {{ 5, 6 }};\n\
             void *vals[2] = {{ (void *)err, (void *)(uintptr_t)err_cap }};\n\
             if (!pdl) return p_cuModuleLoadDataEx(mod, src, 2, opts, vals);\n\
             char *txt = pyr_cuda_pdl_text(src, len, m);\n\
             if (!txt) return 2;\n\
             PyrCUresult rc = p_cuModuleLoadDataEx(mod, txt, 2, opts, vals);\n\
             free(txt);\n\
             return rc;\n\
         }}\n\n\
         /* Largest per-thread local memory after driver JIT (register spills included); -1 if unknown. */\n\
         static long pyr_cuda_max_local_bytes(void) {{\n\
             PyrCudaDevState *ds = &g_cuda_devs[g_cuda_cur_dev];\n\
             if (!ds->avail || !p_cuFuncGetAttribute) return -1;\n\
             const PyrPtxMeta *metas[3] = {{ &PYR_PTX_BASE_META, &PYR_PTX_SM90A_META, &PYR_PTX_SM89_META }};\n\
             PyrCUmodule mods[3] = {{ ds->mod, ds->mod_sm90a, ds->mod_sm89 }};\n\
             long mx = 0;\n\
             for (int k = 0; k < 3; k++) {{\n\
                 for (size_t i = 0; mods[k] && i < metas[k]->n; i++) {{\n\
                     PyrCUfunction f = NULL; int v = 0;\n\
                     if (p_cuModuleGetFunction(&f, mods[k], metas[k]->entries[i]) != 0 ||\n\
                         p_cuFuncGetAttribute(&v, PYR_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f) != 0) return -1;\n\
                     if (v > mx) mx = v;\n\
                 }}\n\
             }}\n\
             return mx;\n\
         }}\n\n\
         static inline int pyr_cuda_stream_is_capturing(PyrCUstream st) {{\n\
             if (g_cuda_capturing) return 1;\n\
             if (p_cuStreamIsCapturing) {{\n\
                 int status = 0;\n\
                 if (p_cuStreamIsCapturing(st, &status) == 0 && status != 0) return 1;\n\
             }}\n\
             return 0;\n\
         }}\n\n\
         /* Persistent GPU VRAM Pinning Table (open-addressed hash table, O(1) lookup) */\n\
         #define PYR_CUDA_PIN_CAP 4096\n\
         typedef struct {{\n\
             const void *host_ptr;\n\
             size_t bytes;\n\
             PyrCUdeviceptr dptr;\n\
             int device_only;\n\
             int external_dptr;\n\
         #ifndef NYTRO_NATIVE_NO_PYTHON\n\
             Py_buffer view;\n\
         #endif\n\
             int active;\n\
         }} PyrCudaPinEntry;\n\
         static PyrCudaPinEntry g_cuda_pins[PYR_CUDA_PIN_CAP];\n\
         static size_t g_cuda_pin_count = 0;\n\
         static size_t g_cuda_pin_bytes = 0;\n\n\
         static size_t pyr_cuda_pin_hash(const void *p) {{\n\
             uintptr_t x = (uintptr_t)p;\n\
             x ^= x >> 16; x *= (uintptr_t)0x45d9f3bu; x ^= x >> 16;\n\
             return (size_t)(x & (PYR_CUDA_PIN_CAP - 1));\n\
         }}\n\n\
         static PyrCudaPinEntry *pyr_cuda_pin_find_range(const void *hptr, size_t bytes, PyrCUdeviceptr *out_dptr) {{\n\
             if (g_cuda_pin_count == 0 || !hptr) return NULL;\n\
             size_t slot = pyr_cuda_pin_hash(hptr);\n\
             for (size_t i = 0; i < PYR_CUDA_PIN_CAP; i++) {{\n\
                 PyrCudaPinEntry *e = &g_cuda_pins[(slot + i) & (PYR_CUDA_PIN_CAP - 1)];\n\
                 if (e->active == 0) break;\n\
                 if (e->active == 1 && e->host_ptr == hptr && e->bytes >= bytes) {{\n\
                     if (out_dptr) *out_dptr = e->dptr;\n\
                     return e;\n\
                 }}\n\
             }}\n\
             uintptr_t p0 = (uintptr_t)hptr;\n\
             uintptr_t p1 = p0 + bytes;\n\
             if (p1 < p0) return NULL;\n\
             for (size_t i = 0; i < PYR_CUDA_PIN_CAP; i++) {{\n\
                 PyrCudaPinEntry *e = &g_cuda_pins[i];\n\
                 if (e->active != 1) continue;\n\
                 uintptr_t e0 = (uintptr_t)e->host_ptr;\n\
                 uintptr_t e1 = e0 + e->bytes;\n\
                 if (p0 >= e0 && p1 <= e1) {{\n\
                     if (out_dptr) *out_dptr = e->dptr + (PyrCUdeviceptr)(p0 - e0);\n\
                     return e;\n\
                 }}\n\
             }}\n\
             return NULL;\n\
         }}\n\n\
         static PyrCUdeviceptr pyr_cuda_acquire_ro(const void *hptr, size_t bytes, int *was_pinned) {{\n\
             if (pyr_cuda_is_live_dev_ptr(hptr)) {{\n\
                 /* Zero-copy live CUDA device pointer from DLPack (ZERO cuMemAlloc, ZERO cuMemcpyHtoD) */\n\
                 *was_pinned = 1;\n\
                 return (PyrCUdeviceptr)(uintptr_t)hptr;\n\
             }}\n\
             PyrCUdeviceptr dp = 0;\n\
             PyrCudaPinEntry *e = pyr_cuda_pin_find_range(hptr, bytes, &dp);\n\
             if (e) {{ *was_pinned = 1; return dp; }}\n\
             *was_pinned = 0;\n\
             PyrCUdeviceptr d = 0;\n\
             if (p_cuMemAlloc(&d, bytes) != 0) return 0;\n\
             if (p_cuMemcpyHtoD(d, hptr, bytes) != 0) {{ p_cuMemFree(d); return 0; }}\n\
             return d;\n\
         }}\n\n\
         static PyrCUdeviceptr pyr_cuda_acquire_wo(void *hptr, size_t bytes, int copy_in, int *pin_mode) {{\n\
             if (pyr_cuda_is_live_dev_ptr(hptr)) {{\n\
                 /* Zero-copy live CUDA device pointer from DLPack (ZERO cuMemAlloc, ZERO HtoD/DtoH, ZERO cuMemFree) */\n\
                 *pin_mode = 2;\n\
                 return (PyrCUdeviceptr)(uintptr_t)hptr;\n\
             }}\n\
             PyrCUdeviceptr dp = 0;\n\
             PyrCudaPinEntry *e = pyr_cuda_pin_find_range(hptr, bytes, &dp);\n\
             if (e) {{\n\
                 *pin_mode = e->device_only ? 2 : 1;\n\
                 if (copy_in && !e->device_only) p_cuMemcpyHtoD(dp, hptr, bytes);\n\
                 return dp;\n\
             }}\n\
             *pin_mode = 0;\n\
             PyrCUdeviceptr d = 0;\n\
             if (p_cuMemAlloc(&d, bytes) != 0) return 0;\n\
             if (copy_in && p_cuMemcpyHtoD(d, hptr, bytes) != 0) {{ p_cuMemFree(d); return 0; }}\n\
             return d;\n\
         }}\n\n\
         static void pyr_cuda_release_ro(PyrCUdeviceptr d, int was_pinned) {{\n\
             if (!was_pinned && d) p_cuMemFree(d);\n\
         }}\n\n\
         static void pyr_cuda_release_wo(void *hptr, PyrCUdeviceptr d, size_t bytes, int pin_mode, int ok) {{\n\
             if (ok && pin_mode != 2 && d) p_cuMemcpyDtoH(hptr, d, bytes);\n\
             if (pin_mode == 0 && d) p_cuMemFree(d);\n\
         }}\n\n\
         static PyrCUresult pyr_cuda_maybe_sync(PyrCUresult lr) {{\n\
             if (lr != 0) return lr;\n\
             if (g_cuda_live_dev_all_device) {{\n\
                 /* All arguments are live CUDA device tensors: async stream launch, ZERO blocking cuStreamSynchronize (CUDA-Graph & multi-stream safe!) */\n\
                 PYR_CUDA_ATOMIC_INC(g_cuda_zero_copy_dev_dispatches);\n\
                 return 0;\n\
             }}\n\
             if (g_cuda_batch_depth > 0 || g_cuda_capturing) return 0;\n\
             PyrCUstream _st = pyr_cuda_active_stream();\n\
             if (_st && p_cuStreamSynchronize) return p_cuStreamSynchronize(_st);\n\
             return p_cuCtxSynchronize();\n\
         }}\n\n\
         static inline PyrCUresult pyr_cuda_zero_f32_async(PyrCUdeviceptr dptr, size_t count, PyrCUstream st) {{\n\
             if (!dptr || count == 0) return 1;\n\
             if (p_cuMemsetD32Async) return p_cuMemsetD32Async(dptr, 0u, count, st);\n\
             if (p_cuMemsetD32) return p_cuMemsetD32(dptr, 0u, count);\n\
             return 1;\n\
         }}\n\n\
         static inline PyrCUdeviceptr pyr_cuda_get_reduce_scratch(void) {{\n\
             if (g_cuda_reduce_scratch) return g_cuda_reduce_scratch;\n\
             if (pyr_cuda_stream_is_capturing(pyr_cuda_active_stream())) {{\n\
                 snprintf(g_cuda_last_err, sizeof(g_cuda_last_err), \"CUDA stream is capturing; call nytro.cuda_warmup() before torch.cuda.CUDAGraph capture\");\n\
                 return 0;\n\
             }}\n\
             pyr_cuda_lock();\n\
             if (!g_cuda_reduce_scratch && p_cuMemAlloc) {{\n\
                 PyrCUdeviceptr d = 0;\n\
                 if (p_cuMemAlloc(&d, PYR_CUDA_REDUCE_SCRATCH_BYTES) == 0) {{\n\
                     g_cuda_reduce_scratch = d;\n\
                     g_cuda_devs[g_cuda_cur_dev].reduce_scratch_cap = PYR_CUDA_REDUCE_SCRATCH_BYTES;\n\
                 }}\n\
             }}\n\
             PyrCUdeviceptr out_d = g_cuda_reduce_scratch;\n\
             pyr_cuda_unlock();\n\
             return out_d;\n\
         }}\n\n\
         static inline PyrCUdeviceptr pyr_cuda_get_scan_scratch(size_t bytes) {{\n\
             if (bytes < 256u) bytes = 256u;\n\
             if (g_cuda_scan_scratch && g_cuda_scan_scratch_cap >= bytes) return g_cuda_scan_scratch;\n\
             if (!p_cuMemAlloc) return 0;\n\
             if (pyr_cuda_stream_is_capturing(pyr_cuda_active_stream())) {{\n\
                 snprintf(g_cuda_last_err, sizeof(g_cuda_last_err), \"CUDA stream is capturing; pre-warm scan scratch via nytro.cuda_warmup(scratch_bytes) before torch.cuda.CUDAGraph capture\");\n\
                 return 0;\n\
             }}\n\
             pyr_cuda_lock();\n\
             if (!(g_cuda_scan_scratch && g_cuda_scan_scratch_cap >= bytes)) {{\n\
                 if (g_cuda_scan_scratch && p_cuMemFree) {{\n\
                     p_cuMemFree(g_cuda_scan_scratch);\n\
                     g_cuda_scan_scratch = 0;\n\
                     g_cuda_scan_scratch_cap = 0;\n\
                 }}\n\
                 PyrCUdeviceptr d = 0;\n\
                 if (p_cuMemAlloc(&d, bytes) == 0) {{\n\
                     g_cuda_scan_scratch = d;\n\
                     g_cuda_scan_scratch_cap = bytes;\n\
                     g_cuda_scan_gen = 0;\n\
                 }}\n\
             }}\n\
             PyrCUdeviceptr out_d = g_cuda_scan_scratch;\n\
             pyr_cuda_unlock();\n\
             return out_d;\n\
         }}\n\n\
         static inline PyrCUdeviceptr pyr_cuda_get_ws(size_t bytes) {{\n\
             if (bytes < 256u) bytes = 256u;\n\
             if (g_cuda_ws_scratch && g_cuda_ws_scratch_cap >= bytes) return g_cuda_ws_scratch;\n\
             if (!p_cuMemAlloc) return 0;\n\
             if (pyr_cuda_stream_is_capturing(pyr_cuda_active_stream())) {{\n\
                 snprintf(g_cuda_last_err, sizeof(g_cuda_last_err), \"CUDA stream is capturing; pre-warm workspace via nytro.cuda_warmup(scratch_bytes) before torch.cuda.CUDAGraph capture\");\n\
                 return 0;\n\
             }}\n\
             pyr_cuda_lock();\n\
             if (!(g_cuda_ws_scratch && g_cuda_ws_scratch_cap >= bytes)) {{\n\
                 if (g_cuda_ws_scratch && p_cuMemFree) {{\n\
                     p_cuMemFree(g_cuda_ws_scratch);\n\
                     g_cuda_ws_scratch = 0;\n\
                     g_cuda_ws_scratch_cap = 0;\n\
                 }}\n\
                 PyrCUdeviceptr d = 0;\n\
                 if (p_cuMemAlloc(&d, bytes) == 0) {{\n\
                     g_cuda_ws_scratch = d;\n\
                     g_cuda_ws_scratch_cap = bytes;\n\
                 }}\n\
             }}\n\
             PyrCUdeviceptr out_d = g_cuda_ws_scratch;\n\
             pyr_cuda_unlock();\n\
             return out_d;\n\
         }}\n\n\
         static int pyr_cuda_is_strict(void) {{\n\
             const char *s = getenv(\"NYTRO_CUDA_STRICT\");\n\
             return (s && s[0] == '1' && s[1] == '\\0');\n\
         }}\n\n\
         static void pyr_cuda_strict_fail(const char *fn_name) {{\n\
             if (!g_cuda_last_err[0]) {{\n\
                 snprintf(g_cuda_last_err, sizeof(g_cuda_last_err), \"CUDA kernel dispatch failed in %s\", fn_name);\n\
             }}\n\
             fprintf(stderr, \"[nytro] NYTRO_CUDA_STRICT=1 aborting in %s: %s\\n\", fn_name, g_cuda_last_err);\n\
             fflush(stderr);\n\
             abort();\n\
         }}\n\n\
         static int pyr_cuda_load_driver_locked(void) {{\n\
             if (g_cuda_driver_inited) return g_cuda_driver_ok;\n\
             g_cuda_driver_inited = 1;\n\
             const char *env_lib = getenv(\"NYTRO_CUDA_LIB\");\n\
             #ifdef _WIN32\n\
             const char *candidates[5] = {{\n\
                 (env_lib && env_lib[0]) ? env_lib : NULL,\n\
                 \"nvcuda.dll\",\n\
                 \"C:\\\\Windows\\\\System32\\\\nvcuda.dll\",\n\
                 NULL,\n\
                 NULL\n\
             }};\n\
             #else\n\
             const char *candidates[5] = {{\n\
                 (env_lib && env_lib[0]) ? env_lib : NULL,\n\
                 \"libcuda.so.1\",\n\
                 \"libcuda.so\",\n\
                 \"/usr/lib/x86_64-linux-gnu/libcuda.so.1\",\n\
                 \"/usr/local/cuda/lib64/stubs/libcuda.so\"\n\
             }};\n\
             #endif\n\
             for (int i = 0; i < 5; i++) {{\n\
                 if (!candidates[i]) continue;\n\
                 g_cuda_dl = pyr_cuda_dlopen(candidates[i]);\n\
                 if (g_cuda_dl) break;\n\
             }}\n\
             if (!g_cuda_dl) {{\n\
                 snprintf(g_cuda_last_err, sizeof(g_cuda_last_err), \"libcuda/nvcuda not found (transparent C11 fallback active)\");\n\
                 return 0;\n\
             }}\n\
             p_cuInit = (pyr_cuInit_t)pyr_cuda_dlsym(g_cuda_dl, \"cuInit\");\n\
             p_cuDeviceGetCount = (pyr_cuDeviceGetCount_t)pyr_cuda_dlsym(g_cuda_dl, \"cuDeviceGetCount\");\n\
             p_cuDeviceGet = (pyr_cuDeviceGet_t)pyr_cuda_dlsym(g_cuda_dl, \"cuDeviceGet\");\n\
             p_cuDeviceGetName = (pyr_cuDeviceGetName_t)pyr_cuda_dlsym(g_cuda_dl, \"cuDeviceGetName\");\n\
             p_cuDeviceGetAttribute = (pyr_cuDeviceGetAttribute_t)pyr_cuda_dlsym(g_cuda_dl, \"cuDeviceGetAttribute\");\n\
             p_cuCtxCreate = (pyr_cuCtxCreate_t)pyr_cuda_dlsym(g_cuda_dl, \"cuCtxCreate_v2\");\n\
             if (!p_cuCtxCreate) p_cuCtxCreate = (pyr_cuCtxCreate_t)pyr_cuda_dlsym(g_cuda_dl, \"cuCtxCreate\");\n\
             p_cuCtxGetCurrent = (pyr_cuCtxGetCurrent_t)pyr_cuda_dlsym(g_cuda_dl, \"cuCtxGetCurrent\");\n\
             p_cuCtxSetCurrent = (pyr_cuCtxSetCurrent_t)pyr_cuda_dlsym(g_cuda_dl, \"cuCtxSetCurrent\");\n\
             p_cuCtxSetLimit = (pyr_cuCtxSetLimit_t)pyr_cuda_dlsym(g_cuda_dl, \"cuCtxSetLimit\");\n\
             p_cuDevicePrimaryCtxRetain = (pyr_cuDevicePrimaryCtxRetain_t)pyr_cuda_dlsym(g_cuda_dl, \"cuDevicePrimaryCtxRetain\");\n\
             p_cuModuleLoadDataEx = (pyr_cuModuleLoadDataEx_t)pyr_cuda_dlsym(g_cuda_dl, \"cuModuleLoadDataEx\");\n\
             p_cuModuleGetFunction = (pyr_cuModuleGetFunction_t)pyr_cuda_dlsym(g_cuda_dl, \"cuModuleGetFunction\");\n\
             p_cuMemAlloc = (pyr_cuMemAlloc_t)pyr_cuda_dlsym(g_cuda_dl, \"cuMemAlloc_v2\");\n\
             if (!p_cuMemAlloc) p_cuMemAlloc = (pyr_cuMemAlloc_t)pyr_cuda_dlsym(g_cuda_dl, \"cuMemAlloc\");\n\
             p_cuMemcpyHtoD = (pyr_cuMemcpyHtoD_t)pyr_cuda_dlsym(g_cuda_dl, \"cuMemcpyHtoD_v2\");\n\
             if (!p_cuMemcpyHtoD) p_cuMemcpyHtoD = (pyr_cuMemcpyHtoD_t)pyr_cuda_dlsym(g_cuda_dl, \"cuMemcpyHtoD\");\n\
             p_cuMemcpyDtoH = (pyr_cuMemcpyDtoH_t)pyr_cuda_dlsym(g_cuda_dl, \"cuMemcpyDtoH_v2\");\n\
             if (!p_cuMemcpyDtoH) p_cuMemcpyDtoH = (pyr_cuMemcpyDtoH_t)pyr_cuda_dlsym(g_cuda_dl, \"cuMemcpyDtoH\");\n\
             p_cuMemsetD32Async = (pyr_cuMemsetD32Async_t)pyr_cuda_dlsym(g_cuda_dl, \"cuMemsetD32Async\");\n\
             p_cuMemsetD32 = (pyr_cuMemsetD32_t)pyr_cuda_dlsym(g_cuda_dl, \"cuMemsetD32_v2\");\n\
             if (!p_cuMemsetD32) p_cuMemsetD32 = (pyr_cuMemsetD32_t)pyr_cuda_dlsym(g_cuda_dl, \"cuMemsetD32\");\n\
             p_cuLaunchKernel = (pyr_cuLaunchKernel_t)pyr_cuda_dlsym(g_cuda_dl, \"cuLaunchKernel\");\n\
             p_cuLaunchKernelEx = (pyr_cuLaunchKernelEx_t)pyr_cuda_dlsym(g_cuda_dl, \"cuLaunchKernelEx\"); /* optional (CUDA 11.8+) */\n\
             p_cuFuncGetAttribute = (pyr_cuFuncGetAttribute_t)pyr_cuda_dlsym(g_cuda_dl, \"cuFuncGetAttribute\"); /* optional */\n\
             p_cuCtxSynchronize = (pyr_cuCtxSynchronize_t)pyr_cuda_dlsym(g_cuda_dl, \"cuCtxSynchronize\");\n\
             p_cuMemFree = (pyr_cuMemFree_t)pyr_cuda_dlsym(g_cuda_dl, \"cuMemFree_v2\");\n\
             if (!p_cuMemFree) p_cuMemFree = (pyr_cuMemFree_t)pyr_cuda_dlsym(g_cuda_dl, \"cuMemFree\");\n\
             p_cuStreamCreate = (pyr_cuStreamCreate_t)pyr_cuda_dlsym(g_cuda_dl, \"cuStreamCreate\");\n\
             p_cuStreamSynchronize = (pyr_cuStreamSynchronize_t)pyr_cuda_dlsym(g_cuda_dl, \"cuStreamSynchronize\");\n\
             p_cuStreamIsCapturing = (pyr_cuStreamIsCapturing_t)pyr_cuda_dlsym(g_cuda_dl, \"cuStreamIsCapturing\");\n\
             p_cuStreamBeginCapture = (pyr_cuStreamBeginCapture_t)pyr_cuda_dlsym(g_cuda_dl, \"cuStreamBeginCapture_v2\");\n\
             if (!p_cuStreamBeginCapture) p_cuStreamBeginCapture = (pyr_cuStreamBeginCapture_t)pyr_cuda_dlsym(g_cuda_dl, \"cuStreamBeginCapture\");\n\
             p_cuStreamEndCapture = (pyr_cuStreamEndCapture_t)pyr_cuda_dlsym(g_cuda_dl, \"cuStreamEndCapture\");\n\
             p_cuGraphInstantiateWithFlags = (pyr_cuGraphInstantiateWithFlags_t)pyr_cuda_dlsym(g_cuda_dl, \"cuGraphInstantiateWithFlags\");\n\
             p_cuGraphLaunch = (pyr_cuGraphLaunch_t)pyr_cuda_dlsym(g_cuda_dl, \"cuGraphLaunch\");\n\
             p_cuGraphDestroy = (pyr_cuGraphDestroy_t)pyr_cuda_dlsym(g_cuda_dl, \"cuGraphDestroy\");\n\
             p_cuGraphExecDestroy = (pyr_cuGraphExecDestroy_t)pyr_cuda_dlsym(g_cuda_dl, \"cuGraphExecDestroy\");\n\
             if (!p_cuInit || !p_cuDeviceGet || !p_cuDeviceGetName || !p_cuCtxCreate ||\n\
                 !p_cuModuleLoadDataEx || !p_cuModuleGetFunction || !p_cuMemAlloc ||\n\
                 !p_cuMemcpyHtoD || !p_cuMemcpyDtoH || !p_cuLaunchKernel || !p_cuCtxSynchronize || !p_cuMemFree) {{\n\
                 snprintf(g_cuda_last_err, sizeof(g_cuda_last_err), \"libcuda missing required driver symbols\");\n\
                 return 0;\n\
             }}\n\
             if (p_cuInit(0) != 0) {{\n\
                 snprintf(g_cuda_last_err, sizeof(g_cuda_last_err), \"cuInit(0) failed\");\n\
                 return 0;\n\
             }}\n\
             if (p_cuDeviceGetCount) {{\n\
                 int dc = 0;\n\
                 if (p_cuDeviceGetCount(&dc) == 0 && dc > 0) g_cuda_dev_count = dc;\n\
             }}\n\
             g_cuda_driver_ok = 1;\n\
             return 1;\n\
         }}\n\n\
         static int pyr_cuda_init_for_device(int req_dev) {{\n\
             int dev_idx = req_dev;\n\
             if (dev_idx < 0) {{\n\
                 dev_idx = 0;\n\
                 const char *env_dev = getenv(\"NYTRO_CUDA_DEVICE\");\n\
                 if (env_dev && env_dev[0]) {{\n\
                     char *endp = NULL;\n\
                     long parsed = strtol(env_dev, &endp, 10);\n\
                     if (endp == env_dev || *endp != '\\0' || parsed < 0 || parsed >= PYR_CUDA_MAX_DEVS) {{\n\
                         snprintf(g_cuda_last_err, sizeof(g_cuda_last_err), \"invalid NYTRO_CUDA_DEVICE='%.64s'\", env_dev);\n\
                         return 0;\n\
                     }}\n\
                     dev_idx = (int)parsed;\n\
                 }}\n\
             }}\n\
             if (dev_idx < 0 || dev_idx >= PYR_CUDA_MAX_DEVS) {{\n\
                 snprintf(g_cuda_last_err, sizeof(g_cuda_last_err), \"CUDA device %d out of supported range [0, %d)\", dev_idx, PYR_CUDA_MAX_DEVS);\n\
                 return 0;\n\
             }}\n\
             /* Fast path: already initialized on this device */\n\
             PyrCudaDevState *ds = &g_cuda_devs[dev_idx];\n\
             if (ds->inited) {{\n\
                 g_cuda_cur_dev = dev_idx;\n\
                 if (ds->avail && ds->ctx && p_cuCtxSetCurrent) {{\n\
                     PyrCUcontext cur = NULL;\n\
                     if (!p_cuCtxGetCurrent || p_cuCtxGetCurrent(&cur) != 0 || cur != ds->ctx) {{\n\
                         p_cuCtxSetCurrent(ds->ctx);\n\
                     }}\n\
                 }}\n\
                 return ds->avail;\n\
             }}\n\
             pyr_cuda_lock();\n\
             if (!pyr_cuda_load_driver_locked()) {{\n\
                 pyr_cuda_unlock();\n\
                 return 0;\n\
             }}\n\
             if (ds->inited) {{\n\
                 g_cuda_cur_dev = dev_idx;\n\
                 int av = ds->avail;\n\
                 PyrCUcontext ctx = ds->ctx;\n\
                 pyr_cuda_unlock();\n\
                 if (av && ctx && p_cuCtxSetCurrent) {{\n\
                     PyrCUcontext cur = NULL;\n\
                     if (!p_cuCtxGetCurrent || p_cuCtxGetCurrent(&cur) != 0 || cur != ctx) p_cuCtxSetCurrent(ctx);\n\
                 }}\n\
                 return av;\n\
             }}\n\
             ds->inited = 1;\n\
             ds->sm_count = 32;\n\
             snprintf(ds->dev_name, sizeof(ds->dev_name), \"none\");\n\
             if (g_cuda_dev_count > 0 && dev_idx >= g_cuda_dev_count) {{\n\
                 snprintf(g_cuda_last_err, sizeof(g_cuda_last_err), \"CUDA device %d out of range (device_count=%d)\", dev_idx, g_cuda_dev_count);\n\
                 pyr_cuda_unlock();\n\
                 return 0;\n\
             }}\n\
             PyrCUdevice dev = 0;\n\
             if (p_cuDeviceGet(&dev, dev_idx) != 0) {{\n\
                 snprintf(g_cuda_last_err, sizeof(g_cuda_last_err), \"cuDeviceGet(%d) failed\", dev_idx);\n\
                 pyr_cuda_unlock();\n\
                 return 0;\n\
             }}\n\
             p_cuDeviceGetName(ds->dev_name, (int)sizeof(ds->dev_name), dev);\n\
             if (p_cuDeviceGetAttribute) {{\n\
                 int sms = 0, maj = 0, minr = 0;\n\
                 if (p_cuDeviceGetAttribute(&sms, 16, dev) == 0 && sms > 0) ds->sm_count = sms;\n\
                 if (p_cuDeviceGetAttribute(&maj, 75, dev) == 0 && maj > 0) ds->cc_major = maj;\n\
                 if (p_cuDeviceGetAttribute(&minr, 76, dev) == 0 && minr >= 0) ds->cc_minor = minr;\n\
             }}\n\
             PyrCUcontext cur_ctx = NULL;\n\
             if (p_cuDevicePrimaryCtxRetain && p_cuCtxSetCurrent && p_cuDevicePrimaryCtxRetain(&ds->ctx, dev) == 0 && ds->ctx != NULL) {{\n\
                 p_cuCtxSetCurrent(ds->ctx);\n\
             }} else if (p_cuCtxGetCurrent && p_cuCtxGetCurrent(&cur_ctx) == 0 && cur_ctx != NULL) {{\n\
                 ds->ctx = cur_ctx;\n\
             }} else if (p_cuCtxCreate(&ds->ctx, 0, dev) != 0) {{\n\
                 snprintf(g_cuda_last_err, sizeof(g_cuda_last_err), \"cuCtxCreate failed on device %d\", dev_idx);\n\
                 pyr_cuda_unlock();\n\
                 return 0;\n\
             }}\n\
             const char *env_l2 = getenv(\"NYTRO_CUDA_PERSIST_L2\");\n\
             if (env_l2 && env_l2[0] == '1' && env_l2[1] == '\\0' && p_cuDeviceGetAttribute && p_cuCtxSetLimit) {{\n\
                 int max_l2_persist = 0;\n\
                 if (p_cuDeviceGetAttribute(&max_l2_persist, 108, dev) == 0 && max_l2_persist > 0) {{\n\
                     (void)p_cuCtxSetLimit(0x06, (size_t)max_l2_persist);\n\
                 }}\n\
             }}\n\
             char jit_err_buf[512];\n\
             jit_err_buf[0] = '\\0';\n\
             /* PDL needs sm_90+, cuLaunchKernelEx and patched PTX; otherwise use the plain module + cuLaunchKernel. */\n\
             int pdl = pyr_cuda_pdl_requested() && ds->cc_major >= 9 && p_cuLaunchKernelEx != NULL;\n\
             PyrCUresult _mod_rc = pyr_cuda_load_ptx(&ds->mod, PYR_PTX_SRC, PYR_PTX_BYTES, &PYR_PTX_BASE_META, pdl, jit_err_buf, sizeof(jit_err_buf));\n\
             if (_mod_rc != 0 && pdl) {{\n\
                 pdl = 0; jit_err_buf[0] = '\\0';\n\
                 _mod_rc = pyr_cuda_load_ptx(&ds->mod, PYR_PTX_SRC, PYR_PTX_BYTES, &PYR_PTX_BASE_META, 0, jit_err_buf, sizeof(jit_err_buf));\n\
             }}\n\
             ds->pdl_active = pdl;\n\
             if (_mod_rc != 0) {{\n\
                 if (jit_err_buf[0]) {{\n\
                     snprintf(g_cuda_last_err, sizeof(g_cuda_last_err), \"cuModuleLoadDataEx(PTX) rc=%d: %.180s\", _mod_rc, jit_err_buf);\n\
                 }} else {{\n\
                     snprintf(g_cuda_last_err, sizeof(g_cuda_last_err), \"cuModuleLoadDataEx(PTX) failed (rc=%d)\", _mod_rc);\n\
                 }}\n\
                 pyr_cuda_unlock();\n\
                 return 0;\n\
             }}\n\
             if (PYR_PTX_SM90A_BYTES > 0 && ds->cc_major >= 9) {{\n\
                 char h_err_buf[256]; h_err_buf[0] = '\\0';\n\
                 if (pyr_cuda_load_ptx(&ds->mod_sm90a, PYR_PTX_SM90A_SRC, PYR_PTX_SM90A_BYTES, &PYR_PTX_SM90A_META, pdl, h_err_buf, sizeof(h_err_buf)) == 0 && ds->mod_sm90a) {{\n\
                     ds->hopper_loaded = 1;\n\
                 }}\n\
             }}\n\
             if (PYR_PTX_SM89_BYTES > 0 && (ds->cc_major > 8 || (ds->cc_major == 8 && ds->cc_minor >= 9))) {{\n\
                 char a_err_buf[256]; a_err_buf[0] = '\\0';\n\
                 if (pyr_cuda_load_ptx(&ds->mod_sm89, PYR_PTX_SM89_SRC, PYR_PTX_SM89_BYTES, &PYR_PTX_SM89_META, pdl, a_err_buf, sizeof(a_err_buf)) == 0 && ds->mod_sm89) {{\n\
                     ds->ada_loaded = 1;\n\
                 }}\n\
             }}\n\
             if (p_cuStreamCreate && p_cuStreamSynchronize) {{\n\
                 if (p_cuStreamCreate(&ds->stream, 0u) != 0) ds->stream = NULL;\n\
             }}\n\
             /* Pre-allocate 64 KiB deterministic reduction scratch eagerly (never inside torch.cuda.CUDAGraph capture!) */\n\
             if (!pyr_cuda_stream_is_capturing(pyr_cuda_active_stream()) && p_cuMemAlloc) {{\n\
                 PyrCUdeviceptr rsc = 0;\n\
                 if (p_cuMemAlloc(&rsc, PYR_CUDA_REDUCE_SCRATCH_BYTES) == 0) {{\n\
                     ds->reduce_scratch = rsc;\n\
                     ds->reduce_scratch_cap = PYR_CUDA_REDUCE_SCRATCH_BYTES;\n\
                 }}\n\
             }}\n\
             ds->graphs_supported = (ds->stream && p_cuStreamBeginCapture && p_cuStreamEndCapture &&\n\
                 p_cuGraphInstantiateWithFlags && p_cuGraphLaunch && p_cuGraphDestroy && p_cuGraphExecDestroy) ? 1 : 0;\n\
             ds->avail = 1;\n\
             g_cuda_cur_dev = dev_idx;\n\
             pyr_cuda_unlock();\n\
             return 1;\n\
         }}\n\n\
         static int pyr_cuda_init(void) {{\n\
             return pyr_cuda_init_for_device(g_cuda_live_dev_id);\n\
         }}\n"
    );

    // Emit cached PyrCUfunction handles + wrapper dispatchers `nytro_fn_<name>`
    for func in &module.functions {
        let (sig, call_args) = c_param_sig_and_args(func);
        let is_void_ret = !func.ret_tuple.is_empty() || func.ret_ty == Ty::Void;
        let ret = if is_void_ret { "void" } else { c_ret_ty(func.ret_ty) };
        let kind_opt = gpu_kinds.get(&func.name);
        let fn_cache = format!("g_cu_fn_{}", func.name);

        if kind_opt.is_some() {
            let _ = writeln!(&mut out, "static PyrCUfunction {fn_cache}_tbl[PYR_CUDA_MAX_DEVS];");
            let _ = writeln!(&mut out, "#define {fn_cache} ({fn_cache}_tbl[g_cuda_cur_dev])");
            if matches!(kind_opt, Some(CudaKernelKind::RowLogSumExpMaxF32 { .. })) {
                let _ = writeln!(&mut out, "static PyrCUfunction {fn_cache}_splitk_tbl[PYR_CUDA_MAX_DEVS];");
                let _ = writeln!(&mut out, "#define {fn_cache}_splitk ({fn_cache}_splitk_tbl[g_cuda_cur_dev])");
                let _ = writeln!(&mut out, "static PyrCUfunction {fn_cache}_combine_tbl[PYR_CUDA_MAX_DEVS];");
                let _ = writeln!(&mut out, "#define {fn_cache}_combine ({fn_cache}_combine_tbl[g_cuda_cur_dev])");
            }
            if matches!(
                kind_opt,
                Some(CudaKernelKind::RelL1ReduceF32 { .. })
                    | Some(CudaKernelKind::CosineL2ReduceF32 { .. })
                    | Some(CudaKernelKind::MeanVarReduceF32 { .. })
            ) {
                let _ = writeln!(&mut out, "static PyrCUfunction {fn_cache}_pass2_tbl[PYR_CUDA_MAX_DEVS];");
                let _ = writeln!(&mut out, "#define {fn_cache}_pass2 ({fn_cache}_pass2_tbl[g_cuda_cur_dev])");
            }
            if matches!(kind_opt, Some(CudaKernelKind::CfgCombineRescaleF32 { .. })) {
                let _ = writeln!(&mut out, "static PyrCUfunction {fn_cache}_reduce_tbl[PYR_CUDA_MAX_DEVS];");
                let _ = writeln!(&mut out, "#define {fn_cache}_reduce ({fn_cache}_reduce_tbl[g_cuda_cur_dev])");
                let _ = writeln!(&mut out, "static PyrCUfunction {fn_cache}_pass2_tbl[PYR_CUDA_MAX_DEVS];");
                let _ = writeln!(&mut out, "#define {fn_cache}_pass2 ({fn_cache}_pass2_tbl[g_cuda_cur_dev])");
            }
            if matches!(
                kind_opt,
                Some(CudaKernelKind::VideoBcthwToBthwcU8 { .. })
                    | Some(CudaKernelKind::Snake1d { .. })
            ) {
                let _ = writeln!(&mut out, "static PyrCUfunction {fn_cache}_scalar_tbl[PYR_CUDA_MAX_DEVS];");
                let _ = writeln!(&mut out, "#define {fn_cache}_scalar ({fn_cache}_scalar_tbl[g_cuda_cur_dev])");
            }
        }
        let _ = writeln!(&mut out, "static {ret} nytro_fn_{}({sig}) {{", func.name);
        match kind_opt {
            Some(CudaKernelKind::RmsNorm2D { x_buf, w_buf, out_buf, eps_var }) => {
                let ret_stmt = if is_void_ret {
                    "return;".to_string()
                } else {
                    format!("return ({ret})_r64;")
                };
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {x_buf}_rows > 0 && {x_buf}_cols > 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bx = {x_buf}_rows * {x_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bw = {w_buf}_len * sizeof(float);\n\
                     \x20           int _px = 0, _pw = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dx = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _dw = pyr_cuda_acquire_ro({w_buf}, _bw, &_pw);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bx, 0, &_po);\n\
                     \x20           uint64_t _r64 = (uint64_t){x_buf}_rows, _c64 = (uint64_t){x_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dx, &_dw, &_do, &{eps_var}, &_r64, &_c64 }};\n\
                     \x20           PyrCUresult _lr = (_dx && _dw && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_r64, 1, 1, 256, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bx, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dx, _px); pyr_cuda_release_ro(_dw, _pw);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; {ret_stmt} }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::AddBias2D { x_buf, b_buf, out_buf }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {x_buf}_rows > 0 && {x_buf}_cols > 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bx = {x_buf}_rows * {x_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bb = {b_buf}_len * sizeof(float);\n\
                     \x20           int _px = 0, _pb = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dx = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _db = pyr_cuda_acquire_ro({b_buf}, _bb, &_pb);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bx, 0, &_po);\n\
                     \x20           uint64_t _r64 = (uint64_t){x_buf}_rows, _c64 = (uint64_t){x_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dx, &_db, &_do, &_r64, &_c64 }};\n\
                     \x20           unsigned int _gx = (unsigned int)((_c64 + 255) / 256);\n\
                     \x20           PyrCUresult _lr = (_dx && _db && _do) ? pyr_cuda_launch({fn_cache}, _gx, (unsigned int)_r64, 1, 256, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bx, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dx, _px); pyr_cuda_release_ro(_db, _pb);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_r64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::RowSoftmax2D { x_buf, out_buf }) => {
                let ret_stmt = if is_void_ret {
                    "return;".to_string()
                } else {
                    format!("return ({ret})_r64;")
                };
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {x_buf}_rows > 0 && {x_buf}_cols > 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bx = {x_buf}_rows * {x_buf}_cols * sizeof(float);\n\
                     \x20           int _px = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dx = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bx, 0, &_po);\n\
                     \x20           uint64_t _r64 = (uint64_t){x_buf}_rows, _c64 = (uint64_t){x_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dx, &_do, &_r64, &_c64 }};\n\
                     \x20           PyrCUresult _lr = (_dx && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_r64, 1, 1, 256, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bx, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dx, _px);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; {ret_stmt} }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Q4_0Gemv { w_buf, scales_buf, x_buf, out_buf }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {w_buf}_rows > 0 && {x_buf}_len >= 8 && ({x_buf}_len & 7) == 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bw = {w_buf}_rows * {w_buf}_cols;\n\
                     \x20           size_t _bs = {scales_buf}_rows * {scales_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bx = {x_buf}_len * sizeof(float);\n\
                     \x20           size_t _bo = {out_buf}_len * sizeof(float);\n\
                     \x20           int _pw = 0, _ps = 0, _px = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dw = pyr_cuda_acquire_ro({w_buf}, _bw, &_pw);\n\
                     \x20           PyrCUdeviceptr _ds = pyr_cuda_acquire_ro({scales_buf}, _bs, &_ps);\n\
                     \x20           PyrCUdeviceptr _dx = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bo, 0, &_po);\n\
                     \x20           uint64_t _m64 = (uint64_t){w_buf}_rows, _k64 = (uint64_t){x_buf}_len;\n\
                     \x20           uint64_t _wc64 = (uint64_t){w_buf}_cols, _sc64 = (uint64_t){scales_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dw, &_ds, &_dx, &_do, &_m64, &_k64, &_wc64, &_sc64 }};\n\
                     \x20           PyrCUresult _lr = (_dw && _ds && _dx && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_m64, 1, 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bo, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dw, _pw); pyr_cuda_release_ro(_ds, _ps); pyr_cuda_release_ro(_dx, _px);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_m64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Q4_0Gemm { x_buf, w_buf, scales_buf, out_buf }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {x_buf}_rows > 0 && {w_buf}_rows > 0 && ({x_buf}_cols & 7) == 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bx = {x_buf}_rows * {x_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bw = {w_buf}_rows * {w_buf}_cols;\n\
                     \x20           size_t _bs = {scales_buf}_rows * {scales_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bo = {out_buf}_rows * {out_buf}_cols * sizeof(float);\n\
                     \x20           int _px = 0, _pw = 0, _ps = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dx = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _dw = pyr_cuda_acquire_ro({w_buf}, _bw, &_pw);\n\
                     \x20           PyrCUdeviceptr _ds = pyr_cuda_acquire_ro({scales_buf}, _bs, &_ps);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bo, 0, &_po);\n\
                     \x20           uint64_t _t64 = (uint64_t){x_buf}_rows, _m64 = (uint64_t){w_buf}_rows, _k64 = (uint64_t){x_buf}_cols;\n\
                     \x20           uint64_t _wc64 = (uint64_t){w_buf}_cols, _sc64 = (uint64_t){scales_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dx, &_dw, &_ds, &_do, &_t64, &_m64, &_k64, &_wc64, &_sc64 }};\n\
                     \x20           PyrCUresult _lr = (_dx && _dw && _ds && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_m64, (unsigned int)((_t64 + 3) / 4), 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bo, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dx, _px); pyr_cuda_release_ro(_dw, _pw); pyr_cuda_release_ro(_ds, _ps);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})(_t64 * _m64); }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Q4_0GateUpSwigluGemv { wg_buf, sg_buf, wu_buf, su_buf, x_buf, out_buf }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {wg_buf}_rows > 0 && ({x_buf}_len & 7) == 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bw = {wg_buf}_rows * {wg_buf}_cols;\n\
                     \x20           size_t _bs = {sg_buf}_rows * {sg_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bx = {x_buf}_len * sizeof(float);\n\
                     \x20           size_t _bo = {out_buf}_len * sizeof(float);\n\
                     \x20           int _pwg = 0, _psg = 0, _pwu = 0, _psu = 0, _px = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dwg = pyr_cuda_acquire_ro({wg_buf}, _bw, &_pwg);\n\
                     \x20           PyrCUdeviceptr _dsg = pyr_cuda_acquire_ro({sg_buf}, _bs, &_psg);\n\
                     \x20           PyrCUdeviceptr _dwu = pyr_cuda_acquire_ro({wu_buf}, _bw, &_pwu);\n\
                     \x20           PyrCUdeviceptr _dsu = pyr_cuda_acquire_ro({su_buf}, _bs, &_psu);\n\
                     \x20           PyrCUdeviceptr _dx  = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _do  = pyr_cuda_acquire_wo({out_buf}, _bo, 0, &_po);\n\
                     \x20           uint64_t _m64 = (uint64_t){wg_buf}_rows, _k64 = (uint64_t){x_buf}_len;\n\
                     \x20           uint64_t _wc64 = (uint64_t){wg_buf}_cols, _sc64 = (uint64_t){sg_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dwg, &_dsg, &_dwu, &_dsu, &_dx, &_do, &_m64, &_k64, &_wc64, &_sc64 }};\n\
                     \x20           PyrCUresult _lr = (_dwg && _dsg && _dwu && _dsu && _dx && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_m64, 1, 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bo, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dwg, _pwg); pyr_cuda_release_ro(_dsg, _psg);\n\
                     \x20           pyr_cuda_release_ro(_dwu, _pwu); pyr_cuda_release_ro(_dsu, _psu); pyr_cuda_release_ro(_dx, _px);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_m64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Q4_0QkvGemv { wq_buf, sq_buf, wk_buf, sk_buf, wv_buf, sv_buf, x_buf, qo_buf, ko_buf, vo_buf }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {wq_buf}_rows > 0 && ({x_buf}_len & 7) == 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bwq = {wq_buf}_rows * {wq_buf}_cols, _bsq = {sq_buf}_rows * {sq_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bwk = {wk_buf}_rows * {wk_buf}_cols, _bsk = {sk_buf}_rows * {sk_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bx = {x_buf}_len * sizeof(float);\n\
                     \x20           size_t _bqo = {qo_buf}_len * sizeof(float), _bko = {ko_buf}_len * sizeof(float);\n\
                     \x20           int _pwq=0,_psq=0,_pwk=0,_psk=0,_pwv=0,_psv=0,_px=0,_pqo=0,_pko=0,_pvo=0;\n\
                     \x20           PyrCUdeviceptr _dwq = pyr_cuda_acquire_ro({wq_buf}, _bwq, &_pwq);\n\
                     \x20           PyrCUdeviceptr _dsq = pyr_cuda_acquire_ro({sq_buf}, _bsq, &_psq);\n\
                     \x20           PyrCUdeviceptr _dwk = pyr_cuda_acquire_ro({wk_buf}, _bwk, &_pwk);\n\
                     \x20           PyrCUdeviceptr _dsk = pyr_cuda_acquire_ro({sk_buf}, _bsk, &_psk);\n\
                     \x20           PyrCUdeviceptr _dwv = pyr_cuda_acquire_ro({wv_buf}, _bwk, &_pwv);\n\
                     \x20           PyrCUdeviceptr _dsv = pyr_cuda_acquire_ro({sv_buf}, _bsk, &_psv);\n\
                     \x20           PyrCUdeviceptr _dx  = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _dqo = pyr_cuda_acquire_wo({qo_buf}, _bqo, 0, &_pqo);\n\
                     \x20           PyrCUdeviceptr _dko = pyr_cuda_acquire_wo({ko_buf}, _bko, 0, &_pko);\n\
                     \x20           PyrCUdeviceptr _dvo = pyr_cuda_acquire_wo({vo_buf}, _bko, 0, &_pvo);\n\
                     \x20           uint64_t _mq64 = (uint64_t){wq_buf}_rows, _mkv64 = (uint64_t){wk_buf}_rows, _k64 = (uint64_t){x_buf}_len;\n\
                     \x20           uint64_t _wc64 = (uint64_t){wq_buf}_cols, _sc64 = (uint64_t){sq_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dwq, &_dsq, &_dwk, &_dsk, &_dwv, &_dsv, &_dx, &_dqo, &_dko, &_dvo, &_mq64, &_mkv64, &_k64, &_wc64, &_sc64 }};\n\
                     \x20           PyrCUresult _lr = (_dwq && _dsq && _dwk && _dsk && _dwv && _dsv && _dx && _dqo && _dko && _dvo) ? pyr_cuda_launch({fn_cache}, (unsigned int)_mq64, 1, 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({qo_buf}, _dqo, _bqo, _pqo, _sr == 0);\n\
                     \x20           pyr_cuda_release_wo({ko_buf}, _dko, _bko, _pko, _sr == 0);\n\
                     \x20           pyr_cuda_release_wo({vo_buf}, _dvo, _bko, _pvo, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dwq, _pwq); pyr_cuda_release_ro(_dsq, _psq);\n\
                     \x20           pyr_cuda_release_ro(_dwk, _pwk); pyr_cuda_release_ro(_dsk, _psk);\n\
                     \x20           pyr_cuda_release_ro(_dwv, _pwv); pyr_cuda_release_ro(_dsv, _psv); pyr_cuda_release_ro(_dx, _px);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_mq64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Q8_0Gemv { w_buf, scales_buf, x_buf, out_buf }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {w_buf}_rows > 0 && ({x_buf}_len & 3) == 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bw = {w_buf}_rows * {w_buf}_cols;\n\
                     \x20           size_t _bs = {scales_buf}_rows * {scales_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bx = {x_buf}_len * sizeof(float), _bo = {out_buf}_len * sizeof(float);\n\
                     \x20           int _pw = 0, _ps = 0, _px = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dw = pyr_cuda_acquire_ro({w_buf}, _bw, &_pw);\n\
                     \x20           PyrCUdeviceptr _ds = pyr_cuda_acquire_ro({scales_buf}, _bs, &_ps);\n\
                     \x20           PyrCUdeviceptr _dx = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bo, 0, &_po);\n\
                     \x20           uint64_t _m64 = (uint64_t){w_buf}_rows, _k64 = (uint64_t){x_buf}_len, _sc64 = (uint64_t){scales_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dw, &_ds, &_dx, &_do, &_m64, &_k64, &_sc64 }};\n\
                     \x20           PyrCUresult _lr = (_dw && _ds && _dx && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_m64, 1, 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bo, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dw, _pw); pyr_cuda_release_ro(_ds, _ps); pyr_cuda_release_ro(_dx, _px);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_m64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Q6KGemv { wql_buf, wqh_buf, scales_buf, x_buf, out_buf }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {wql_buf}_rows > 0 && {x_buf}_len > 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bql = {wql_buf}_rows * {wql_buf}_cols, _bqh = {wqh_buf}_rows * {wqh_buf}_cols;\n\
                     \x20           size_t _bs = {scales_buf}_rows * {scales_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bx = {x_buf}_len * sizeof(float), _bo = {out_buf}_len * sizeof(float);\n\
                     \x20           int _pql = 0, _pqh = 0, _ps = 0, _px = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dql = pyr_cuda_acquire_ro({wql_buf}, _bql, &_pql);\n\
                     \x20           PyrCUdeviceptr _dqh = pyr_cuda_acquire_ro({wqh_buf}, _bqh, &_pqh);\n\
                     \x20           PyrCUdeviceptr _ds  = pyr_cuda_acquire_ro({scales_buf}, _bs, &_ps);\n\
                     \x20           PyrCUdeviceptr _dx  = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _do  = pyr_cuda_acquire_wo({out_buf}, _bo, 0, &_po);\n\
                     \x20           uint64_t _m64 = (uint64_t){wql_buf}_rows, _k64 = (uint64_t){x_buf}_len;\n\
                     \x20           uint64_t _qlc = (uint64_t){wql_buf}_cols, _qhc = (uint64_t){wqh_buf}_cols, _sc64 = (uint64_t){scales_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dql, &_dqh, &_ds, &_dx, &_do, &_m64, &_k64, &_qlc, &_qhc, &_sc64 }};\n\
                     \x20           PyrCUresult _lr = (_dql && _dqh && _ds && _dx && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_m64, 1, 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bo, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dql, _pql); pyr_cuda_release_ro(_dqh, _pqh);\n\
                     \x20           pyr_cuda_release_ro(_ds, _ps); pyr_cuda_release_ro(_dx, _px);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_m64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Rope3DPos { q_buf, cos_buf, sin_buf, out_buf, past_var }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {q_buf}_d0 > 0 && {q_buf}_d1 > 0 && {cos_buf}_cols > 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bq = {q_buf}_d0 * {q_buf}_d1 * {q_buf}_d2 * sizeof(float);\n\
                     \x20           size_t _bc = {cos_buf}_rows * {cos_buf}_cols * sizeof(float);\n\
                     \x20           int _pq = 0, _pc = 0, _ps = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dq = pyr_cuda_acquire_ro({q_buf}, _bq, &_pq);\n\
                     \x20           PyrCUdeviceptr _dc = pyr_cuda_acquire_ro({cos_buf}, _bc, &_pc);\n\
                     \x20           PyrCUdeviceptr _ds = pyr_cuda_acquire_ro({sin_buf}, _bc, &_ps);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bq, 0, &_po);\n\
                     \x20           uint64_t _past64 = (uint64_t){past_var}, _h64 = (uint64_t){q_buf}_d0, _sq64 = (uint64_t){q_buf}_d1, _hd64 = (uint64_t){cos_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dq, &_dc, &_ds, &_do, &_past64, &_h64, &_sq64, &_hd64 }};\n\
                     \x20           PyrCUresult _lr = (_dq && _dc && _ds && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_h64, (unsigned int)_sq64, 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bq, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dq, _pq); pyr_cuda_release_ro(_dc, _pc); pyr_cuda_release_ro(_ds, _ps);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_h64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::KvCacheAppend3D { src_buf, cache_buf, past_var }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {src_buf}_d0 > 0 && {src_buf}_d1 > 0 && {src_buf}_d2 > 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bs = {src_buf}_d0 * {src_buf}_d1 * {src_buf}_d2 * sizeof(float);\n\
                     \x20           size_t _bc = {cache_buf}_d0 * {cache_buf}_d1 * {cache_buf}_d2 * sizeof(float);\n\
                     \x20           int _ps = 0, _pc = 0;\n\
                     \x20           PyrCUdeviceptr _ds = pyr_cuda_acquire_ro({src_buf}, _bs, &_ps);\n\
                     \x20           PyrCUdeviceptr _dc = pyr_cuda_acquire_wo({cache_buf}, _bc, 1, &_pc);\n\
                     \x20           uint64_t _past64 = (uint64_t){past_var}, _h64 = (uint64_t){src_buf}_d0, _sq64 = (uint64_t){src_buf}_d1;\n\
                     \x20           uint64_t _ms64 = (uint64_t){cache_buf}_d1, _hd64 = (uint64_t){src_buf}_d2;\n\
                     \x20           void *_cu_args[] = {{ &_ds, &_dc, &_past64, &_h64, &_sq64, &_ms64, &_hd64 }};\n\
                     \x20           PyrCUresult _lr = (_ds && _dc) ? pyr_cuda_launch({fn_cache}, (unsigned int)_h64, (unsigned int)_sq64, 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({cache_buf}, _dc, _bc, _pc, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_ds, _ps);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_h64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::FlashAttnGqaDecode { q_buf, k_buf, v_buf, out_buf, kv_groups_var, cache_len_var, scale_var }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {q_buf}_d0 > 0 && {q_buf}_d1 > 0 && {q_buf}_d2 > 0 && {q_buf}_d2 <= 256 && {cache_len_var} >= 1) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bq = {q_buf}_d0 * {q_buf}_d1 * {q_buf}_d2 * sizeof(float);\n\
                     \x20           size_t _bk = {k_buf}_d0 * {k_buf}_d1 * {k_buf}_d2 * sizeof(float);\n\
                     \x20           int _pq = 0, _pk = 0, _pv = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dq = pyr_cuda_acquire_ro({q_buf}, _bq, &_pq);\n\
                     \x20           PyrCUdeviceptr _dk = pyr_cuda_acquire_ro({k_buf}, _bk, &_pk);\n\
                     \x20           PyrCUdeviceptr _dv = pyr_cuda_acquire_ro({v_buf}, _bk, &_pv);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bq, 0, &_po);\n\
                     \x20           uint64_t _h64 = (uint64_t){q_buf}_d0, _sq64 = (uint64_t){q_buf}_d1, _hd64 = (uint64_t){q_buf}_d2;\n\
                     \x20           uint64_t _kms64 = (uint64_t){k_buf}_d1, _kvg64 = (uint64_t){kv_groups_var}, _cl64 = (uint64_t){cache_len_var};\n\
                     \x20           void *_cu_args[] = {{ &_dq, &_dk, &_dv, &_do, &_h64, &_sq64, &_hd64, &_kms64, &_kvg64, &_cl64, &{scale_var} }};\n\
                     \x20           PyrCUresult _lr = (_dq && _dk && _dv && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_h64, (unsigned int)_sq64, 1, 32, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bq, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dq, _pq); pyr_cuda_release_ro(_dk, _pk); pyr_cuda_release_ro(_dv, _pv);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_h64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::FlashAttnGqaKvCache { q_buf, k_buf, v_buf, out_buf, kv_groups_var, past_len_var, scale_var }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {q_buf}_d0 > 0 && {q_buf}_d1 > 0 && {q_buf}_d2 > 0 && {q_buf}_d2 <= 256 && {past_len_var} >= 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bq = {q_buf}_d0 * {q_buf}_d1 * {q_buf}_d2 * sizeof(float);\n\
                     \x20           size_t _bk = {k_buf}_d0 * {k_buf}_d1 * {k_buf}_d2 * sizeof(float);\n\
                     \x20           int _pq = 0, _pk = 0, _pv = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dq = pyr_cuda_acquire_ro({q_buf}, _bq, &_pq);\n\
                     \x20           PyrCUdeviceptr _dk = pyr_cuda_acquire_ro({k_buf}, _bk, &_pk);\n\
                     \x20           PyrCUdeviceptr _dv = pyr_cuda_acquire_ro({v_buf}, _bk, &_pv);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bq, 0, &_po);\n\
                     \x20           uint64_t _h64 = (uint64_t){q_buf}_d0, _sq64 = (uint64_t){q_buf}_d1, _hd64 = (uint64_t){q_buf}_d2;\n\
                     \x20           uint64_t _kms64 = (uint64_t){k_buf}_d1, _kvg64 = (uint64_t){kv_groups_var}, _pl64 = (uint64_t){past_len_var};\n\
                     \x20           void *_cu_args[] = {{ &_dq, &_dk, &_dv, &_do, &_h64, &_sq64, &_hd64, &_kms64, &_kvg64, &_pl64, &{scale_var} }};\n\
                     \x20           PyrCUresult _lr = (_dq && _dk && _dv && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_h64, (unsigned int)_sq64, 1, 32, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bq, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dq, _pq); pyr_cuda_release_ro(_dk, _pk); pyr_cuda_release_ro(_dv, _pv);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_h64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Transpose01_3D { x_buf, out_buf }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {x_buf}_d0 > 0 && {x_buf}_d1 > 0 && {x_buf}_d2 > 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bx = {x_buf}_d0 * {x_buf}_d1 * {x_buf}_d2 * sizeof(float);\n\
                     \x20           int _px = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dx = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bx, 0, &_po);\n\
                     \x20           uint64_t _d0 = (uint64_t){x_buf}_d0, _d1 = (uint64_t){x_buf}_d1, _d2 = (uint64_t){x_buf}_d2;\n\
                     \x20           void *_cu_args[] = {{ &_dx, &_do, &_d0, &_d1, &_d2 }};\n\
                     \x20           PyrCUresult _lr = (_dx && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_d1, (unsigned int)_d0, 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bx, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dx, _px);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_d1; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Q4KGemv { w_buf, scales_buf, mins_buf, x_buf, out_buf }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {w_buf}_rows > 0 && {x_buf}_len >= 8 && ({x_buf}_len & 7) == 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bw = {w_buf}_rows * {w_buf}_cols;\n\
                     \x20           size_t _bs = {scales_buf}_rows * {scales_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bx = {x_buf}_len * sizeof(float), _bo = {out_buf}_len * sizeof(float);\n\
                     \x20           int _pw = 0, _ps = 0, _pm = 0, _px = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dw = pyr_cuda_acquire_ro({w_buf}, _bw, &_pw);\n\
                     \x20           PyrCUdeviceptr _ds = pyr_cuda_acquire_ro({scales_buf}, _bs, &_ps);\n\
                     \x20           PyrCUdeviceptr _dm = pyr_cuda_acquire_ro({mins_buf}, _bs, &_pm);\n\
                     \x20           PyrCUdeviceptr _dx = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bo, 0, &_po);\n\
                     \x20           uint64_t _m64 = (uint64_t){w_buf}_rows, _k64 = (uint64_t){x_buf}_len;\n\
                     \x20           uint64_t _wc64 = (uint64_t){w_buf}_cols, _sc64 = (uint64_t){scales_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dw, &_ds, &_dm, &_dx, &_do, &_m64, &_k64, &_wc64, &_sc64 }};\n\
                     \x20           PyrCUresult _lr = (_dw && _ds && _dm && _dx && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_m64, 1, 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bo, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dw, _pw); pyr_cuda_release_ro(_ds, _ps); pyr_cuda_release_ro(_dm, _pm); pyr_cuda_release_ro(_dx, _px);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_m64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Q4KGemm { x_buf, w_buf, scales_buf, mins_buf, out_buf }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {x_buf}_rows > 0 && {w_buf}_rows > 0 && ({x_buf}_cols & 7) == 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bx = {x_buf}_rows * {x_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bw = {w_buf}_rows * {w_buf}_cols;\n\
                     \x20           size_t _bs = {scales_buf}_rows * {scales_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bo = {out_buf}_rows * {out_buf}_cols * sizeof(float);\n\
                     \x20           int _px = 0, _pw = 0, _ps = 0, _pm = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dx = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _dw = pyr_cuda_acquire_ro({w_buf}, _bw, &_pw);\n\
                     \x20           PyrCUdeviceptr _ds = pyr_cuda_acquire_ro({scales_buf}, _bs, &_ps);\n\
                     \x20           PyrCUdeviceptr _dm = pyr_cuda_acquire_ro({mins_buf}, _bs, &_pm);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bo, 0, &_po);\n\
                     \x20           uint64_t _t64 = (uint64_t){x_buf}_rows, _m64 = (uint64_t){w_buf}_rows, _k64 = (uint64_t){x_buf}_cols;\n\
                     \x20           uint64_t _wc64 = (uint64_t){w_buf}_cols, _sc64 = (uint64_t){scales_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dx, &_dw, &_ds, &_dm, &_do, &_t64, &_m64, &_k64, &_wc64, &_sc64 }};\n\
                     \x20           PyrCUresult _lr = (_dx && _dw && _ds && _dm && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_m64, (unsigned int)((_t64 + 3) / 4), 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bo, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dx, _px); pyr_cuda_release_ro(_dw, _pw); pyr_cuda_release_ro(_ds, _ps); pyr_cuda_release_ro(_dm, _pm);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_m64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Q4KGateUpSwigluGemv { wg_buf, sg_buf, mg_buf, wu_buf, su_buf, mu_buf, x_buf, out_buf }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {wg_buf}_rows > 0 && {x_buf}_len >= 8 && ({x_buf}_len & 7) == 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bw = {wg_buf}_rows * {wg_buf}_cols;\n\
                     \x20           size_t _bs = {sg_buf}_rows * {sg_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bx = {x_buf}_len * sizeof(float), _bo = {out_buf}_len * sizeof(float);\n\
                     \x20           int _pwg = 0, _psg = 0, _pmg = 0, _pwu = 0, _psu = 0, _pmu = 0, _px = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dwg = pyr_cuda_acquire_ro({wg_buf}, _bw, &_pwg);\n\
                     \x20           PyrCUdeviceptr _dsg = pyr_cuda_acquire_ro({sg_buf}, _bs, &_psg);\n\
                     \x20           PyrCUdeviceptr _dmg = pyr_cuda_acquire_ro({mg_buf}, _bs, &_pmg);\n\
                     \x20           PyrCUdeviceptr _dwu = pyr_cuda_acquire_ro({wu_buf}, _bw, &_pwu);\n\
                     \x20           PyrCUdeviceptr _dsu = pyr_cuda_acquire_ro({su_buf}, _bs, &_psu);\n\
                     \x20           PyrCUdeviceptr _dmu = pyr_cuda_acquire_ro({mu_buf}, _bs, &_pmu);\n\
                     \x20           PyrCUdeviceptr _dx  = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _do  = pyr_cuda_acquire_wo({out_buf}, _bo, 0, &_po);\n\
                     \x20           uint64_t _m64 = (uint64_t){wg_buf}_rows, _k64 = (uint64_t){x_buf}_len;\n\
                     \x20           uint64_t _wc64 = (uint64_t){wg_buf}_cols, _sc64 = (uint64_t){sg_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dwg, &_dsg, &_dmg, &_dwu, &_dsu, &_dmu, &_dx, &_do, &_m64, &_k64, &_wc64, &_sc64 }};\n\
                     \x20           PyrCUresult _lr = (_dwg && _dsg && _dmg && _dwu && _dsu && _dmu && _dx && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_m64, 1, 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bo, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dwg, _pwg); pyr_cuda_release_ro(_dsg, _psg); pyr_cuda_release_ro(_dmg, _pmg);\n\
                     \x20           pyr_cuda_release_ro(_dwu, _pwu); pyr_cuda_release_ro(_dsu, _psu); pyr_cuda_release_ro(_dmu, _pmu); pyr_cuda_release_ro(_dx, _px);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_m64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Q4KGateUpSwigluGemm { x_buf, wg_buf, sg_buf, mg_buf, wu_buf, su_buf, mu_buf, out_buf }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {x_buf}_rows > 0 && {wg_buf}_rows > 0 && ({x_buf}_cols & 7) == 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bx = {x_buf}_rows * {x_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bw = {wg_buf}_rows * {wg_buf}_cols;\n\
                     \x20           size_t _bs = {sg_buf}_rows * {sg_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bo = {out_buf}_rows * {out_buf}_cols * sizeof(float);\n\
                     \x20           int _px = 0, _pwg = 0, _psg = 0, _pmg = 0, _pwu = 0, _psu = 0, _pmu = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dx  = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _dwg = pyr_cuda_acquire_ro({wg_buf}, _bw, &_pwg);\n\
                     \x20           PyrCUdeviceptr _dsg = pyr_cuda_acquire_ro({sg_buf}, _bs, &_psg);\n\
                     \x20           PyrCUdeviceptr _dmg = pyr_cuda_acquire_ro({mg_buf}, _bs, &_pmg);\n\
                     \x20           PyrCUdeviceptr _dwu = pyr_cuda_acquire_ro({wu_buf}, _bw, &_pwu);\n\
                     \x20           PyrCUdeviceptr _dsu = pyr_cuda_acquire_ro({su_buf}, _bs, &_psu);\n\
                     \x20           PyrCUdeviceptr _dmu = pyr_cuda_acquire_ro({mu_buf}, _bs, &_pmu);\n\
                     \x20           PyrCUdeviceptr _do  = pyr_cuda_acquire_wo({out_buf}, _bo, 0, &_po);\n\
                     \x20           uint64_t _t64 = (uint64_t){x_buf}_rows, _m64 = (uint64_t){wg_buf}_rows, _k64 = (uint64_t){x_buf}_cols;\n\
                     \x20           uint64_t _wc64 = (uint64_t){wg_buf}_cols, _sc64 = (uint64_t){sg_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dx, &_dwg, &_dsg, &_dmg, &_dwu, &_dsu, &_dmu, &_do, &_t64, &_m64, &_k64, &_wc64, &_sc64 }};\n\
                     \x20           PyrCUresult _lr = (_dx && _dwg && _dsg && _dmg && _dwu && _dsu && _dmu && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_m64, (unsigned int)((_t64 + 3) / 4), 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bo, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dx, _px); pyr_cuda_release_ro(_dwg, _pwg); pyr_cuda_release_ro(_dsg, _psg); pyr_cuda_release_ro(_dmg, _pmg);\n\
                     \x20           pyr_cuda_release_ro(_dwu, _pwu); pyr_cuda_release_ro(_dsu, _psu); pyr_cuda_release_ro(_dmu, _pmu);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_m64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Q4KQkvGemv { wq_buf, sq_buf, mq_buf, wk_buf, sk_buf, mk_buf, wv_buf, sv_buf, mv_buf, x_buf, qo_buf, ko_buf, vo_buf }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {wq_buf}_rows > 0 && {x_buf}_len >= 8 && ({x_buf}_len & 7) == 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bwq = {wq_buf}_rows * {wq_buf}_cols, _bsq = {sq_buf}_rows * {sq_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bwk = {wk_buf}_rows * {wk_buf}_cols, _bsk = {sk_buf}_rows * {sk_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bx = {x_buf}_len * sizeof(float), _bqo = {qo_buf}_len * sizeof(float), _bko = {ko_buf}_len * sizeof(float);\n\
                     \x20           int _pwq=0,_psq=0,_pmq=0,_pwk=0,_psk=0,_pmk=0,_pwv=0,_psv=0,_pmv=0,_px=0,_pqo=0,_pko=0,_pvo=0;\n\
                     \x20           PyrCUdeviceptr _dwq = pyr_cuda_acquire_ro({wq_buf}, _bwq, &_pwq);\n\
                     \x20           PyrCUdeviceptr _dsq = pyr_cuda_acquire_ro({sq_buf}, _bsq, &_psq);\n\
                     \x20           PyrCUdeviceptr _dmq = pyr_cuda_acquire_ro({mq_buf}, _bsq, &_pmq);\n\
                     \x20           PyrCUdeviceptr _dwk = pyr_cuda_acquire_ro({wk_buf}, _bwk, &_pwk);\n\
                     \x20           PyrCUdeviceptr _dsk = pyr_cuda_acquire_ro({sk_buf}, _bsk, &_psk);\n\
                     \x20           PyrCUdeviceptr _dmk = pyr_cuda_acquire_ro({mk_buf}, _bsk, &_pmk);\n\
                     \x20           PyrCUdeviceptr _dwv = pyr_cuda_acquire_ro({wv_buf}, _bwk, &_pwv);\n\
                     \x20           PyrCUdeviceptr _dsv = pyr_cuda_acquire_ro({sv_buf}, _bsk, &_psv);\n\
                     \x20           PyrCUdeviceptr _dmv = pyr_cuda_acquire_ro({mv_buf}, _bsk, &_pmv);\n\
                     \x20           PyrCUdeviceptr _dx  = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _dqo = pyr_cuda_acquire_wo({qo_buf}, _bqo, 0, &_pqo);\n\
                     \x20           PyrCUdeviceptr _dko = pyr_cuda_acquire_wo({ko_buf}, _bko, 0, &_pko);\n\
                     \x20           PyrCUdeviceptr _dvo = pyr_cuda_acquire_wo({vo_buf}, _bko, 0, &_pvo);\n\
                     \x20           uint64_t _mq64 = (uint64_t){wq_buf}_rows, _mkv64 = (uint64_t){wk_buf}_rows, _k64 = (uint64_t){x_buf}_len;\n\
                     \x20           uint64_t _wc64 = (uint64_t){wq_buf}_cols, _sc64 = (uint64_t){sq_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dwq, &_dsq, &_dmq, &_dwk, &_dsk, &_dmk, &_dwv, &_dsv, &_dmv, &_dx, &_dqo, &_dko, &_dvo, &_mq64, &_mkv64, &_k64, &_wc64, &_sc64 }};\n\
                     \x20           PyrCUresult _lr = (_dwq && _dsq && _dmq && _dwk && _dsk && _dmk && _dwv && _dsv && _dmv && _dx && _dqo && _dko && _dvo) ? pyr_cuda_launch({fn_cache}, (unsigned int)_mq64, 1, 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({qo_buf}, _dqo, _bqo, _pqo, _sr == 0); pyr_cuda_release_wo({ko_buf}, _dko, _bko, _pko, _sr == 0); pyr_cuda_release_wo({vo_buf}, _dvo, _bko, _pvo, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dwq, _pwq); pyr_cuda_release_ro(_dsq, _psq); pyr_cuda_release_ro(_dmq, _pmq);\n\
                     \x20           pyr_cuda_release_ro(_dwk, _pwk); pyr_cuda_release_ro(_dsk, _psk); pyr_cuda_release_ro(_dmk, _pmk);\n\
                     \x20           pyr_cuda_release_ro(_dwv, _pwv); pyr_cuda_release_ro(_dsv, _psv); pyr_cuda_release_ro(_dmv, _pmv); pyr_cuda_release_ro(_dx, _px);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_mq64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Q4KQkvGemm { x_buf, wq_buf, sq_buf, mq_buf, wk_buf, sk_buf, mk_buf, wv_buf, sv_buf, mv_buf, qo_buf, ko_buf, vo_buf }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {x_buf}_rows > 0 && {wq_buf}_rows > 0 && ({x_buf}_cols & 7) == 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bx = {x_buf}_rows * {x_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bwq = {wq_buf}_rows * {wq_buf}_cols, _bsq = {sq_buf}_rows * {sq_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bwk = {wk_buf}_rows * {wk_buf}_cols, _bsk = {sk_buf}_rows * {sk_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bqo = {qo_buf}_rows * {qo_buf}_cols * sizeof(float), _bko = {ko_buf}_rows * {ko_buf}_cols * sizeof(float);\n\
                     \x20           int _px=0,_pwq=0,_psq=0,_pmq=0,_pwk=0,_psk=0,_pmk=0,_pwv=0,_psv=0,_pmv=0,_pqo=0,_pko=0,_pvo=0;\n\
                     \x20           PyrCUdeviceptr _dx  = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _dwq = pyr_cuda_acquire_ro({wq_buf}, _bwq, &_pwq);\n\
                     \x20           PyrCUdeviceptr _dsq = pyr_cuda_acquire_ro({sq_buf}, _bsq, &_psq);\n\
                     \x20           PyrCUdeviceptr _dmq = pyr_cuda_acquire_ro({mq_buf}, _bsq, &_pmq);\n\
                     \x20           PyrCUdeviceptr _dwk = pyr_cuda_acquire_ro({wk_buf}, _bwk, &_pwk);\n\
                     \x20           PyrCUdeviceptr _dsk = pyr_cuda_acquire_ro({sk_buf}, _bsk, &_psk);\n\
                     \x20           PyrCUdeviceptr _dmk = pyr_cuda_acquire_ro({mk_buf}, _bsk, &_pmk);\n\
                     \x20           PyrCUdeviceptr _dwv = pyr_cuda_acquire_ro({wv_buf}, _bwk, &_pwv);\n\
                     \x20           PyrCUdeviceptr _dsv = pyr_cuda_acquire_ro({sv_buf}, _bsk, &_psv);\n\
                     \x20           PyrCUdeviceptr _dmv = pyr_cuda_acquire_ro({mv_buf}, _bsk, &_pmv);\n\
                     \x20           PyrCUdeviceptr _dqo = pyr_cuda_acquire_wo({qo_buf}, _bqo, 0, &_pqo);\n\
                     \x20           PyrCUdeviceptr _dko = pyr_cuda_acquire_wo({ko_buf}, _bko, 0, &_pko);\n\
                     \x20           PyrCUdeviceptr _dvo = pyr_cuda_acquire_wo({vo_buf}, _bko, 0, &_pvo);\n\
                     \x20           uint64_t _t64 = (uint64_t){x_buf}_rows, _mq64 = (uint64_t){wq_buf}_rows, _mkv64 = (uint64_t){wk_buf}_rows, _k64 = (uint64_t){x_buf}_cols;\n\
                     \x20           uint64_t _wc64 = (uint64_t){wq_buf}_cols, _sc64 = (uint64_t){sq_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dx, &_dwq, &_dsq, &_dmq, &_dwk, &_dsk, &_dmk, &_dwv, &_dsv, &_dmv, &_dqo, &_dko, &_dvo, &_t64, &_mq64, &_mkv64, &_k64, &_wc64, &_sc64 }};\n\
                     \x20           PyrCUresult _lr = (_dx && _dwq && _dsq && _dmq && _dwk && _dsk && _dmk && _dwv && _dsv && _dmv && _dqo && _dko && _dvo) ? pyr_cuda_launch({fn_cache}, (unsigned int)_mq64, (unsigned int)((_t64 + 3) / 4), 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({qo_buf}, _dqo, _bqo, _pqo, _sr == 0); pyr_cuda_release_wo({ko_buf}, _dko, _bko, _pko, _sr == 0); pyr_cuda_release_wo({vo_buf}, _dvo, _bko, _pvo, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dx, _px); pyr_cuda_release_ro(_dwq, _pwq); pyr_cuda_release_ro(_dsq, _psq); pyr_cuda_release_ro(_dmq, _pmq);\n\
                     \x20           pyr_cuda_release_ro(_dwk, _pwk); pyr_cuda_release_ro(_dsk, _psk); pyr_cuda_release_ro(_dmk, _pmk);\n\
                     \x20           pyr_cuda_release_ro(_dwv, _pwv); pyr_cuda_release_ro(_dsv, _psv); pyr_cuda_release_ro(_dmv, _pmv);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_mq64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Q6KGemm { x_buf, wql_buf, wqh_buf, scales_buf, out_buf }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {x_buf}_rows > 0 && {wql_buf}_rows > 0 && {x_buf}_cols > 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bx = {x_buf}_rows * {x_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bql = {wql_buf}_rows * {wql_buf}_cols, _bqh = {wqh_buf}_rows * {wqh_buf}_cols;\n\
                     \x20           size_t _bs = {scales_buf}_rows * {scales_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bo = {out_buf}_rows * {out_buf}_cols * sizeof(float);\n\
                     \x20           int _px = 0, _pql = 0, _pqh = 0, _ps = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dx  = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _dql = pyr_cuda_acquire_ro({wql_buf}, _bql, &_pql);\n\
                     \x20           PyrCUdeviceptr _dqh = pyr_cuda_acquire_ro({wqh_buf}, _bqh, &_pqh);\n\
                     \x20           PyrCUdeviceptr _ds  = pyr_cuda_acquire_ro({scales_buf}, _bs, &_ps);\n\
                     \x20           PyrCUdeviceptr _do  = pyr_cuda_acquire_wo({out_buf}, _bo, 0, &_po);\n\
                     \x20           uint64_t _t64 = (uint64_t){x_buf}_rows, _m64 = (uint64_t){wql_buf}_rows, _k64 = (uint64_t){x_buf}_cols;\n\
                     \x20           uint64_t _qlc = (uint64_t){wql_buf}_cols, _qhc = (uint64_t){wqh_buf}_cols, _sc64 = (uint64_t){scales_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dx, &_dql, &_dqh, &_ds, &_do, &_t64, &_m64, &_k64, &_qlc, &_qhc, &_sc64 }};\n\
                     \x20           PyrCUresult _lr = (_dx && _dql && _dqh && _ds && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_m64, (unsigned int)((_t64 + 3) / 4), 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bo, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dx, _px); pyr_cuda_release_ro(_dql, _pql); pyr_cuda_release_ro(_dqh, _pqh); pyr_cuda_release_ro(_ds, _ps);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_m64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Q8_0Gemm { x_buf, w_buf, scales_buf, out_buf }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {x_buf}_rows > 0 && {w_buf}_rows > 0 && ({x_buf}_cols & 3) == 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bx = {x_buf}_rows * {x_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bw = {w_buf}_rows * {w_buf}_cols;\n\
                     \x20           size_t _bs = {scales_buf}_rows * {scales_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bo = {out_buf}_rows * {out_buf}_cols * sizeof(float);\n\
                     \x20           int _px = 0, _pw = 0, _ps = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dx = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _dw = pyr_cuda_acquire_ro({w_buf}, _bw, &_pw);\n\
                     \x20           PyrCUdeviceptr _ds = pyr_cuda_acquire_ro({scales_buf}, _bs, &_ps);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bo, 0, &_po);\n\
                     \x20           uint64_t _t64 = (uint64_t){x_buf}_rows, _m64 = (uint64_t){w_buf}_rows, _k64 = (uint64_t){x_buf}_cols, _sc64 = (uint64_t){scales_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dx, &_dw, &_ds, &_do, &_t64, &_m64, &_k64, &_sc64 }};\n\
                     \x20           PyrCUresult _lr = (_dx && _dw && _ds && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_m64, (unsigned int)((_t64 + 3) / 4), 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bo, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dx, _px); pyr_cuda_release_ro(_dw, _pw); pyr_cuda_release_ro(_ds, _ps);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_m64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Q4_0GateUpSwigluGemm { x_buf, wg_buf, sg_buf, wu_buf, su_buf, out_buf }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {x_buf}_rows > 0 && {wg_buf}_rows > 0 && ({x_buf}_cols & 7) == 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bx = {x_buf}_rows * {x_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bw = {wg_buf}_rows * {wg_buf}_cols;\n\
                     \x20           size_t _bs = {sg_buf}_rows * {sg_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bo = {out_buf}_rows * {out_buf}_cols * sizeof(float);\n\
                     \x20           int _px = 0, _pwg = 0, _psg = 0, _pwu = 0, _psu = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dx  = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _dwg = pyr_cuda_acquire_ro({wg_buf}, _bw, &_pwg);\n\
                     \x20           PyrCUdeviceptr _dsg = pyr_cuda_acquire_ro({sg_buf}, _bs, &_psg);\n\
                     \x20           PyrCUdeviceptr _dwu = pyr_cuda_acquire_ro({wu_buf}, _bw, &_pwu);\n\
                     \x20           PyrCUdeviceptr _dsu = pyr_cuda_acquire_ro({su_buf}, _bs, &_psu);\n\
                     \x20           PyrCUdeviceptr _do  = pyr_cuda_acquire_wo({out_buf}, _bo, 0, &_po);\n\
                     \x20           uint64_t _t64 = (uint64_t){x_buf}_rows, _m64 = (uint64_t){wg_buf}_rows, _k64 = (uint64_t){x_buf}_cols;\n\
                     \x20           uint64_t _wc64 = (uint64_t){wg_buf}_cols, _sc64 = (uint64_t){sg_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dx, &_dwg, &_dsg, &_dwu, &_dsu, &_do, &_t64, &_m64, &_k64, &_wc64, &_sc64 }};\n\
                     \x20           PyrCUresult _lr = (_dx && _dwg && _dsg && _dwu && _dsu && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_m64, (unsigned int)((_t64 + 3) / 4), 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bo, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dx, _px); pyr_cuda_release_ro(_dwg, _pwg); pyr_cuda_release_ro(_dsg, _psg);\n\
                     \x20           pyr_cuda_release_ro(_dwu, _pwu); pyr_cuda_release_ro(_dsu, _psu);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_m64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Q4_0QkvGemm { x_buf, wq_buf, sq_buf, wk_buf, sk_buf, wv_buf, sv_buf, qo_buf, ko_buf, vo_buf }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {x_buf}_rows > 0 && {wq_buf}_rows > 0 && ({x_buf}_cols & 7) == 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bx = {x_buf}_rows * {x_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bwq = {wq_buf}_rows * {wq_buf}_cols, _bsq = {sq_buf}_rows * {sq_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bwk = {wk_buf}_rows * {wk_buf}_cols, _bsk = {sk_buf}_rows * {sk_buf}_cols * sizeof(uint16_t);\n\
                     \x20           size_t _bqo = {qo_buf}_rows * {qo_buf}_cols * sizeof(float), _bko = {ko_buf}_rows * {ko_buf}_cols * sizeof(float);\n\
                     \x20           int _px=0,_pwq=0,_psq=0,_pwk=0,_psk=0,_pwv=0,_psv=0,_pqo=0,_pko=0,_pvo=0;\n\
                     \x20           PyrCUdeviceptr _dx  = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _dwq = pyr_cuda_acquire_ro({wq_buf}, _bwq, &_pwq);\n\
                     \x20           PyrCUdeviceptr _dsq = pyr_cuda_acquire_ro({sq_buf}, _bsq, &_psq);\n\
                     \x20           PyrCUdeviceptr _dwk = pyr_cuda_acquire_ro({wk_buf}, _bwk, &_pwk);\n\
                     \x20           PyrCUdeviceptr _dsk = pyr_cuda_acquire_ro({sk_buf}, _bsk, &_psk);\n\
                     \x20           PyrCUdeviceptr _dwv = pyr_cuda_acquire_ro({wv_buf}, _bwk, &_pwv);\n\
                     \x20           PyrCUdeviceptr _dsv = pyr_cuda_acquire_ro({sv_buf}, _bsk, &_psv);\n\
                     \x20           PyrCUdeviceptr _dqo = pyr_cuda_acquire_wo({qo_buf}, _bqo, 0, &_pqo);\n\
                     \x20           PyrCUdeviceptr _dko = pyr_cuda_acquire_wo({ko_buf}, _bko, 0, &_pko);\n\
                     \x20           PyrCUdeviceptr _dvo = pyr_cuda_acquire_wo({vo_buf}, _bko, 0, &_pvo);\n\
                     \x20           uint64_t _t64 = (uint64_t){x_buf}_rows, _mq64 = (uint64_t){wq_buf}_rows, _mkv64 = (uint64_t){wk_buf}_rows, _k64 = (uint64_t){x_buf}_cols;\n\
                     \x20           uint64_t _wc64 = (uint64_t){wq_buf}_cols, _sc64 = (uint64_t){sq_buf}_cols;\n\
                     \x20           void *_cu_args[] = {{ &_dx, &_dwq, &_dsq, &_dwk, &_dsk, &_dwv, &_dsv, &_dqo, &_dko, &_dvo, &_t64, &_mq64, &_mkv64, &_k64, &_wc64, &_sc64 }};\n\
                     \x20           PyrCUresult _lr = (_dx && _dwq && _dsq && _dwk && _dsk && _dwv && _dsv && _dqo && _dko && _dvo) ? pyr_cuda_launch({fn_cache}, (unsigned int)_mq64, (unsigned int)((_t64 + 3) / 4), 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({qo_buf}, _dqo, _bqo, _pqo, _sr == 0);\n\
                     \x20           pyr_cuda_release_wo({ko_buf}, _dko, _bko, _pko, _sr == 0);\n\
                     \x20           pyr_cuda_release_wo({vo_buf}, _dvo, _bko, _pvo, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dx, _px); pyr_cuda_release_ro(_dwq, _pwq); pyr_cuda_release_ro(_dsq, _psq);\n\
                     \x20           pyr_cuda_release_ro(_dwk, _pwk); pyr_cuda_release_ro(_dsk, _psk); pyr_cuda_release_ro(_dwv, _pwv); pyr_cuda_release_ro(_dsv, _psv);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_mq64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::BatchedRopeKvAppend {
                q_buf, k_buf, v_buf, cos_buf, sin_buf, sids_buf, pos_buf, qrot_buf, kpool_buf, vpool_buf,
                nh_var, nkvh_var, hd_var, maxslots_var
            }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {q_buf}_rows > 0 && {nh_var} > 0 && {nkvh_var} > 0 && {hd_var} >= 2) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bq = {q_buf}_rows * {q_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bk = {k_buf}_rows * {k_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bc = {cos_buf}_rows * {cos_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bi = {sids_buf}_len * sizeof(int32_t);\n\
                     \x20           size_t _bp = {kpool_buf}_d0 * {kpool_buf}_d1 * {kpool_buf}_d2 * sizeof(float);\n\
                     \x20           int _pq=0,_pk=0,_pv=0,_pc=0,_ps=0,_psi=0,_ppo=0,_pqr=0,_pkp=0,_pvp=0;\n\
                     \x20           PyrCUdeviceptr _dq   = pyr_cuda_acquire_ro({q_buf}, _bq, &_pq);\n\
                     \x20           PyrCUdeviceptr _dk   = pyr_cuda_acquire_ro({k_buf}, _bk, &_pk);\n\
                     \x20           PyrCUdeviceptr _dv   = pyr_cuda_acquire_ro({v_buf}, _bk, &_pv);\n\
                     \x20           PyrCUdeviceptr _dc   = pyr_cuda_acquire_ro({cos_buf}, _bc, &_pc);\n\
                     \x20           PyrCUdeviceptr _ds   = pyr_cuda_acquire_ro({sin_buf}, _bc, &_ps);\n\
                     \x20           PyrCUdeviceptr _dsi  = pyr_cuda_acquire_ro({sids_buf}, _bi, &_psi);\n\
                     \x20           PyrCUdeviceptr _dpo  = pyr_cuda_acquire_ro({pos_buf}, _bi, &_ppo);\n\
                     \x20           PyrCUdeviceptr _dqr  = pyr_cuda_acquire_wo({qrot_buf}, _bq, 0, &_pqr);\n\
                     \x20           PyrCUdeviceptr _dkp  = pyr_cuda_acquire_wo({kpool_buf}, _bp, 1, &_pkp);\n\
                     \x20           PyrCUdeviceptr _dvp  = pyr_cuda_acquire_wo({vpool_buf}, _bp, 1, &_pvp);\n\
                     \x20           uint64_t _b64 = (uint64_t){q_buf}_rows, _nh64 = (uint64_t){nh_var}, _nkvh64 = (uint64_t){nkvh_var};\n\
                     \x20           uint64_t _hd64 = (uint64_t){hd_var}, _msl64 = (uint64_t){maxslots_var}, _mseq64 = (uint64_t){cos_buf}_rows;\n\
                     \x20           unsigned int _gy = (unsigned int)(_nh64 > _nkvh64 ? _nh64 : _nkvh64);\n\
                     \x20           void *_cu_args[] = {{ &_dq, &_dk, &_dv, &_dc, &_ds, &_dsi, &_dpo, &_dqr, &_dkp, &_dvp, &_b64, &_nh64, &_nkvh64, &_hd64, &_msl64, &_mseq64 }};\n\
                     \x20           PyrCUresult _lr = (_dq && _dk && _dv && _dc && _ds && _dsi && _dpo && _dqr && _dkp && _dvp) ? pyr_cuda_launch({fn_cache}, (unsigned int)_b64, _gy, 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({qrot_buf}, _dqr, _bq, _pqr, _sr == 0);\n\
                     \x20           pyr_cuda_release_wo({kpool_buf}, _dkp, _bp, _pkp, _sr == 0);\n\
                     \x20           pyr_cuda_release_wo({vpool_buf}, _dvp, _bp, _pvp, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dq, _pq); pyr_cuda_release_ro(_dk, _pk); pyr_cuda_release_ro(_dv, _pv);\n\
                     \x20           pyr_cuda_release_ro(_dc, _pc); pyr_cuda_release_ro(_ds, _ps); pyr_cuda_release_ro(_dsi, _psi); pyr_cuda_release_ro(_dpo, _ppo);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_b64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::BatchedFlashAttnGqaDecode {
                q_buf, kpool_buf, vpool_buf, sids_buf, pos_buf, att_buf,
                nh_var, nkvh_var, kvg_var, hd_var, maxslots_var, scale_var
            }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {q_buf}_rows > 0 && {nh_var} > 0 && {hd_var} > 0 && {hd_var} <= 256) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bq = {q_buf}_rows * {q_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bp = {kpool_buf}_d0 * {kpool_buf}_d1 * {kpool_buf}_d2 * sizeof(float);\n\
                     \x20           size_t _bi = {sids_buf}_len * sizeof(int32_t);\n\
                     \x20           int _pq=0,_pkp=0,_pvp=0,_psi=0,_ppo=0,_pa=0;\n\
                     \x20           PyrCUdeviceptr _dq  = pyr_cuda_acquire_ro({q_buf}, _bq, &_pq);\n\
                     \x20           PyrCUdeviceptr _dkp = pyr_cuda_acquire_ro({kpool_buf}, _bp, &_pkp);\n\
                     \x20           PyrCUdeviceptr _dvp = pyr_cuda_acquire_ro({vpool_buf}, _bp, &_pvp);\n\
                     \x20           PyrCUdeviceptr _dsi = pyr_cuda_acquire_ro({sids_buf}, _bi, &_psi);\n\
                     \x20           PyrCUdeviceptr _dpo = pyr_cuda_acquire_ro({pos_buf}, _bi, &_ppo);\n\
                     \x20           PyrCUdeviceptr _da  = pyr_cuda_acquire_wo({att_buf}, _bq, 0, &_pa);\n\
                     \x20           uint64_t _b64 = (uint64_t){q_buf}_rows, _nh64 = (uint64_t){nh_var}, _nkvh64 = (uint64_t){nkvh_var};\n\
                     \x20           uint64_t _kvg64 = (uint64_t){kvg_var}, _hd64 = (uint64_t){hd_var};\n\
                     \x20           uint64_t _msl64 = (uint64_t){maxslots_var}, _mseq64 = (uint64_t){kpool_buf}_d1;\n\
                     \x20           void *_cu_args[] = {{ &_dq, &_dkp, &_dvp, &_dsi, &_dpo, &_da, &_b64, &_nh64, &_nkvh64, &_kvg64, &_hd64, &_msl64, &_mseq64, &{scale_var} }};\n\
                     \x20           PyrCUresult _lr = (_dq && _dkp && _dvp && _dsi && _dpo && _da) ? pyr_cuda_launch({fn_cache}, (unsigned int)_nh64, (unsigned int)_b64, 1, 32, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({att_buf}, _da, _bq, _pa, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dq, _pq); pyr_cuda_release_ro(_dkp, _pkp); pyr_cuda_release_ro(_dvp, _pvp);\n\
                     \x20           pyr_cuda_release_ro(_dsi, _psi); pyr_cuda_release_ro(_dpo, _ppo);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_b64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::FlashAttnGqaTreeKvCache {
                q_buf, k_buf, v_buf, mask_buf, out_buf, kv_groups_var, past_len_var, scale_var
            }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {q_buf}_d0 > 0 && {q_buf}_d1 > 0 && {q_buf}_d2 > 0 && {q_buf}_d2 <= 256 && {past_len_var} >= 1) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bq = {q_buf}_d0 * {q_buf}_d1 * {q_buf}_d2 * sizeof(float);\n\
                     \x20           size_t _bk = {k_buf}_d0 * {k_buf}_d1 * {k_buf}_d2 * sizeof(float);\n\
                     \x20           size_t _bm = {mask_buf}_rows * {mask_buf}_cols * sizeof(int32_t);\n\
                     \x20           int _pq=0,_pk=0,_pv=0,_pm=0,_po=0;\n\
                     \x20           PyrCUdeviceptr _dq = pyr_cuda_acquire_ro({q_buf}, _bq, &_pq);\n\
                     \x20           PyrCUdeviceptr _dk = pyr_cuda_acquire_ro({k_buf}, _bk, &_pk);\n\
                     \x20           PyrCUdeviceptr _dv = pyr_cuda_acquire_ro({v_buf}, _bk, &_pv);\n\
                     \x20           PyrCUdeviceptr _dm = pyr_cuda_acquire_ro({mask_buf}, _bm, &_pm);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bq, 0, &_po);\n\
                     \x20           uint64_t _h64 = (uint64_t){q_buf}_d0, _sq64 = (uint64_t){q_buf}_d1, _hd64 = (uint64_t){q_buf}_d2;\n\
                     \x20           uint64_t _kms64 = (uint64_t){k_buf}_d1, _kvg64 = (uint64_t){kv_groups_var}, _pl64 = (uint64_t){past_len_var};\n\
                     \x20           void *_cu_args[] = {{ &_dq, &_dk, &_dv, &_dm, &_do, &_h64, &_sq64, &_hd64, &_kms64, &_kvg64, &_pl64, &{scale_var} }};\n\
                     \x20           PyrCUresult _lr = (_dq && _dk && _dv && _dm && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_h64, (unsigned int)_sq64, 1, 32, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bq, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dq, _pq); pyr_cuda_release_ro(_dk, _pk); pyr_cuda_release_ro(_dv, _pv); pyr_cuda_release_ro(_dm, _pm);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_h64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::KvCacheAppendQ8_0_3D { src_buf, dst_q8_buf, dst_s_buf, past_var }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {src_buf}_d0 > 0 && {src_buf}_d1 > 0 && {dst_s_buf}_d2 > 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bs = {src_buf}_d0 * {src_buf}_d1 * {src_buf}_d2 * sizeof(float);\n\
                     \x20           size_t _bq = {dst_q8_buf}_d0 * {dst_q8_buf}_d1 * {dst_q8_buf}_d2;\n\
                     \x20           size_t _bsc = {dst_s_buf}_d0 * {dst_s_buf}_d1 * {dst_s_buf}_d2 * sizeof(uint16_t);\n\
                     \x20           int _ps=0,_pq=0,_psc=0;\n\
                     \x20           PyrCUdeviceptr _ds  = pyr_cuda_acquire_ro({src_buf}, _bs, &_ps);\n\
                     \x20           PyrCUdeviceptr _dq  = pyr_cuda_acquire_wo({dst_q8_buf}, _bq, 1, &_pq);\n\
                     \x20           PyrCUdeviceptr _dsc = pyr_cuda_acquire_wo({dst_s_buf}, _bsc, 1, &_psc);\n\
                     \x20           uint64_t _past64 = (uint64_t){past_var}, _h64 = (uint64_t){src_buf}_d0, _tq64 = (uint64_t){src_buf}_d1;\n\
                     \x20           uint64_t _ms64 = (uint64_t){dst_q8_buf}_d1, _nb64 = (uint64_t){dst_s_buf}_d2;\n\
                     \x20           void *_cu_args[] = {{ &_ds, &_dq, &_dsc, &_past64, &_h64, &_tq64, &_ms64, &_nb64 }};\n\
                     \x20           PyrCUresult _lr = (_ds && _dq && _dsc) ? pyr_cuda_launch({fn_cache}, (unsigned int)_h64, (unsigned int)_tq64, (unsigned int)_nb64, 32, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({dst_q8_buf}, _dq, _bq, _pq, _sr == 0);\n\
                     \x20           pyr_cuda_release_wo({dst_s_buf}, _dsc, _bsc, _psc, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_ds, _ps);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_h64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::FlashAttnGqaDecodeQ8_0 {
                q_buf, kq8_buf, ks_buf, vq8_buf, vs_buf, out_buf, kv_groups_var, cache_len_var, scale_var
            }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {q_buf}_d0 > 0 && {q_buf}_d1 > 0 && {q_buf}_d2 >= 32 && {q_buf}_d2 <= 256 && {cache_len_var} >= 1) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bq = {q_buf}_d0 * {q_buf}_d1 * {q_buf}_d2 * sizeof(float);\n\
                     \x20           size_t _bkq = {kq8_buf}_d0 * {kq8_buf}_d1 * {kq8_buf}_d2;\n\
                     \x20           size_t _bks = {ks_buf}_d0 * {ks_buf}_d1 * {ks_buf}_d2 * sizeof(uint16_t);\n\
                     \x20           int _pq=0,_pkq=0,_pks=0,_pvq=0,_pvs=0,_po=0;\n\
                     \x20           PyrCUdeviceptr _dq  = pyr_cuda_acquire_ro({q_buf}, _bq, &_pq);\n\
                     \x20           PyrCUdeviceptr _dkq = pyr_cuda_acquire_ro({kq8_buf}, _bkq, &_pkq);\n\
                     \x20           PyrCUdeviceptr _dks = pyr_cuda_acquire_ro({ks_buf}, _bks, &_pks);\n\
                     \x20           PyrCUdeviceptr _dvq = pyr_cuda_acquire_ro({vq8_buf}, _bkq, &_pvq);\n\
                     \x20           PyrCUdeviceptr _dvs = pyr_cuda_acquire_ro({vs_buf}, _bks, &_pvs);\n\
                     \x20           PyrCUdeviceptr _do  = pyr_cuda_acquire_wo({out_buf}, _bq, 0, &_po);\n\
                     \x20           uint64_t _h64 = (uint64_t){q_buf}_d0, _sq64 = (uint64_t){q_buf}_d1, _hd64 = (uint64_t){q_buf}_d2;\n\
                     \x20           uint64_t _kms64 = (uint64_t){kq8_buf}_d1, _kvg64 = (uint64_t){kv_groups_var}, _cl64 = (uint64_t){cache_len_var};\n\
                     \x20           void *_cu_args[] = {{ &_dq, &_dkq, &_dks, &_dvq, &_dvs, &_do, &_h64, &_sq64, &_hd64, &_kms64, &_kvg64, &_cl64, &{scale_var} }};\n\
                     \x20           PyrCUresult _lr = (_dq && _dkq && _dks && _dvq && _dvs && _do) ? pyr_cuda_launch({fn_cache}, (unsigned int)_h64, (unsigned int)_sq64, 1, 32, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bq, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dq, _pq); pyr_cuda_release_ro(_dkq, _pkq); pyr_cuda_release_ro(_dks, _pks);\n\
                     \x20           pyr_cuda_release_ro(_dvq, _pvq); pyr_cuda_release_ro(_dvs, _pvs);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_h64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Kernel1D) => {
                let grid_len_expr = func
                    .params
                    .iter()
                    .find(|p| matches!(p.ty, Ty::Slice(_) | Ty::MutSlice(_)))
                    .map(|p| format!("{}_len", p.name))
                    .unwrap_or_else(|| "0".into());

                let _ = writeln!(&mut out, "    if (pyr_cuda_init() && {grid_len_expr} > 0) {{");
                let _ = writeln!(
                    &mut out,
                    "        if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");",
                    func.name
                );
                let _ = writeln!(&mut out, "        if ({fn_cache}) {{");

                let mut dev_ptrs = Vec::new();
                let mut arg_ptrs = Vec::new();
                for p in &func.params {
                    match p.ty {
                        Ty::Slice(e) => {
                            let dvar = format!("_d_{}", p.name);
                            let pvar = format!("_p_{}", p.name);
                            let bsz = format!("{}_len * sizeof({})", p.name, c_elem_ty(e));
                            let _ = writeln!(&mut out, "            int {pvar} = 0;");
                            let _ = writeln!(
                                &mut out,
                                "            PyrCUdeviceptr {dvar} = pyr_cuda_acquire_ro({}, {bsz}, &{pvar});",
                                p.name
                            );
                            dev_ptrs.push((dvar.clone(), pvar, false, p.name.clone(), bsz));
                            arg_ptrs.push(format!("&{dvar}"));
                        }
                        Ty::MutSlice(e) => {
                            let dvar = format!("_d_{}", p.name);
                            let pvar = format!("_p_{}", p.name);
                            let bsz = format!("{}_len * sizeof({})", p.name, c_elem_ty(e));
                            let _ = writeln!(&mut out, "            int {pvar} = 0;");
                            let _ = writeln!(
                                &mut out,
                                "            PyrCUdeviceptr {dvar} = pyr_cuda_acquire_wo({}, {bsz}, 1, &{pvar});",
                                p.name
                            );
                            dev_ptrs.push((dvar.clone(), pvar, true, p.name.clone(), bsz));
                            arg_ptrs.push(format!("&{dvar}"));
                        }
                        Ty::F64 | Ty::F32 | Ty::I64 | Ty::I32 => {
                            arg_ptrs.push(format!("&{}", p.name));
                        }
                        _ => {}
                    }
                }
                let _ = writeln!(&mut out, "            int64_t _grid_n = (int64_t){grid_len_expr};");
                arg_ptrs.push("&_grid_n".into());
                let _ = writeln!(
                    &mut out,
                    "            void *_cu_args[] = {{ {} }};",
                    arg_ptrs.join(", ")
                );
                let _ = writeln!(
                    &mut out,
                    "            unsigned int _gx = (unsigned int)((_grid_n + 255) / 256);\n\
                     \x20           PyrCUresult _lr = pyr_cuda_launch({fn_cache}, _gx, 1, 1, 256, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL);\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);"
                );
                for (dvar, pvar, is_mut, pname, bsz) in &dev_ptrs {
                    if *is_mut {
                        let _ = writeln!(
                            &mut out,
                            "            pyr_cuda_release_wo({pname}, {dvar}, {bsz}, {pvar}, _sr == 0);"
                        );
                    } else {
                        let _ = writeln!(&mut out, "            pyr_cuda_release_ro({dvar}, {pvar});");
                    }
                }
                let _ = writeln!(&mut out, "            if (_sr == 0) {{");
                let _ = writeln!(&mut out, "                g_cuda_dispatches++;");
                let ret_val = match func.ret_ty {
                    Ty::I64 | Ty::I32 => "_grid_n".to_string(),
                    Ty::F64 => "0.0".to_string(),
                    Ty::F32 => "0.0f".to_string(),
                    Ty::Bool => "true".to_string(),
                    _ => "0".to_string(),
                };
                let _ = writeln!(&mut out, "                return ({ret}){ret_val};");
                let _ = writeln!(&mut out, "            }}");
                let _ = writeln!(&mut out, "        }}");
                let _ = writeln!(&mut out, "    }}");
            }
            Some(CudaKernelKind::TensorCoreGemm(plan)) => {
                tensorcore::emit_c_dispatch_tensorcore_gemm(
                    &mut out,
                    func,
                    plan,
                    &fn_cache,
                    ret,
                    is_void_ret,
                );
            }
            Some(CudaKernelKind::TensorCoreFlashAttn(plan)) => {
                flashattn::emit_c_dispatch_tensorcore_flashattn(
                    &mut out,
                    func,
                    plan,
                    &fn_cache,
                    ret,
                    is_void_ret,
                );
            }
            Some(CudaKernelKind::TensorCoreFlashAttnBwd(plan)) => {
                flashattn_bwd::emit_c_dispatch_tensorcore_flashattn_bwd(
                    &mut out,
                    func,
                    plan,
                    &fn_cache,
                    ret,
                    is_void_ret,
                );
            }
            Some(CudaKernelKind::TensorCoreFp8Gemm(plan)) => {
                fp8::emit_c_fp8_tensorcore_dispatch(
                    &mut out,
                    func,
                    plan,
                    &fn_cache,
                    ret,
                    is_void_ret,
                );
            }
            Some(CudaKernelKind::GeneralStructured(plan)) => {
                general::emit_c_dispatch_general_kernel(
                    &mut out,
                    func,
                    plan,
                    &fn_cache,
                    ret,
                    is_void_ret,
                );
            }
            Some(CudaKernelKind::BlackScholesChainF64 {
                spots_buf,
                strikes_buf,
                rates_buf,
                times_buf,
                sigmas_buf,
                out_price_buf,
                out_delta_buf,
            }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {spots_buf}_len > 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bn = {spots_buf}_len * sizeof(double);\n\
                     \x20           int _ps=0,_pk=0,_pr=0,_pt=0,_pv=0,_pop=0,_pod=0;\n\
                     \x20           PyrCUdeviceptr _ds = pyr_cuda_acquire_ro({spots_buf}, _bn, &_ps);\n\
                     \x20           PyrCUdeviceptr _dk = pyr_cuda_acquire_ro({strikes_buf}, _bn, &_pk);\n\
                     \x20           PyrCUdeviceptr _dr = pyr_cuda_acquire_ro({rates_buf}, _bn, &_pr);\n\
                     \x20           PyrCUdeviceptr _dt = pyr_cuda_acquire_ro({times_buf}, _bn, &_pt);\n\
                     \x20           PyrCUdeviceptr _dv = pyr_cuda_acquire_ro({sigmas_buf}, _bn, &_pv);\n\
                     \x20           PyrCUdeviceptr _dop = pyr_cuda_acquire_wo({out_price_buf}, _bn, 0, &_pop);\n\
                     \x20           PyrCUdeviceptr _dod = pyr_cuda_acquire_wo({out_delta_buf}, _bn, 0, &_pod);\n\
                     \x20           uint64_t _n64 = (uint64_t){spots_buf}_len;\n\
                     \x20           void *_cu_args[] = {{ &_ds, &_dk, &_dr, &_dt, &_dv, &_dop, &_dod, &_n64 }};\n\
                     \x20           unsigned int _gx = (unsigned int)((_n64 + 255) / 256);\n\
                     \x20           PyrCUresult _lr = (_ds && _dk && _dr && _dt && _dv && _dop && _dod) ? pyr_cuda_launch({fn_cache}, _gx, 1, 1, 256, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_price_buf}, _dop, _bn, _pop, _sr == 0);\n\
                     \x20           pyr_cuda_release_wo({out_delta_buf}, _dod, _bn, _pod, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_ds, _ps); pyr_cuda_release_ro(_dk, _pk); pyr_cuda_release_ro(_dr, _pr);\n\
                     \x20           pyr_cuda_release_ro(_dt, _pt); pyr_cuda_release_ro(_dv, _pv);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_n64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::MonteCarloGbmF64 {
                out_losses_buf,
                s0_var,
                mu_var,
                sigma_var,
                horizon_var,
                seed_var,
            }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {out_losses_buf}_len > 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bn = {out_losses_buf}_len * sizeof(double);\n\
                     \x20           int _po = 0;\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_losses_buf}, _bn, 0, &_po);\n\
                     \x20           uint64_t _n64 = (uint64_t){out_losses_buf}_len;\n\
                     \x20           void *_cu_args[] = {{ &_do, &{s0_var}, &{mu_var}, &{sigma_var}, &{horizon_var}, &{seed_var}, &_n64 }};\n\
                     \x20           unsigned int _gx = (unsigned int)((_n64 + 255) / 256);\n\
                     \x20           PyrCUresult _lr = (_do) ? pyr_cuda_launch({fn_cache}, _gx, 1, 1, 256, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_losses_buf}, _do, _bn, _po, _sr == 0);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_n64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::CutCrossEntropyFwd {
                hidden_buf,
                weight_buf,
                targets_buf,
                losses_buf,
                lse_buf,
                ignore_var,
            }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {hidden_buf}_rows > 0 && {weight_buf}_rows > 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bh = {hidden_buf}_rows * {hidden_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bw = {weight_buf}_rows * {weight_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bt = {targets_buf}_len * sizeof(int64_t);\n\
                     \x20           size_t _bl = {losses_buf}_len * sizeof(float);\n\
                     \x20           int _ph=0,_pw=0,_pt=0,_plo=0,_pls=0;\n\
                     \x20           PyrCUdeviceptr _dh = pyr_cuda_acquire_ro({hidden_buf}, _bh, &_ph);\n\
                     \x20           PyrCUdeviceptr _dw = pyr_cuda_acquire_ro({weight_buf}, _bw, &_pw);\n\
                     \x20           PyrCUdeviceptr _dt = pyr_cuda_acquire_ro({targets_buf}, _bt, &_pt);\n\
                     \x20           PyrCUdeviceptr _dlo = pyr_cuda_acquire_wo({losses_buf}, _bl, 0, &_plo);\n\
                     \x20           PyrCUdeviceptr _dls = pyr_cuda_acquire_wo({lse_buf}, _bl, 0, &_pls);\n\
                     \x20           uint64_t _n64 = (uint64_t){hidden_buf}_rows;\n\
                     \x20           uint64_t _d64 = (uint64_t){hidden_buf}_cols;\n\
                     \x20           uint64_t _v64 = (uint64_t){weight_buf}_rows;\n\
                     \x20           void *_cu_args[] = {{ &_dh, &_dw, &_dt, &_dlo, &_dls, &{ignore_var}, &_n64, &_d64, &_v64 }};\n\
                     \x20           PyrCUresult _lr = (_dh && _dw && _dt && _dlo && _dls) ? pyr_cuda_launch({fn_cache}, (unsigned int)_n64, 1, 1, 32, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({losses_buf}, _dlo, _bl, _plo, _sr == 0);\n\
                     \x20           pyr_cuda_release_wo({lse_buf}, _dls, _bl, _pls, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dh, _ph); pyr_cuda_release_ro(_dw, _pw); pyr_cuda_release_ro(_dt, _pt);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_n64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::CutCrossEntropyBwdDh {
                hidden_buf,
                weight_buf,
                targets_buf,
                lse_buf,
                dloss_buf,
                d_hidden_buf,
                ignore_var,
            }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {hidden_buf}_rows > 0 && {weight_buf}_rows > 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bh = {hidden_buf}_rows * {hidden_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bw = {weight_buf}_rows * {weight_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bt = {targets_buf}_len * sizeof(int64_t);\n\
                     \x20           size_t _bl = {lse_buf}_len * sizeof(float);\n\
                     \x20           int _ph=0,_pw=0,_pt=0,_pls=0,_pdl=0,_pdh=0;\n\
                     \x20           PyrCUdeviceptr _dh = pyr_cuda_acquire_ro({hidden_buf}, _bh, &_ph);\n\
                     \x20           PyrCUdeviceptr _dw = pyr_cuda_acquire_ro({weight_buf}, _bw, &_pw);\n\
                     \x20           PyrCUdeviceptr _dt = pyr_cuda_acquire_ro({targets_buf}, _bt, &_pt);\n\
                     \x20           PyrCUdeviceptr _dls = pyr_cuda_acquire_ro({lse_buf}, _bl, &_pls);\n\
                     \x20           PyrCUdeviceptr _ddl = pyr_cuda_acquire_ro({dloss_buf}, _bl, &_pdl);\n\
                     \x20           PyrCUdeviceptr _ddh = pyr_cuda_acquire_wo({d_hidden_buf}, _bh, 0, &_pdh);\n\
                     \x20           uint64_t _n64 = (uint64_t){hidden_buf}_rows;\n\
                     \x20           uint64_t _d64 = (uint64_t){hidden_buf}_cols;\n\
                     \x20           uint64_t _v64 = (uint64_t){weight_buf}_rows;\n\
                     \x20           void *_cu_args[] = {{ &_dh, &_dw, &_dt, &_dls, &_ddl, &_ddh, &{ignore_var}, &_n64, &_d64, &_v64 }};\n\
                     \x20           PyrCUresult _lr = (_dh && _dw && _dt && _dls && _ddl && _ddh) ? pyr_cuda_launch({fn_cache}, (unsigned int)_n64, 1, 1, 32, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({d_hidden_buf}, _ddh, _bh, _pdh, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dh, _ph); pyr_cuda_release_ro(_dw, _pw); pyr_cuda_release_ro(_dt, _pt);\n\
                     \x20           pyr_cuda_release_ro(_dls, _pls); pyr_cuda_release_ro(_ddl, _pdl);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_n64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::CutCrossEntropyBwdDw {
                hidden_buf,
                weight_buf,
                targets_buf,
                lse_buf,
                dloss_buf,
                d_weight_buf,
                ignore_var,
            }) => {
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {hidden_buf}_rows > 0 && {weight_buf}_rows > 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bh = {hidden_buf}_rows * {hidden_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bw = {weight_buf}_rows * {weight_buf}_cols * sizeof(float);\n\
                     \x20           size_t _bt = {targets_buf}_len * sizeof(int64_t);\n\
                     \x20           size_t _bl = {lse_buf}_len * sizeof(float);\n\
                     \x20           int _ph=0,_pw=0,_pt=0,_pls=0,_pdl=0,_pdw=0;\n\
                     \x20           PyrCUdeviceptr _dh = pyr_cuda_acquire_ro({hidden_buf}, _bh, &_ph);\n\
                     \x20           PyrCUdeviceptr _dw = pyr_cuda_acquire_ro({weight_buf}, _bw, &_pw);\n\
                     \x20           PyrCUdeviceptr _dt = pyr_cuda_acquire_ro({targets_buf}, _bt, &_pt);\n\
                     \x20           PyrCUdeviceptr _dls = pyr_cuda_acquire_ro({lse_buf}, _bl, &_pls);\n\
                     \x20           PyrCUdeviceptr _ddl = pyr_cuda_acquire_ro({dloss_buf}, _bl, &_pdl);\n\
                     \x20           PyrCUdeviceptr _ddw = pyr_cuda_acquire_wo({d_weight_buf}, _bw, 0, &_pdw);\n\
                     \x20           uint64_t _n64 = (uint64_t){hidden_buf}_rows;\n\
                     \x20           uint64_t _d64 = (uint64_t){hidden_buf}_cols;\n\
                     \x20           uint64_t _v64 = (uint64_t){weight_buf}_rows;\n\
                     \x20           void *_cu_args[] = {{ &_dh, &_dw, &_dt, &_dls, &_ddl, &_ddw, &{ignore_var}, &_n64, &_d64, &_v64 }};\n\
                     \x20           PyrCUresult _lr = (_dh && _dw && _dt && _dls && _ddl && _ddw) ? pyr_cuda_launch({fn_cache}, (unsigned int)_v64, 1, 1, 32, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({d_weight_buf}, _ddw, _bw, _pdw, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dh, _ph); pyr_cuda_release_ro(_dw, _pw); pyr_cuda_release_ro(_dt, _pt);\n\
                     \x20           pyr_cuda_release_ro(_dls, _pls); pyr_cuda_release_ro(_ddl, _pdl);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; return ({ret})_v64; }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::RelL1ReduceF32 { elem, cur_buf, prev_buf, out_buf }) => {
                let elem_bytes = elem.byte_size();
                let shift_vw: u32 = if elem_bytes == 2 { 3 } else { 2 };
                let vw_mask: u64 = (1u64 << shift_vw) - 1;
                let ret_stmt = if is_void_ret {
                    "return;".to_string()
                } else {
                    format!("return ({ret})_n64;")
                };
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {cur_buf}_len > 0 && {out_buf}_len >= 2) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if (!{fn_cache}_pass2) p_cuModuleGetFunction(&{fn_cache}_pass2, g_cuda_mod, \"{}_pass2\");\n\
                     \x20       PyrCUdeviceptr _ds = pyr_cuda_get_reduce_scratch();\n\
                     \x20       if ({fn_cache} && {fn_cache}_pass2 && _ds) {{\n\
                     \x20           size_t _bn = {cur_buf}_len * (size_t){elem_bytes};\n\
                     \x20           size_t _bo = 2u * sizeof(float);\n\
                     \x20           int _pc = 0, _pp = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dc = pyr_cuda_acquire_ro({cur_buf}, _bn, &_pc);\n\
                     \x20           PyrCUdeviceptr _dp = pyr_cuda_acquire_ro({prev_buf}, _bn, &_pp);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bo, 0, &_po);\n\
                     \x20           uint64_t _n64 = (uint64_t){cur_buf}_len;\n\
                     \x20           uint64_t _nvecs = (_n64 + {vw_mask}u) >> {shift_vw};\n\
                     \x20           unsigned int _max_gx = (g_cuda_sm_count > 0) ? (unsigned int)(g_cuda_sm_count * 4) : 256u;\n\
                     \x20           if (_max_gx > 512u) _max_gx = 512u;\n\
                     \x20           unsigned int _gx = (unsigned int)((_nvecs + 255u) / 256u);\n\
                     \x20           if (_gx == 0u) _gx = 1u;\n\
                     \x20           if (_gx > _max_gx) _gx = _max_gx;\n\
                     \x20           uint64_t _nb64 = (uint64_t)_gx;\n\
                     \x20           PyrCUstream _st = pyr_cuda_active_stream();\n\
                     \x20           void *_cu_args[] = {{ &_dc, &_dp, &_ds, &_n64 }};\n\
                     \x20           PyrCUresult _lr1 = (_dc && _dp && _do) ? pyr_cuda_launch({fn_cache}, _gx, 1, 1, 256, 1, 1, 0, _st, _cu_args, NULL) : 1;\n\
                     \x20           void *_p2_args[] = {{ &_ds, &_do, &_nb64 }};\n\
                     \x20           PyrCUresult _lr = (_lr1 == 0) ? pyr_cuda_launch({fn_cache}_pass2, 1, 1, 1, 256, 1, 1, 0, _st, _p2_args, NULL) : _lr1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bo, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dc, _pc); pyr_cuda_release_ro(_dp, _pp);\n\
                     \x20           if (_sr == 0) {{ PYR_CUDA_ATOMIC_INC(g_cuda_dispatches); {ret_stmt} }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name, func.name
                );
            }
            Some(CudaKernelKind::CosineL2ReduceF32 { a_buf, b_buf, out_buf }) => {
                let ret_stmt = if is_void_ret {
                    "return;".to_string()
                } else {
                    format!("return ({ret})_n64;")
                };
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {a_buf}_len > 0 && {out_buf}_len >= 3) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if (!{fn_cache}_pass2) p_cuModuleGetFunction(&{fn_cache}_pass2, g_cuda_mod, \"{}_pass2\");\n\
                     \x20       PyrCUdeviceptr _ds = pyr_cuda_get_reduce_scratch();\n\
                     \x20       if ({fn_cache} && {fn_cache}_pass2 && _ds) {{\n\
                     \x20           size_t _bn = {a_buf}_len * sizeof(float);\n\
                     \x20           size_t _bo = 3u * sizeof(float);\n\
                     \x20           int _pa = 0, _pb = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _da = pyr_cuda_acquire_ro({a_buf}, _bn, &_pa);\n\
                     \x20           PyrCUdeviceptr _db = pyr_cuda_acquire_ro({b_buf}, _bn, &_pb);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bo, 0, &_po);\n\
                     \x20           uint64_t _n64 = (uint64_t){a_buf}_len;\n\
                     \x20           uint64_t _nvecs = (_n64 + 3u) >> 2;\n\
                     \x20           unsigned int _max_gx = (g_cuda_sm_count > 0) ? (unsigned int)(g_cuda_sm_count * 4) : 256u;\n\
                     \x20           if (_max_gx > 512u) _max_gx = 512u;\n\
                     \x20           unsigned int _gx = (unsigned int)((_nvecs + 255u) / 256u);\n\
                     \x20           if (_gx == 0u) _gx = 1u;\n\
                     \x20           if (_gx > _max_gx) _gx = _max_gx;\n\
                     \x20           uint64_t _nb64 = (uint64_t)_gx;\n\
                     \x20           PyrCUstream _st = pyr_cuda_active_stream();\n\
                     \x20           void *_cu_args[] = {{ &_da, &_db, &_ds, &_n64 }};\n\
                     \x20           PyrCUresult _lr1 = (_da && _db && _do) ? pyr_cuda_launch({fn_cache}, _gx, 1, 1, 256, 1, 1, 0, _st, _cu_args, NULL) : 1;\n\
                     \x20           void *_p2_args[] = {{ &_ds, &_do, &_nb64 }};\n\
                     \x20           PyrCUresult _lr = (_lr1 == 0) ? pyr_cuda_launch({fn_cache}_pass2, 1, 1, 1, 256, 1, 1, 0, _st, _p2_args, NULL) : _lr1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bo, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_da, _pa); pyr_cuda_release_ro(_db, _pb);\n\
                     \x20           if (_sr == 0) {{ PYR_CUDA_ATOMIC_INC(g_cuda_dispatches); {ret_stmt} }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name, func.name
                );
            }
            Some(CudaKernelKind::MeanVarReduceF32 { x_buf, out_buf }) => {
                let ret_stmt = if is_void_ret {
                    "return;".to_string()
                } else {
                    format!("return ({ret})_n64;")
                };
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {x_buf}_len > 0 && {out_buf}_len >= 2) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if (!{fn_cache}_pass2) p_cuModuleGetFunction(&{fn_cache}_pass2, g_cuda_mod, \"{}_pass2\");\n\
                     \x20       PyrCUdeviceptr _ds = pyr_cuda_get_reduce_scratch();\n\
                     \x20       if ({fn_cache} && {fn_cache}_pass2 && _ds) {{\n\
                     \x20           size_t _bn = {x_buf}_len * sizeof(float);\n\
                     \x20           size_t _bo = 2u * sizeof(float);\n\
                     \x20           int _px = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dx = pyr_cuda_acquire_ro({x_buf}, _bn, &_px);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bo, 0, &_po);\n\
                     \x20           uint64_t _n64 = (uint64_t){x_buf}_len;\n\
                     \x20           uint64_t _nvecs = (_n64 + 3u) >> 2;\n\
                     \x20           unsigned int _max_gx = (g_cuda_sm_count > 0) ? (unsigned int)(g_cuda_sm_count * 4) : 256u;\n\
                     \x20           if (_max_gx > 512u) _max_gx = 512u;\n\
                     \x20           unsigned int _gx = (unsigned int)((_nvecs + 255u) / 256u);\n\
                     \x20           if (_gx == 0u) _gx = 1u;\n\
                     \x20           if (_gx > _max_gx) _gx = _max_gx;\n\
                     \x20           uint64_t _nb64 = (uint64_t)_gx;\n\
                     \x20           PyrCUstream _st = pyr_cuda_active_stream();\n\
                     \x20           void *_cu_args[] = {{ &_dx, &_ds, &_n64 }};\n\
                     \x20           PyrCUresult _lr1 = (_dx && _do) ? pyr_cuda_launch({fn_cache}, _gx, 1, 1, 256, 1, 1, 0, _st, _cu_args, NULL) : 1;\n\
                     \x20           void *_p2_args[] = {{ &_ds, &_do, &_nb64 }};\n\
                     \x20           PyrCUresult _lr = (_lr1 == 0) ? pyr_cuda_launch({fn_cache}_pass2, 1, 1, 1, 256, 1, 1, 0, _st, _p2_args, NULL) : _lr1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bo, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dx, _px);\n\
                     \x20           if (_sr == 0) {{ PYR_CUDA_ATOMIC_INC(g_cuda_dispatches); {ret_stmt} }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name, func.name
                );
            }
            Some(CudaKernelKind::RowLogSumExpMaxF32 { x_buf, lse_buf, max_buf }) => {
                let ret_stmt = if is_void_ret {
                    "return;".to_string()
                } else {
                    format!("return ({ret})_r64;")
                };
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {x_buf}_rows > 0 && {x_buf}_cols > 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if (!{fn_cache}_splitk) p_cuModuleGetFunction(&{fn_cache}_splitk, g_cuda_mod, \"{}_splitk\");\n\
                     \x20       if (!{fn_cache}_combine) p_cuModuleGetFunction(&{fn_cache}_combine, g_cuda_mod, \"{}_combine\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           size_t _bx = {x_buf}_rows * {x_buf}_cols * sizeof(float);\n\
                     \x20           size_t _br = {x_buf}_rows * sizeof(float);\n\
                     \x20           int _px = 0, _pl = 0, _pm = 0;\n\
                     \x20           PyrCUdeviceptr _dx = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _dl = pyr_cuda_acquire_wo({lse_buf}, _br, 0, &_pl);\n\
                     \x20           PyrCUdeviceptr _dm = pyr_cuda_acquire_wo({max_buf}, _br, 0, &_pm);\n\
                     \x20           uint64_t _r64 = (uint64_t){x_buf}_rows, _c64 = (uint64_t){x_buf}_cols;\n\
                     \x20           PyrCUstream _st = pyr_cuda_active_stream();\n\
                     \x20           PyrCUresult _lr = (_dx && _dl && _dm) ? 0 : 1;\n\
                     \x20           if (_lr == 0) {{\n\
                     \x20               uint64_t _target_ctas = (uint64_t)(g_cuda_sm_count > 0 ? g_cuda_sm_count * 2 : 64);\n\
                     \x20               uint64_t _splits = 1u;\n\
                     \x20               if ({fn_cache}_splitk && {fn_cache}_combine && _r64 < _target_ctas && _c64 >= 4096u) {{\n\
                     \x20                   _splits = (_target_ctas + _r64 - 1u) / _r64;\n\
                     \x20                   if (_splits > 16u) _splits = 16u;\n\
                     \x20                   if (_c64 / _splits < 1024u) _splits = _c64 / 1024u;\n\
                     \x20               }}\n\
                     \x20               if (_splits > 1u) {{\n\
                     \x20                   size_t _pbytes = (((size_t)_r64 * (size_t)_splits * sizeof(float) + 255u) & ~(size_t)255u);\n\
                     \x20                   PyrCUdeviceptr _sc = pyr_cuda_get_scan_scratch(_pbytes * 2u);\n\
                     \x20                   if (_sc) {{\n\
                     \x20                       g_cuda_scan_gen = 0;\n\
                     \x20                       PyrCUdeviceptr _dpm = _sc;\n\
                     \x20                       PyrCUdeviceptr _dpd = _sc + _pbytes;\n\
                     \x20                       void *_sk_args[] = {{ &_dx, &_dpm, &_dpd, &_r64, &_c64, &_splits }};\n\
                     \x20                       _lr = pyr_cuda_launch({fn_cache}_splitk, (unsigned int)_r64, (unsigned int)_splits, 1, 256, 1, 1, 0, _st, _sk_args, NULL);\n\
                     \x20                       if (_lr == 0) {{\n\
                     \x20                           void *_cb_args[] = {{ &_dpm, &_dpd, &_dl, &_dm, &_r64, &_splits }};\n\
                     \x20                           _lr = pyr_cuda_launch({fn_cache}_combine, (unsigned int)_r64, 1, 1, 32, 1, 1, 0, _st, _cb_args, NULL);\n\
                     \x20                       }}\n\
                     \x20                   }} else {{\n\
                     \x20                       void *_cu_args[] = {{ &_dx, &_dl, &_dm, &_r64, &_c64 }};\n\
                     \x20                       _lr = pyr_cuda_launch({fn_cache}, (unsigned int)_r64, 1, 1, 256, 1, 1, 0, _st, _cu_args, NULL);\n\
                     \x20                   }}\n\
                     \x20               }} else {{\n\
                     \x20                   void *_cu_args[] = {{ &_dx, &_dl, &_dm, &_r64, &_c64 }};\n\
                     \x20                   _lr = pyr_cuda_launch({fn_cache}, (unsigned int)_r64, 1, 1, 256, 1, 1, 0, _st, _cu_args, NULL);\n\
                     \x20               }}\n\
                     \x20           }}\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({lse_buf}, _dl, _br, _pl, _sr == 0);\n\
                     \x20           pyr_cuda_release_wo({max_buf}, _dm, _br, _pm, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dx, _px);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; {ret_stmt} }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name, func.name, func.name
                );
            }
            Some(CudaKernelKind::CfgCombineRescaleF32 {
                cond_buf,
                uncond_buf,
                gs_var,
                rf_var,
                out_buf,
            }) => {
                let ret_stmt = if is_void_ret {
                    "return;".to_string()
                } else {
                    format!("return ({ret})_n64;")
                };
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {cond_buf}_len > 0) {{\n\
                     \x20       if (!{fn_cache}_reduce) p_cuModuleGetFunction(&{fn_cache}_reduce, g_cuda_mod, \"{}_reduce\");\n\
                     \x20       if (!{fn_cache}_pass2) p_cuModuleGetFunction(&{fn_cache}_pass2, g_cuda_mod, \"{}_pass2\");\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       PyrCUdeviceptr _ds = pyr_cuda_get_reduce_scratch();\n\
                     \x20       if ({fn_cache}_reduce && {fn_cache}_pass2 && {fn_cache} && _ds) {{\n\
                     \x20           size_t _bn = {cond_buf}_len * sizeof(float);\n\
                     \x20           int _pc = 0, _pu = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dc = pyr_cuda_acquire_ro({cond_buf}, _bn, &_pc);\n\
                     \x20           PyrCUdeviceptr _du = pyr_cuda_acquire_ro({uncond_buf}, _bn, &_pu);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bn, 0, &_po);\n\
                     \x20           uint64_t _n64 = (uint64_t){cond_buf}_len;\n\
                     \x20           unsigned int _gx_r = (unsigned int)((_n64 + 255u) / 256u);\n\
                     \x20           if (_gx_r > 512u) _gx_r = 512u;\n\
                     \x20           uint64_t _nb64 = (uint64_t)_gx_r;\n\
                     \x20           unsigned int _gx_a = (unsigned int)((_n64 + 255u) / 256u);\n\
                     \x20           if (_gx_a > 4096u) _gx_a = 4096u;\n\
                     \x20           PyrCUdeviceptr _ds_out = _ds + 8192u;\n\
                     \x20           PyrCUstream _st = pyr_cuda_active_stream();\n\
                     \x20           void *_r_args[] = {{ &_dc, &_du, &_ds, &{gs_var}, &_n64 }};\n\
                     \x20           PyrCUresult _lr1 = (_dc && _du && _do) ? pyr_cuda_launch({fn_cache}_reduce, _gx_r, 1, 1, 256, 1, 1, 0, _st, _r_args, NULL) : 1;\n\
                     \x20           void *_p2_args[] = {{ &_ds, &_ds_out, &_nb64 }};\n\
                     \x20           PyrCUresult _lr1b = (_lr1 == 0) ? pyr_cuda_launch({fn_cache}_pass2, 1, 1, 1, 256, 1, 1, 0, _st, _p2_args, NULL) : _lr1;\n\
                     \x20           void *_a_args[] = {{ &_dc, &_du, &_ds_out, &_do, &{gs_var}, &{rf_var}, &_n64 }};\n\
                     \x20           PyrCUresult _lr2 = (_lr1b == 0) ? pyr_cuda_launch({fn_cache}, _gx_a, 1, 1, 256, 1, 1, 0, _st, _a_args, NULL) : _lr1b;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr2);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bn, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dc, _pc); pyr_cuda_release_ro(_du, _pu);\n\
                     \x20           if (_sr == 0) {{ PYR_CUDA_ATOMIC_INC(g_cuda_dispatches); {ret_stmt} }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name, func.name, func.name
                );
            }
            Some(CudaKernelKind::PrefixScanI32 { x_buf, out_buf }) => {
                let ret_stmt = if is_void_ret {
                    "return;".to_string()
                } else {
                    format!("return ({ret})_n64;")
                };
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {x_buf}_len > 0 && {out_buf}_len == {x_buf}_len) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           uint64_t _n64 = (uint64_t){x_buf}_len;\n\
                     \x20           size_t _bn = (size_t)_n64 * sizeof(int32_t);\n\
                     \x20           int _px = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dx = pyr_cuda_acquire_ro({x_buf}, _bn, &_px);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bn, 0, &_po);\n\
                     \x20           PyrCUstream _st = pyr_cuda_active_stream();\n\
                     \x20           PyrCUresult _lr = (_dx && _do) ? 0 : 1;\n\
                     \x20           if (_lr == 0) {{\n\
                     \x20               uint64_t _ntiles = (_n64 + 1023u) / 1024u;\n\
                     \x20               PyrCUdeviceptr _desc = 0;\n\
                     \x20               uint32_t _gen = 1u;\n\
                     \x20               if (_ntiles > 1u) {{\n\
                     \x20                   size_t _dbytes = (size_t)_ntiles * 8u;\n\
                     \x20                   _desc = pyr_cuda_get_scan_scratch(_dbytes);\n\
                     \x20                   if (!_desc) {{\n\
                     \x20                       _lr = 1;\n\
                     \x20                   }} else if (g_cuda_scan_gen == 0u || g_cuda_capturing || g_cuda_scan_gen >= 0x1FFFFFFFu) {{\n\
                     \x20                       _lr = pyr_cuda_zero_f32_async(_desc, g_cuda_scan_scratch_cap / 4u, _st);\n\
                     \x20                       _gen = 1u;\n\
                     \x20                       g_cuda_scan_gen = (_lr == 0 && !g_cuda_capturing) ? 2u : 0u;\n\
                     \x20                   }} else {{\n\
                     \x20                       _gen = g_cuda_scan_gen++;\n\
                     \x20                   }}\n\
                     \x20               }}\n\
                     \x20               if (_lr == 0) {{\n\
                     \x20                   void *_a1[] = {{ &_dx, &_do, &_desc, &_n64, &_gen }};\n\
                     \x20                   _lr = pyr_cuda_launch({fn_cache}, (unsigned int)_ntiles, 1, 1, 256, 1, 1, 0, _st, _a1, NULL);\n\
                     \x20                   if (_lr != 0) g_cuda_scan_gen = 0u;\n\
                     \x20               }}\n\
                     \x20           }}\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bn, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dx, _px);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; {ret_stmt} }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::VideoBcthwToBthwcU8 { elem, src_buf, low_var, scale_var, out_buf }) => {
                let elem_bytes = elem.byte_size();
                let vw: u64 = if elem_bytes == 2 { 8 } else { 4 };
                let shift_vw: u32 = if elem_bytes == 2 { 3 } else { 2 };
                let out_align_mask: u64 = if elem_bytes == 2 { 7 } else { 3 };
                let ret_stmt = if is_void_ret {
                    "return;".to_string()
                } else {
                    format!("return ({ret})((int64_t){out_buf}_rows * (int64_t){src_buf}_d1);")
                };
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {src_buf}_d0 > 0 && {src_buf}_d1 > 0 && {src_buf}_d2 > 0 && {out_buf}_rows > 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if (!{fn_cache}_scalar) p_cuModuleGetFunction(&{fn_cache}_scalar, g_cuda_mod, \"{}_scalar\");\n\
                     \x20       if ({fn_cache} && {fn_cache}_scalar) {{\n\
                     \x20           uint64_t _b64 = (uint64_t){src_buf}_d0;\n\
                     \x20           uint64_t _c64 = (uint64_t){src_buf}_d1;\n\
                     \x20           uint64_t _s64 = (uint64_t){src_buf}_d2;\n\
                     \x20           uint64_t _rows64 = (uint64_t){out_buf}_rows;\n\
                     \x20           size_t _bs = (size_t)_b64 * (size_t)_c64 * (size_t)_s64 * (size_t){elem_bytes};\n\
                     \x20           size_t _bo = (size_t)_rows64 * (size_t){out_buf}_cols;\n\
                     \x20           int _ps = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _ds = pyr_cuda_acquire_ro({src_buf}, _bs, &_ps);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bo, 0, &_po);\n\
                     \x20           float _low = (float){low_var};\n\
                     \x20           float _scale = (float){scale_var};\n\
                     \x20           PyrCUstream _st = pyr_cuda_active_stream();\n\
                     \x20           PyrCUresult _lr = 1;\n\
                     \x20           if (_ds && _do) {{\n\
                     \x20               if (_c64 == 3u && _rows64 == _b64 * _s64 && (_s64 & ({vw}u - 1u)) == 0u && (((uint64_t)_ds & 15u) == 0u) && (((uint64_t)_do & {out_align_mask}u) == 0u)) {{\n\
                     \x20                   uint64_t _ng = _b64 * (_s64 >> {shift_vw});\n\
                     \x20                   unsigned int _gx = (unsigned int)((_ng + 255u) / 256u);\n\
                     \x20                   void *_vargs[] = {{ &_ds, &_b64, &_s64, &_low, &_scale, &_do }};\n\
                     \x20                   _lr = pyr_cuda_launch({fn_cache}, _gx, 1, 1, 256, 1, 1, 0, _st, _vargs, NULL);\n\
                     \x20               }} else {{\n\
                     \x20                   unsigned int _gx = (unsigned int)((_rows64 + 255u) / 256u);\n\
                     \x20                   void *_sargs[] = {{ &_ds, &_b64, &_c64, &_s64, &_low, &_scale, &_do, &_rows64 }};\n\
                     \x20                   _lr = pyr_cuda_launch({fn_cache}_scalar, _gx, 1, 1, 256, 1, 1, 0, _st, _sargs, NULL);\n\
                     \x20               }}\n\
                     \x20           }}\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bo, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_ds, _ps);\n\
                     \x20           if (_sr == 0) {{ PYR_CUDA_ATOMIC_INC(g_cuda_dispatches); {ret_stmt} }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name, func.name
                );
            }
            Some(CudaKernelKind::Snake1d { elem, x_buf, alpha_buf, beta_buf, t_dim_var, eps_var, out_buf }) => {
                let elem_bytes = elem.byte_size();
                let vw: u64 = if elem_bytes == 2 { 8 } else { 4 };
                let ret_stmt = if is_void_ret {
                    "return;".to_string()
                } else {
                    format!("return ({ret})_n64;")
                };
                let (beta_acq, beta_ok, beta_rel, beta_arg_2d, beta_arg_1d) = if let Some(bb) = beta_buf {
                    (
                        format!(
                            "            int _pb = 0;\n\
                             \x20           PyrCUdeviceptr _db = pyr_cuda_acquire_ro({bb}, (size_t)_c64 * sizeof(float), &_pb);\n"
                        ),
                        " && _db",
                        " pyr_cuda_release_ro(_db, _pb);",
                        "&_db, ",
                        "&_db, ",
                    )
                } else {
                    (String::new(), "", "", "", "")
                };
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {x_buf}_len > 0 && {alpha_buf}_len > 0 && {t_dim_var} > 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if (!{fn_cache}_scalar) p_cuModuleGetFunction(&{fn_cache}_scalar, g_cuda_mod, \"{}_scalar\");\n\
                     \x20       if ({fn_cache} && {fn_cache}_scalar) {{\n\
                     \x20           uint64_t _n64 = (uint64_t){x_buf}_len;\n\
                     \x20           uint64_t _c64 = (uint64_t){alpha_buf}_len;\n\
                     \x20           uint64_t _t64 = (uint64_t){t_dim_var};\n\
                     \x20           float _eps = (float){eps_var};\n\
                     \x20           size_t _bx = (size_t)_n64 * (size_t){elem_bytes};\n\
                     \x20           int _px = 0, _pa = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _dx = pyr_cuda_acquire_ro({x_buf}, _bx, &_px);\n\
                     \x20           PyrCUdeviceptr _da = pyr_cuda_acquire_ro({alpha_buf}, (size_t)_c64 * sizeof(float), &_pa);\n\
                     {beta_acq}\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bx, 0, &_po);\n\
                     \x20           PyrCUstream _st = pyr_cuda_active_stream();\n\
                     \x20           PyrCUresult _lr = 1;\n\
                     \x20           if (_dx && _da{beta_ok} && _do) {{\n\
                     \x20               uint64_t _bc64 = _n64 / _t64;\n\
                     \x20               if ((_n64 % _t64) == 0u && _bc64 >= 1u && _bc64 <= 65535u) {{\n\
                     \x20                   uint64_t _tvecs = (_t64 + {vw}u - 1u) / {vw}u;\n\
                     \x20                   unsigned int _gx = (unsigned int)((_tvecs + 255u) / 256u);\n\
                     \x20                   void *_vargs[] = {{ &_dx, &_da, {beta_arg_2d}&_c64, &_t64, &_eps, &_do }};\n\
                     \x20                   _lr = pyr_cuda_launch({fn_cache}, _gx, (unsigned int)_bc64, 1, 256, 1, 1, 0, _st, _vargs, NULL);\n\
                     \x20               }} else {{\n\
                     \x20                   unsigned int _gx = (unsigned int)((_n64 + 255u) / 256u);\n\
                     \x20                   void *_sargs[] = {{ &_dx, &_da, {beta_arg_1d}&_c64, &_t64, &_eps, &_do, &_n64 }};\n\
                     \x20                   _lr = pyr_cuda_launch({fn_cache}_scalar, _gx, 1, 1, 256, 1, 1, 0, _st, _sargs, NULL);\n\
                     \x20               }}\n\
                     \x20           }}\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bx, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_dx, _px); pyr_cuda_release_ro(_da, _pa);{beta_rel}\n\
                     \x20           if (_sr == 0) {{ PYR_CUDA_ATOMIC_INC(g_cuda_dispatches); {ret_stmt} }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name, func.name
                );
            }
            Some(CudaKernelKind::Seedvr2SrgbToLabF32 { src_buf, out_buf }) => {
                let ret_stmt = if is_void_ret {
                    "return;".to_string()
                } else {
                    format!("return ({ret})_hw64;")
                };
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {src_buf}_rows == 3 && {src_buf}_cols > 0 && {out_buf}_rows == 3 && {out_buf}_cols == {src_buf}_cols) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           uint64_t _hw64 = (uint64_t){src_buf}_cols;\n\
                     \x20           size_t _bs = 3u * (size_t)_hw64 * sizeof(float);\n\
                     \x20           int _ps = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _ds = pyr_cuda_acquire_ro({src_buf}, _bs, &_ps);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bs, 0, &_po);\n\
                     \x20           PyrCUstream _st = pyr_cuda_active_stream();\n\
                     \x20           uint64_t _nv = (_hw64 + 3u) >> 2;\n\
                     \x20           unsigned int _gx = (unsigned int)((_nv + 255u) / 256u);\n\
                     \x20           void *_vargs[] = {{ &_ds, &_do, &_hw64 }};\n\
                     \x20           PyrCUresult _lr = (_ds && _do) ? pyr_cuda_launch({fn_cache}, _gx, 1, 1, 256, 1, 1, 0, _st, _vargs, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bs, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_ds, _ps);\n\
                     \x20           if (_sr == 0) {{ PYR_CUDA_ATOMIC_INC(g_cuda_dispatches); {ret_stmt} }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Seedvr2LabToSrgbU8HwcF32 { src_buf, out_buf }) => {
                let ret_stmt = if is_void_ret {
                    "return;".to_string()
                } else {
                    format!("return ({ret})_hw64;")
                };
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {src_buf}_rows == 3 && {src_buf}_cols > 0 && {out_buf}_rows == {src_buf}_cols && {out_buf}_cols == 3) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           uint64_t _hw64 = (uint64_t){src_buf}_cols;\n\
                     \x20           size_t _bs = 3u * (size_t)_hw64 * sizeof(float);\n\
                     \x20           size_t _bo = 3u * (size_t)_hw64;\n\
                     \x20           int _ps = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _ds = pyr_cuda_acquire_ro({src_buf}, _bs, &_ps);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bo, 0, &_po);\n\
                     \x20           PyrCUstream _st = pyr_cuda_active_stream();\n\
                     \x20           uint64_t _nv = (_hw64 + 3u) >> 2;\n\
                     \x20           unsigned int _gx = (unsigned int)((_nv + 255u) / 256u);\n\
                     \x20           void *_vargs[] = {{ &_ds, &_do, &_hw64 }};\n\
                     \x20           PyrCUresult _lr = (_ds && _do) ? pyr_cuda_launch({fn_cache}, _gx, 1, 1, 256, 1, 1, 0, _st, _vargs, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bo, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_ds, _ps);\n\
                     \x20           if (_sr == 0) {{ PYR_CUDA_ATOMIC_INC(g_cuda_dispatches); {ret_stmt} }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::Seedvr2AtrousLowpass121F32 { src_buf, radius_var, out_buf }) => {
                let ret_stmt = if is_void_ret {
                    "return;".to_string()
                } else {
                    format!("return ({ret}){out_buf}_len;")
                };
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {src_buf}_d0 > 0 && {src_buf}_d1 > 0 && {src_buf}_d2 > 0 && {src_buf}_d0 <= 65535 && {src_buf}_d1 <= 65535 && (uint64_t){out_buf}_len == (uint64_t){src_buf}_d0 * (uint64_t){src_buf}_d1 * (uint64_t){src_buf}_d2) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           uint32_t _c32 = (uint32_t){src_buf}_d0;\n\
                     \x20           uint32_t _h32 = (uint32_t){src_buf}_d1;\n\
                     \x20           uint32_t _w32 = (uint32_t){src_buf}_d2;\n\
                     \x20           uint32_t _r32 = (uint32_t){radius_var};\n\
                     \x20           size_t _bs = (size_t){out_buf}_len * sizeof(float);\n\
                     \x20           int _ps = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _ds = pyr_cuda_acquire_ro({src_buf}, _bs, &_ps);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bs, 0, &_po);\n\
                     \x20           PyrCUstream _st = pyr_cuda_active_stream();\n\
                     \x20           uint32_t _wv = (_w32 + 3u) >> 2;\n\
                     \x20           unsigned int _gx = (unsigned int)((_wv + 127u) / 128u);\n\
                     \x20           void *_vargs[] = {{ &_ds, &_do, &_h32, &_w32, &_r32 }};\n\
                     \x20           PyrCUresult _lr = (_ds && _do) ? pyr_cuda_launch({fn_cache}, _gx, _h32, _c32, 128, 1, 1, 0, _st, _vargs, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bs, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_ds, _ps);\n\
                     \x20           if (_sr == 0) {{ PYR_CUDA_ATOMIC_INC(g_cuda_dispatches); {ret_stmt} }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            Some(CudaKernelKind::ScatterMinI32 { idx_buf, val_buf, out_buf }) => {
                let ret_stmt = if is_void_ret {
                    "return;".to_string()
                } else {
                    format!("return ({ret})_n64;")
                };
                let _ = writeln!(
                    &mut out,
                    "    if (pyr_cuda_init() && {idx_buf}_len > 0 && {val_buf}_len == {idx_buf}_len && {out_buf}_len > 0) {{\n\
                     \x20       if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{}\");\n\
                     \x20       if ({fn_cache}) {{\n\
                     \x20           uint64_t _n64 = (uint64_t){idx_buf}_len;\n\
                     \x20           uint64_t _m64 = (uint64_t){out_buf}_len;\n\
                     \x20           size_t _bn = (size_t)_n64 * sizeof(int32_t);\n\
                     \x20           size_t _bm = (size_t)_m64 * sizeof(int32_t);\n\
                     \x20           int _pi = 0, _pv = 0, _po = 0;\n\
                     \x20           PyrCUdeviceptr _di = pyr_cuda_acquire_ro({idx_buf}, _bn, &_pi);\n\
                     \x20           PyrCUdeviceptr _dv = pyr_cuda_acquire_ro({val_buf}, _bn, &_pv);\n\
                     \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({out_buf}, _bm, 1, &_po);\n\
                     \x20           unsigned int _gx = (unsigned int)((_n64 + 255u) / 256u);\n\
                     \x20           if (_gx > 65535u) _gx = 65535u;\n\
                     \x20           void *_cu_args[] = {{ &_di, &_dv, &_do, &_n64, &_m64 }};\n\
                     \x20           PyrCUresult _lr = (_di && _dv && _do) ? pyr_cuda_launch({fn_cache}, _gx, 1, 1, 256, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
                     \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
                     \x20           pyr_cuda_release_wo({out_buf}, _do, _bm, _po, _sr == 0);\n\
                     \x20           pyr_cuda_release_ro(_di, _pi); pyr_cuda_release_ro(_dv, _pv);\n\
                     \x20           if (_sr == 0) {{ g_cuda_dispatches++; {ret_stmt} }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    func.name
                );
            }
            None => {}
        }
        if kind_opt.is_some() {
            let _ = writeln!(
                &mut out,
                "    if (pyr_cuda_is_strict()) pyr_cuda_strict_fail(\"{}\");",
                func.name
            );
        }
        // Never dereference live GPU device pointers on CPU fallback!
        if is_void_ret {
            let _ = writeln!(
                &mut out,
                "    if (g_cuda_live_dev_count > 0) {{ g_cuda_live_dev_failed = 1; return; }}"
            );
        } else {
            let zero_ret = match func.ret_ty {
                Ty::F64 => "0.0",
                Ty::F32 => "0.0f",
                Ty::F16 => "pyr_f32_to_f16(0.0f)",
                Ty::Bool => "false",
                _ => "0",
            };
            let _ = writeln!(
                &mut out,
                "    if (g_cuda_live_dev_count > 0) {{ g_cuda_live_dev_failed = 1; return ({ret}){zero_ret}; }}"
            );
        }
        let _ = writeln!(&mut out, "    g_cuda_cpu_fallbacks++;");
        if is_void_ret {
            let _ = writeln!(&mut out, "    nytro_cpu_fn_{}({call_args});", func.name);
        } else {
            let _ = writeln!(&mut out, "    return nytro_cpu_fn_{}({call_args});", func.name);
        }
        let _ = writeln!(&mut out, "}}\n");
    }

    // Shared CUDA Graph cache cleanup
    let _ = writeln!(
        &mut out,
        "static void pyr_cuda_graphs_clear_all(void) {{\n\
         \x20   for (int i = 0; i < PYR_CUDA_GRAPH_CAP; i++) {{\n\
         \x20       if (g_cuda_graphs[i].active) {{\n\
         \x20           if (p_cuGraphExecDestroy && g_cuda_graphs[i].exec) p_cuGraphExecDestroy(g_cuda_graphs[i].exec);\n\
         \x20           g_cuda_graphs[i].active = 0;\n\
         \x20           g_cuda_graphs[i].exec = NULL;\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n\n\
         #ifndef NYTRO_NATIVE_NO_PYTHON\n\
         static PyObject *pyr_cuda_pin_impl(PyObject *obj, int device_only) {{\n\
         \x20   if (!pyr_cuda_init()) Py_RETURN_FALSE;\n\
         \x20   Py_buffer view;\n\
         \x20   if (PyObject_GetBuffer(obj, &view, PyBUF_SIMPLE) != 0) return NULL;\n\
         \x20   size_t bytes = (size_t)view.len;\n\
         \x20   PyrCUdeviceptr ex_dp = 0;\n\
         \x20   PyrCudaPinEntry *ex = pyr_cuda_pin_find_range(view.buf, bytes, &ex_dp);\n\
         \x20   if (ex) {{\n\
         \x20       if (bytes > 0) p_cuMemcpyHtoD(ex_dp, view.buf, bytes);\n\
         \x20       if (ex->host_ptr == view.buf && ex->bytes == bytes) ex->device_only = device_only;\n\
         \x20       PyBuffer_Release(&view);\n\
         \x20       Py_RETURN_TRUE;\n\
         \x20   }}\n\
         \x20   /* Promote any smaller sub-slice pins contained inside this parent buffer */\n\
         \x20   uintptr_t np0 = (uintptr_t)view.buf;\n\
         \x20   uintptr_t np1 = np0 + bytes;\n\
         \x20   if (np1 >= np0) {{\n\
         \x20       for (size_t i = 0; i < PYR_CUDA_PIN_CAP; i++) {{\n\
         \x20           if (g_cuda_pins[i].active == 1) {{\n\
         \x20               uintptr_t e0 = (uintptr_t)g_cuda_pins[i].host_ptr;\n\
         \x20               uintptr_t e1 = e0 + g_cuda_pins[i].bytes;\n\
         \x20               if (e0 >= np0 && e1 <= np1) {{\n\
         \x20                   if (p_cuMemFree && g_cuda_pins[i].dptr && !g_cuda_pins[i].external_dptr) p_cuMemFree(g_cuda_pins[i].dptr);\n\
         \x20                   PyBuffer_Release(&g_cuda_pins[i].view);\n\
         \x20                   g_cuda_pin_bytes -= g_cuda_pins[i].bytes;\n\
         \x20                   g_cuda_pin_count--;\n\
         \x20                   g_cuda_pins[i].active = 2;\n\
         \x20                   g_cuda_pins[i].host_ptr = NULL;\n\
         \x20                   g_cuda_pins[i].dptr = 0;\n\
         \x20                   g_cuda_pins[i].external_dptr = 0;\n\
         \x20               }}\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   if (g_cuda_pin_count >= PYR_CUDA_PIN_CAP - 64) {{\n\
         \x20       PyBuffer_Release(&view);\n\
         \x20       PyErr_SetString(PyExc_RuntimeError, \"Nytro CUDA pin table full (4096 entries)\");\n\
         \x20       return NULL;\n\
         \x20   }}\n\
         \x20   PyrCUdeviceptr dptr = 0;\n\
         \x20   if (p_cuMemAlloc(&dptr, bytes > 0 ? bytes : 16) != 0) {{\n\
         \x20       PyBuffer_Release(&view);\n\
         \x20       PyErr_SetString(PyExc_RuntimeError, \"cuMemAlloc failed while pinning buffer\");\n\
         \x20       return NULL;\n\
         \x20   }}\n\
         \x20   if (bytes > 0 && p_cuMemcpyHtoD(dptr, view.buf, bytes) != 0) {{\n\
         \x20       p_cuMemFree(dptr);\n\
         \x20       PyBuffer_Release(&view);\n\
         \x20       PyErr_SetString(PyExc_RuntimeError, \"cuMemcpyHtoD failed while pinning buffer\");\n\
         \x20       return NULL;\n\
         \x20   }}\n\
         \x20   size_t slot = pyr_cuda_pin_hash(view.buf);\n\
         \x20   while (g_cuda_pins[slot].active == 1) slot = (slot + 1) & (PYR_CUDA_PIN_CAP - 1);\n\
         \x20   g_cuda_pins[slot].host_ptr = view.buf;\n\
         \x20   g_cuda_pins[slot].bytes = bytes;\n\
         \x20   g_cuda_pins[slot].dptr = dptr;\n\
         \x20   g_cuda_pins[slot].device_only = device_only;\n\
         \x20   g_cuda_pins[slot].external_dptr = 0;\n\
         \x20   g_cuda_pins[slot].view = view;\n\
         \x20   g_cuda_pins[slot].active = 1;\n\
         \x20   g_cuda_pin_count++;\n\
         \x20   g_cuda_pin_bytes += bytes;\n\
         \x20   Py_RETURN_TRUE;\n\
         }}\n\n\
         static PyObject *nytro_cuda_pin_fn(PyObject *self, PyObject *obj) {{\n\
         \x20   (void)self; return pyr_cuda_pin_impl(obj, 0);\n\
         }}\n\n\
         static PyObject *nytro_cuda_pin_device_fn(PyObject *self, PyObject *obj) {{\n\
         \x20   (void)self; return pyr_cuda_pin_impl(obj, 1);\n\
         }}\n\n\
         static PyObject *nytro_cuda_upload_fn(PyObject *self, PyObject *obj) {{\n\
         \x20   (void)self;\n\
         \x20   if (!pyr_cuda_init()) Py_RETURN_FALSE;\n\
         \x20   Py_buffer view;\n\
         \x20   if (PyObject_GetBuffer(obj, &view, PyBUF_SIMPLE) != 0) return NULL;\n\
         \x20   PyrCUdeviceptr dp = 0;\n\
         \x20   PyrCudaPinEntry *e = pyr_cuda_pin_find_range(view.buf, (size_t)view.len, &dp);\n\
         \x20   int ok = 0;\n\
         \x20   if (e && view.len > 0) ok = (p_cuMemcpyHtoD(dp, view.buf, (size_t)view.len) == 0);\n\
         \x20   PyBuffer_Release(&view);\n\
         \x20   return PyBool_FromLong(ok);\n\
         }}\n\n\
         static PyObject *nytro_cuda_readback_fn(PyObject *self, PyObject *obj) {{\n\
         \x20   (void)self;\n\
         \x20   if (!pyr_cuda_init()) Py_RETURN_FALSE;\n\
         \x20   Py_buffer view;\n\
         \x20   if (PyObject_GetBuffer(obj, &view, PyBUF_WRITABLE) != 0) return NULL;\n\
         \x20   PyrCUdeviceptr dp = 0;\n\
         \x20   PyrCudaPinEntry *e = pyr_cuda_pin_find_range(view.buf, (size_t)view.len, &dp);\n\
         \x20   int ok = 0;\n\
         \x20   if (e && view.len > 0) ok = (p_cuMemcpyDtoH(view.buf, dp, (size_t)view.len) == 0);\n\
         \x20   PyBuffer_Release(&view);\n\
         \x20   return PyBool_FromLong(ok);\n\
         }}\n\n\
         static PyObject *nytro_cuda_unpin_all_fn(PyObject *self, PyObject *Py_UNUSED(ignored)) {{\n\
         \x20   (void)self;\n\
         \x20   pyr_cuda_graphs_clear_all();\n\
         \x20   size_t freed = 0;\n\
         \x20   for (size_t i = 0; i < PYR_CUDA_PIN_CAP; i++) {{\n\
         \x20       if (g_cuda_pins[i].active == 1) {{\n\
         \x20           if (p_cuMemFree && g_cuda_pins[i].dptr && !g_cuda_pins[i].external_dptr) p_cuMemFree(g_cuda_pins[i].dptr);\n\
         \x20           PyBuffer_Release(&g_cuda_pins[i].view);\n\
         \x20           freed++;\n\
         \x20       }}\n\
         \x20       g_cuda_pins[i].active = 0;\n\
         \x20       g_cuda_pins[i].host_ptr = NULL;\n\
         \x20       g_cuda_pins[i].dptr = 0;\n\
         \x20       g_cuda_pins[i].external_dptr = 0;\n\
         \x20   }}\n\
         \x20   g_cuda_pin_count = 0;\n\
         \x20   g_cuda_pin_bytes = 0;\n\
         \x20   return PyLong_FromUnsignedLongLong((unsigned long long)freed);\n\
         }}\n\n\
         static PyObject *nytro_cuda_batch_begin_fn(PyObject *self, PyObject *Py_UNUSED(ignored)) {{\n\
         \x20   (void)self;\n\
         \x20   g_cuda_batch_depth++;\n\
         \x20   Py_RETURN_NONE;\n\
         }}\n\n\
         static PyObject *nytro_cuda_batch_end_fn(PyObject *self, PyObject *Py_UNUSED(ignored)) {{\n\
         \x20   (void)self;\n\
         \x20   if (g_cuda_batch_depth > 0) g_cuda_batch_depth--;\n\
         \x20   if (g_cuda_batch_depth == 0 && !g_cuda_capturing && g_cuda_avail) {{\n\
         \x20       PyrCUstream _st = pyr_cuda_active_stream();\n\
         \x20       if (_st && p_cuStreamSynchronize) p_cuStreamSynchronize(_st);\n\
         \x20       else if (p_cuCtxSynchronize) p_cuCtxSynchronize();\n\
         \x20       PYR_CUDA_ATOMIC_INC(g_cuda_batch_commits);\n\
         \x20   }}\n\
         \x20   Py_RETURN_NONE;\n\
         }}\n\n\
         static PyObject *nytro_cuda_graph_begin_fn(PyObject *self, PyObject *key_obj) {{\n\
         \x20   (void)self; (void)key_obj;\n\
         \x20   if (!pyr_cuda_init() || !g_cuda_graphs_supported || g_cuda_capturing) Py_RETURN_FALSE;\n\
         \x20   PyrCUstream _st = pyr_cuda_active_stream();\n\
         \x20   if (!_st || p_cuStreamBeginCapture(_st, 0u) != 0) Py_RETURN_FALSE;\n\
         \x20   g_cuda_capturing = 1;\n\
         \x20   Py_RETURN_TRUE;\n\
         }}\n\n\
         static PyObject *nytro_cuda_graph_end_fn(PyObject *self, PyObject *key_obj) {{\n\
         \x20   (void)self;\n\
         \x20   if (!g_cuda_capturing) Py_RETURN_FALSE;\n\
         \x20   g_cuda_capturing = 0;\n\
         \x20   int64_t key = (int64_t)PyLong_AsLongLong(key_obj);\n\
         \x20   if (PyErr_Occurred()) return NULL;\n\
         \x20   PyrCUstream _st = pyr_cuda_active_stream();\n\
         \x20   PyrCUgraph gr = NULL;\n\
         \x20   if (!_st || p_cuStreamEndCapture(_st, &gr) != 0 || !gr) Py_RETURN_FALSE;\n\
         \x20   PyrCUgraphExec ex = NULL;\n\
         \x20   PyrCUresult rc = p_cuGraphInstantiateWithFlags(&ex, gr, 0ull);\n\
         \x20   p_cuGraphDestroy(gr);\n\
         \x20   if (rc != 0 || !ex) Py_RETURN_FALSE;\n\
         \x20   pyr_cuda_lock();\n\
         \x20   int slot = -1;\n\
         \x20   for (int i = 0; i < PYR_CUDA_GRAPH_CAP; i++) {{\n\
         \x20       if (g_cuda_graphs[i].active && g_cuda_graphs[i].key == key) {{ slot = i; break; }}\n\
         \x20       if (!g_cuda_graphs[i].active && slot < 0) slot = i;\n\
         \x20   }}\n\
         \x20   if (slot < 0) slot = 0;\n\
         \x20   if (g_cuda_graphs[slot].active && g_cuda_graphs[slot].exec) p_cuGraphExecDestroy(g_cuda_graphs[slot].exec);\n\
         \x20   g_cuda_graphs[slot].active = 1;\n\
         \x20   g_cuda_graphs[slot].key = key;\n\
         \x20   g_cuda_graphs[slot].exec = ex;\n\
         \x20   pyr_cuda_unlock();\n\
         \x20   PYR_CUDA_ATOMIC_INC(g_cuda_graphs_captured);\n\
         \x20   if (p_cuGraphLaunch(ex, _st) != 0) Py_RETURN_FALSE;\n\
         \x20   if (p_cuStreamSynchronize(_st) != 0) Py_RETURN_FALSE;\n\
         \x20   PYR_CUDA_ATOMIC_INC(g_cuda_batch_commits);\n\
         \x20   Py_RETURN_TRUE;\n\
         }}\n\n\
         static PyObject *nytro_cuda_graph_replay_fn(PyObject *self, PyObject *key_obj) {{\n\
         \x20   (void)self;\n\
         \x20   if (!pyr_cuda_init() || !g_cuda_graphs_supported || g_cuda_capturing) Py_RETURN_FALSE;\n\
         \x20   int64_t key = (int64_t)PyLong_AsLongLong(key_obj);\n\
         \x20   if (PyErr_Occurred()) return NULL;\n\
         \x20   PyrCUstream _st = pyr_cuda_active_stream();\n\
         \x20   for (int i = 0; i < PYR_CUDA_GRAPH_CAP; i++) {{\n\
         \x20       if (g_cuda_graphs[i].active && g_cuda_graphs[i].key == key && g_cuda_graphs[i].exec) {{\n\
         \x20           if (p_cuGraphLaunch(g_cuda_graphs[i].exec, _st) != 0) Py_RETURN_FALSE;\n\
         \x20           if (p_cuStreamSynchronize(_st) != 0) Py_RETURN_FALSE;\n\
         \x20           PYR_CUDA_ATOMIC_INC(g_cuda_graph_replays);\n\
         \x20           PYR_CUDA_ATOMIC_INC(g_cuda_batch_commits);\n\
         \x20           Py_RETURN_TRUE;\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   Py_RETURN_FALSE;\n\
         }}\n\n\
         static PyObject *nytro_cuda_graph_reset_fn(PyObject *self, PyObject *Py_UNUSED(ignored)) {{\n\
         \x20   (void)self;\n\
         \x20   pyr_cuda_graphs_clear_all();\n\
         \x20   Py_RETURN_NONE;\n\
         }}\n\n\
         static PyObject *nytro_cuda_set_stream_fn(PyObject *self, PyObject *stream_obj) {{\n\
         \x20   (void)self;\n\
         \x20   if (stream_obj == Py_None) {{\n\
         \x20       g_cuda_active_stream = NULL;\n\
         \x20       g_cuda_active_stream_set = 0;\n\
         \x20       Py_RETURN_NONE;\n\
         \x20   }}\n\
         \x20   unsigned long long s_val = PyLong_AsUnsignedLongLong(stream_obj);\n\
         \x20   if (s_val == (unsigned long long)-1 && PyErr_Occurred()) return NULL;\n\
         \x20   pyr_cuda_set_active_stream((uint64_t)s_val);\n\
         \x20   Py_RETURN_NONE;\n\
         }}\n\n\
         static PyObject *nytro_cuda_warmup_fn(PyObject *self, PyObject *args) {{\n\
         \x20   (void)self;\n\
         \x20   unsigned long long scratch_bytes = 0;\n\
         \x20   int dev_id = -1;\n\
         \x20   if (!PyArg_ParseTuple(args, \"|Ki\", &scratch_bytes, &dev_id)) return NULL;\n\
         \x20   if (!pyr_cuda_init_for_device(dev_id)) Py_RETURN_FALSE;\n\
         \x20   if (!pyr_cuda_get_reduce_scratch()) Py_RETURN_FALSE;\n\
         \x20   if (scratch_bytes > 0) {{\n\
         \x20       if (!pyr_cuda_get_scan_scratch((size_t)scratch_bytes)) Py_RETURN_FALSE;\n\
         \x20       if (!pyr_cuda_get_ws((size_t)scratch_bytes)) Py_RETURN_FALSE;\n\
         \x20   }}\n\
         \x20   Py_RETURN_TRUE;\n\
         }}\n"
    );

    // Telemetry function `nytro_cuda_info_fn`
    let _ = writeln!(
        &mut out,
        "static PyObject *nytro_cuda_info_fn(PyObject *self, PyObject *Py_UNUSED(ignored)) {{\n\
         \x20   (void)self;\n\
         \x20   pyr_cuda_init();\n\
         \x20   PyObject *d = PyDict_New();\n\
         \x20   if (!d) return NULL;\n\
         \x20   PyObject *v_av = PyBool_FromLong(g_cuda_avail);\n\
         \x20   PyObject *v_dev = PyUnicode_FromString(g_cuda_dev_name);\n\
         \x20   PyObject *v_err = PyUnicode_FromString(g_cuda_last_err);\n\
         \x20   PyObject *v_pb = PyLong_FromUnsignedLongLong((unsigned long long)PYR_PTX_BYTES);\n\
         \x20   PyObject *v_sha = PyUnicode_FromString(PYR_PTX_SHA256);\n\
         \x20   PyObject *v_disp = PyLong_FromUnsignedLongLong((unsigned long long)g_cuda_dispatches);\n\
         \x20   PyObject *v_fb = PyLong_FromUnsignedLongLong((unsigned long long)g_cuda_cpu_fallbacks);\n\
         \x20   PyObject *v_pins = PyLong_FromUnsignedLongLong((unsigned long long)g_cuda_pin_count);\n\
         \x20   PyObject *v_pbytes = PyLong_FromUnsignedLongLong((unsigned long long)g_cuda_pin_bytes);\n\
         \x20   PyObject *v_bc = PyLong_FromUnsignedLongLong((unsigned long long)g_cuda_batch_commits);\n\
         \x20   PyObject *v_gs = PyBool_FromLong(g_cuda_graphs_supported);\n\
         \x20   PyObject *v_gc = PyLong_FromUnsignedLongLong((unsigned long long)g_cuda_graphs_captured);\n\
         \x20   PyObject *v_gr = PyLong_FromUnsignedLongLong((unsigned long long)g_cuda_graph_replays);\n\
         \x20   PyObject *v_zc = PyLong_FromUnsignedLongLong((unsigned long long)g_cuda_zero_copy_dev_dispatches);\n\
         \x20   PyObject *v_as = PyLong_FromUnsignedLongLong((unsigned long long)(uintptr_t)pyr_cuda_active_stream());\n\
         \x20   PyObject *v_sm = PyLong_FromLong((long)g_cuda_sm_count);\n\
         \x20   PyObject *v_cmaj = PyLong_FromLong((long)g_cuda_cc_major);\n\
         \x20   PyObject *v_cmin = PyLong_FromLong((long)g_cuda_cc_minor);\n\
         \x20   PyObject *v_hb = PyLong_FromUnsignedLongLong((unsigned long long)PYR_PTX_SM90A_BYTES);\n\
         \x20   PyObject *v_hl = PyBool_FromLong(g_cuda_hopper_loaded);\n\
         \x20   PyObject *v_ab = PyLong_FromUnsignedLongLong((unsigned long long)PYR_PTX_SM89_BYTES);\n\
         \x20   PyObject *v_al = PyBool_FromLong(g_cuda_ada_loaded);\n\
         \x20   PyObject *v_did = PyLong_FromLong((long)g_cuda_cur_dev);\n\
         \x20   PyObject *v_aie = PyBool_FromLong(1);\n\
         \x20   PyObject *v_fuc = PyLong_FromUnsignedLongLong((unsigned long long)g_cuda_device_finite_unchecked);\n\
         \x20   PyObject *v_det = PyBool_FromLong(1);\n\
         \x20   PyObject *v_lx = PyBool_FromLong(p_cuLaunchKernelEx != NULL);\n\
         \x20   PyObject *v_pa = PyBool_FromLong(g_cuda_devs[g_cuda_cur_dev].pdl_active);\n\
         \x20   PyObject *v_pl = PyLong_FromUnsignedLongLong((unsigned long long)g_cuda_pdl_launches);\n\
         \x20   PyObject *v_zl = PyBool_FromLong(PYR_PTX_ZERO_LOCAL_STACK_PROVED);\n\
         \x20   PyObject *v_lb = PyLong_FromLong(pyr_cuda_max_local_bytes());\n\
         \x20   PyObject *v_ks = PyList_New({});",
        gpu_kernel_names.len()
    );
    for (idx, kn) in gpu_kernel_names.iter().enumerate() {
        let _ = writeln!(
            &mut out,
            "    PyList_SetItem(v_ks, {idx}, PyUnicode_FromString(\"{kn}\"));"
        );
    }
    let _ = writeln!(
        &mut out,
        "    PyDict_SetItemString(d, \"available\", v_av); Py_DECREF(v_av);\n\
         \x20   PyDict_SetItemString(d, \"device\", v_dev); Py_DECREF(v_dev);\n\
         \x20   PyDict_SetItemString(d, \"last_error\", v_err); Py_DECREF(v_err);\n\
         \x20   PyDict_SetItemString(d, \"ptx_bytes\", v_pb); Py_DECREF(v_pb);\n\
         \x20   PyDict_SetItemString(d, \"ptx_sha256\", v_sha); Py_DECREF(v_sha);\n\
         \x20   PyDict_SetItemString(d, \"dispatches\", v_disp); Py_DECREF(v_disp);\n\
         \x20   PyDict_SetItemString(d, \"cpu_fallbacks\", v_fb); Py_DECREF(v_fb);\n\
         \x20   PyDict_SetItemString(d, \"pinned_buffers\", v_pins); Py_DECREF(v_pins);\n\
         \x20   PyDict_SetItemString(d, \"pinned_bytes\", v_pbytes); Py_DECREF(v_pbytes);\n\
         \x20   PyDict_SetItemString(d, \"batch_commits\", v_bc); Py_DECREF(v_bc);\n\
         \x20   PyDict_SetItemString(d, \"graphs_supported\", v_gs); Py_DECREF(v_gs);\n\
         \x20   PyDict_SetItemString(d, \"graphs_captured\", v_gc); Py_DECREF(v_gc);\n\
         \x20   PyDict_SetItemString(d, \"graph_replays\", v_gr); Py_DECREF(v_gr);\n\
         \x20   PyDict_SetItemString(d, \"zero_copy_device_dispatches\", v_zc); Py_DECREF(v_zc);\n\
         \x20   PyDict_SetItemString(d, \"active_stream\", v_as); Py_DECREF(v_as);\n\
         \x20   PyDict_SetItemString(d, \"sm_count\", v_sm); Py_DECREF(v_sm);\n\
         \x20   PyDict_SetItemString(d, \"cc_major\", v_cmaj); Py_DECREF(v_cmaj);\n\
         \x20   PyDict_SetItemString(d, \"cc_minor\", v_cmin); Py_DECREF(v_cmin);\n\
         \x20   PyDict_SetItemString(d, \"hopper_sm90a_bytes\", v_hb); Py_DECREF(v_hb);\n\
         \x20   PyDict_SetItemString(d, \"hopper_sm90a_loaded\", v_hl); Py_DECREF(v_hl);\n\
         \x20   PyDict_SetItemString(d, \"ada_sm89_bytes\", v_ab); Py_DECREF(v_ab);\n\
         \x20   PyDict_SetItemString(d, \"ada_sm89_loaded\", v_al); Py_DECREF(v_al);\n\
         \x20   PyDict_SetItemString(d, \"device_id\", v_did); Py_DECREF(v_did);\n\
         \x20   PyDict_SetItemString(d, \"device_all_in_enforced\", v_aie); Py_DECREF(v_aie);\n\
         \x20   PyDict_SetItemString(d, \"device_finite_unchecked_count\", v_fuc); Py_DECREF(v_fuc);\n\
         \x20   PyDict_SetItemString(d, \"deterministic_reductions\", v_det); Py_DECREF(v_det);\n\
         \x20   PyDict_SetItemString(d, \"launch_kernel_ex\", v_lx); Py_DECREF(v_lx);\n\
         \x20   PyDict_SetItemString(d, \"pdl_active\", v_pa); Py_DECREF(v_pa);\n\
         \x20   PyDict_SetItemString(d, \"pdl_launches\", v_pl); Py_DECREF(v_pl);\n\
         \x20   PyDict_SetItemString(d, \"zero_local_stack_proved\", v_zl); Py_DECREF(v_zl);\n\
         \x20   PyDict_SetItemString(d, \"max_local_bytes_per_thread\", v_lb); Py_DECREF(v_lb);\n\
         \x20   PyDict_SetItemString(d, \"gpu_kernels\", v_ks); Py_DECREF(v_ks);\n\
         \x20   return d;\n\
         }}\n\
         #else /* NYTRO_NATIVE_NO_PYTHON: Zero-Python C11 / C++20 / Rust CUDA Driver Runtime API */\n\
         static int pyr_cuda_native_pin_impl(const void *ptr, size_t bytes, int device_only) {{\n\
         \x20   if (!ptr && bytes > 0) return -1;\n\
         \x20   if (!pyr_cuda_init()) return -2;\n\
         \x20   PyrCUdeviceptr ex_dp = 0;\n\
         \x20   PyrCudaPinEntry *ex = pyr_cuda_pin_find_range(ptr, bytes, &ex_dp);\n\
         \x20   if (ex) {{\n\
         \x20       if (bytes > 0 && !ex->external_dptr) p_cuMemcpyHtoD(ex_dp, ptr, bytes);\n\
         \x20       if (ex->host_ptr == ptr && ex->bytes == bytes) ex->device_only = device_only;\n\
         \x20       return 0;\n\
         \x20   }}\n\
         \x20   if (g_cuda_pin_count >= PYR_CUDA_PIN_CAP - 64) return -3;\n\
         \x20   PyrCUdeviceptr dptr = 0;\n\
         \x20   if (p_cuMemAlloc(&dptr, bytes > 0 ? bytes : 16) != 0) return -4;\n\
         \x20   if (bytes > 0 && p_cuMemcpyHtoD(dptr, ptr, bytes) != 0) {{ p_cuMemFree(dptr); return -5; }}\n\
         \x20   size_t slot = pyr_cuda_pin_hash(ptr);\n\
         \x20   while (g_cuda_pins[slot].active == 1) slot = (slot + 1) & (PYR_CUDA_PIN_CAP - 1);\n\
         \x20   g_cuda_pins[slot].host_ptr = ptr;\n\
         \x20   g_cuda_pins[slot].bytes = bytes;\n\
         \x20   g_cuda_pins[slot].dptr = dptr;\n\
         \x20   g_cuda_pins[slot].device_only = device_only;\n\
         \x20   g_cuda_pins[slot].external_dptr = 0;\n\
         \x20   g_cuda_pins[slot].active = 1;\n\
         \x20   g_cuda_pin_count++;\n\
         \x20   g_cuda_pin_bytes += bytes;\n\
         \x20   return 0;\n\
         }}\n\n\
         static int pyr_cuda_native_pin_device_ptr(const void *host_key, uint64_t device_ptr, size_t bytes, int device_only) {{\n\
         \x20   if (!host_key || !device_ptr) return -1;\n\
         \x20   if (!pyr_cuda_init()) return -2;\n\
         \x20   PyrCUdeviceptr ex_dp = 0;\n\
         \x20   PyrCudaPinEntry *ex = pyr_cuda_pin_find_range(host_key, bytes, &ex_dp);\n\
         \x20   if (ex && ex->host_ptr == host_key) {{\n\
         \x20       if (!ex->external_dptr && ex->dptr && p_cuMemFree) p_cuMemFree(ex->dptr);\n\
         \x20       ex->dptr = (PyrCUdeviceptr)device_ptr;\n\
         \x20       ex->bytes = bytes;\n\
         \x20       ex->device_only = device_only;\n\
         \x20       ex->external_dptr = 1;\n\
         \x20       return 0;\n\
         \x20   }}\n\
         \x20   if (g_cuda_pin_count >= PYR_CUDA_PIN_CAP - 64) return -3;\n\
         \x20   size_t slot = pyr_cuda_pin_hash(host_key);\n\
         \x20   while (g_cuda_pins[slot].active == 1) slot = (slot + 1) & (PYR_CUDA_PIN_CAP - 1);\n\
         \x20   g_cuda_pins[slot].host_ptr = host_key;\n\
         \x20   g_cuda_pins[slot].bytes = bytes;\n\
         \x20   g_cuda_pins[slot].dptr = (PyrCUdeviceptr)device_ptr;\n\
         \x20   g_cuda_pins[slot].device_only = device_only;\n\
         \x20   g_cuda_pins[slot].external_dptr = 1;\n\
         \x20   g_cuda_pins[slot].active = 1;\n\
         \x20   g_cuda_pin_count++;\n\
         \x20   g_cuda_pin_bytes += bytes;\n\
         \x20   return 0;\n\
         }}\n\n\
         static int pyr_cuda_native_upload(const void *ptr, size_t bytes) {{\n\
         \x20   if (!ptr || !pyr_cuda_init()) return -1;\n\
         \x20   PyrCUdeviceptr dp = 0;\n\
         \x20   PyrCudaPinEntry *e = pyr_cuda_pin_find_range(ptr, bytes, &dp);\n\
         \x20   if (!e) return -2;\n\
         \x20   if (bytes == 0) return 0;\n\
         \x20   return p_cuMemcpyHtoD(dp, ptr, bytes) == 0 ? 0 : -3;\n\
         }}\n\n\
         static int pyr_cuda_native_readback(void *ptr, size_t bytes) {{\n\
         \x20   if (!ptr || !pyr_cuda_init()) return -1;\n\
         \x20   PyrCUdeviceptr dp = 0;\n\
         \x20   PyrCudaPinEntry *e = pyr_cuda_pin_find_range(ptr, bytes, &dp);\n\
         \x20   if (!e) return -2;\n\
         \x20   if (bytes == 0) return 0;\n\
         \x20   return p_cuMemcpyDtoH(ptr, dp, bytes) == 0 ? 0 : -3;\n\
         }}\n\n\
         static size_t pyr_cuda_native_unpin_all(void) {{\n\
         \x20   pyr_cuda_graphs_clear_all();\n\
         \x20   size_t freed = 0;\n\
         \x20   for (size_t i = 0; i < PYR_CUDA_PIN_CAP; i++) {{\n\
         \x20       if (g_cuda_pins[i].active == 1) {{\n\
         \x20           if (p_cuMemFree && g_cuda_pins[i].dptr && !g_cuda_pins[i].external_dptr) p_cuMemFree(g_cuda_pins[i].dptr);\n\
         \x20           freed++;\n\
         \x20       }}\n\
         \x20       g_cuda_pins[i].active = 0;\n\
         \x20       g_cuda_pins[i].host_ptr = NULL;\n\
         \x20       g_cuda_pins[i].dptr = 0;\n\
         \x20       g_cuda_pins[i].external_dptr = 0;\n\
         \x20   }}\n\
         \x20   g_cuda_pin_count = 0;\n\
         \x20   g_cuda_pin_bytes = 0;\n\
         \x20   return freed;\n\
         }}\n\n\
         static void pyr_cuda_native_batch_begin(void) {{ g_cuda_batch_depth++; }}\n\
         static void pyr_cuda_native_batch_end(void) {{\n\
         \x20   if (g_cuda_batch_depth > 0) g_cuda_batch_depth--;\n\
         \x20   if (g_cuda_batch_depth == 0 && !g_cuda_capturing && g_cuda_avail) {{\n\
         \x20       if (g_cuda_stream && p_cuStreamSynchronize) p_cuStreamSynchronize(g_cuda_stream);\n\
         \x20       else if (p_cuCtxSynchronize) p_cuCtxSynchronize();\n\
         \x20       g_cuda_batch_commits++;\n\
         \x20   }}\n\
         }}\n\n\
         static int pyr_cuda_native_graph_begin(int64_t key) {{\n\
         \x20   (void)key;\n\
         \x20   if (!pyr_cuda_init() || !g_cuda_graphs_supported || g_cuda_capturing) return -1;\n\
         \x20   if (p_cuStreamBeginCapture(g_cuda_stream, 0u) != 0) return -2;\n\
         \x20   g_cuda_capturing = 1;\n\
         \x20   return 0;\n\
         }}\n\n\
         static int pyr_cuda_native_graph_end(int64_t key) {{\n\
         \x20   if (!g_cuda_capturing) return -1;\n\
         \x20   g_cuda_capturing = 0;\n\
         \x20   PyrCUgraph gr = NULL;\n\
         \x20   if (p_cuStreamEndCapture(g_cuda_stream, &gr) != 0 || !gr) return -2;\n\
         \x20   PyrCUgraphExec ex = NULL;\n\
         \x20   PyrCUresult rc = p_cuGraphInstantiateWithFlags(&ex, gr, 0ull);\n\
         \x20   p_cuGraphDestroy(gr);\n\
         \x20   if (rc != 0 || !ex) return -3;\n\
         \x20   int slot = -1;\n\
         \x20   for (int i = 0; i < PYR_CUDA_GRAPH_CAP; i++) {{\n\
         \x20       if (g_cuda_graphs[i].active && g_cuda_graphs[i].key == key) {{ slot = i; break; }}\n\
         \x20       if (!g_cuda_graphs[i].active && slot < 0) slot = i;\n\
         \x20   }}\n\
         \x20   if (slot < 0) slot = 0;\n\
         \x20   if (g_cuda_graphs[slot].active && g_cuda_graphs[slot].exec) p_cuGraphExecDestroy(g_cuda_graphs[slot].exec);\n\
         \x20   g_cuda_graphs[slot].active = 1;\n\
         \x20   g_cuda_graphs[slot].key = key;\n\
         \x20   g_cuda_graphs[slot].exec = ex;\n\
         \x20   g_cuda_graphs_captured++;\n\
         \x20   if (p_cuGraphLaunch(ex, g_cuda_stream) != 0) return -4;\n\
         \x20   if (p_cuStreamSynchronize(g_cuda_stream) != 0) return -5;\n\
         \x20   g_cuda_batch_commits++;\n\
         \x20   return 0;\n\
         }}\n\n\
         static int pyr_cuda_native_graph_replay(int64_t key) {{\n\
         \x20   if (!pyr_cuda_init() || !g_cuda_graphs_supported || g_cuda_capturing) return -1;\n\
         \x20   for (int i = 0; i < PYR_CUDA_GRAPH_CAP; i++) {{\n\
         \x20       if (g_cuda_graphs[i].active && g_cuda_graphs[i].key == key && g_cuda_graphs[i].exec) {{\n\
         \x20           if (p_cuGraphLaunch(g_cuda_graphs[i].exec, g_cuda_stream) != 0) return -2;\n\
         \x20           if (p_cuStreamSynchronize(g_cuda_stream) != 0) return -3;\n\
         \x20           g_cuda_graph_replays++;\n\
         \x20           g_cuda_batch_commits++;\n\
         \x20           return 0;\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   return -4;\n\
         }}\n\n\
         static void pyr_cuda_native_graph_reset(void) {{ pyr_cuda_graphs_clear_all(); }}\n\n\
         static void pyr_cuda_native_get_info(nytro_gpu_info_t *info) {{\n\
         \x20   if (!info) return;\n\
         \x20   pyr_cuda_init();\n\
         \x20   memset(info, 0, sizeof(*info));\n\
         \x20   info->available = g_cuda_avail;\n\
         \x20   info->backend = \"cuda\";\n\
         \x20   info->device = g_cuda_dev_name;\n\
         \x20   info->last_error = g_cuda_last_err;\n\
         \x20   info->shader_sha256 = PYR_PTX_SHA256;\n\
         \x20   info->shader_bytes = PYR_PTX_BYTES;\n\
         \x20   info->dispatches = g_cuda_dispatches;\n\
         \x20   info->cpu_fallbacks = g_cuda_cpu_fallbacks;\n\
         \x20   info->zero_copy_binds = 0;\n\
         \x20   info->pinned_buffers = (uint64_t)g_cuda_pin_count;\n\
         \x20   info->pinned_bytes = (uint64_t)g_cuda_pin_bytes;\n\
         \x20   info->batch_commits = g_cuda_batch_commits;\n\
         \x20   info->graphs_supported = g_cuda_graphs_supported;\n\
         \x20   info->graphs_captured = g_cuda_graphs_captured;\n\
         \x20   info->graph_replays = g_cuda_graph_replays;\n\
         \x20   info->kernel_count = {};\n\
         }}\n\
         #endif /* NYTRO_NATIVE_NO_PYTHON */\n",
        gpu_kernel_names.len()
    );

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyvir::{Param, Span};

    fn scale_bundle(tuning: &CudaTuning) -> CudaBundle {
        let py = r#"
from nytro import verified, Slice, MutSlice, f32, i64, prange, requires

@verified
def vec_scale(x: Slice[f32], out: MutSlice[f32], s: f32) -> i64:
    requires(len(x) >= 1 and len(out) == len(x))
    for i in prange(0, len(x)):
        out[i] = x[i] * s
    return len(x)
"#;
        let module = crate::frontend::parse_python_module("tuned", py).expect("parse");
        emit_cuda_bundle_tuned(&module, &HashMap::new(), "cafebabe", tuning).expect("bundle")
    }

    /// Verifies and compiles the kernel `name` defined inside a getter of a shipped stdlib file.
    fn stdlib_bundle(file: &str, name: &str) -> CudaBundle {
        let start = file.find(&format!("    def {name}(")).expect(name);
        let end = start + file[start..].find(&format!("\n    return {name}")).expect(name);
        let def: Vec<&str> = file[start..end].lines().map(|l| l.strip_prefix("    ").unwrap_or(l)).collect();
        source_bundle(&def.join("\n"))
    }

    fn source_bundle(def: &str) -> CudaBundle {
        let module = crate::frontend::parse_python_module("k", &format!("@verified\n{def}\n")).expect("parse");
        let v = crate::verifier::verify_module(&module).unwrap_or_else(|e| panic!("{}", e.message));
        emit_cuda_bundle(&module, &v.fn_var_types, &v.pyvir_sha256)
    }

    const MXFP_PY: &str = include_str!("../../../python/nytro/stdlib/mxfp.py");
    const REDUCE_PY: &str = include_str!("../../../python/nytro/stdlib/reduce.py");

    #[test]
    fn fused_tp_rmsnorm_is_one_cooperative_vector_kernel() {
        let b = stdlib_bundle(REDUCE_PY, "tp_fixed_order_sum_rmsnorm_coop_f32");
        let ptx = &b.ptx_src;
        assert_eq!(b.gpu_kernel_names.len(), 1);
        assert_eq!(ptx.matches(".entry ").count(), 1);
        for needle in ["shfl.sync.bfly.b32", ".shared .align 8", "ld.global.v4.f32", "st.global.v4.f32", "coop_reduce width=4"] {
            assert!(ptx.contains(needle), "{needle}");
        }
        assert!(!ptx.contains(".local") && b.zero_local_stack_proved);
        // The sum over ranks stays a loop around one vector load shared by the 4 lanes.
        assert!(ptx.contains("LANES_FOR"));
        // Consecutive block reductions use different shared slots.
        assert!(ptx.contains("[coop_smem]") && ptx.contains("[coop_smem+128]"));
    }

    #[test]
    fn flat_mxfp_decode_uses_packed_loads_and_no_tables() {
        for (name, codes) in [
            ("stdlib_dequant_mxfp8_flat_f32", "ld.global.u32"),
            ("stdlib_dequant_mxfp8_clamp_flat_f32", "ld.global.u32"),
            ("stdlib_dequant_mxfp4_flat_f32", "ld.global.u16"),
            ("stdlib_dequant_mxfp4_clamp_flat_f32", "ld.global.u16"),
        ] {
            let b = stdlib_bundle(MXFP_PY, name);
            let ptx = &b.ptx_src;
            let vector = &ptx[..ptx.find("st.global.v4.f32").expect(name)];
            assert_eq!(vector.matches("ld.global").count(), 2, "{name}: codes and one shared scale byte");
            assert!(vector.contains(codes) && vector.contains("ld.global.u8"), "{name}");
            assert!(!ptx.contains("lut") && !ptx.contains(".local") && b.zero_local_stack_proved, "{name}");
        }
    }

    /// Columns of a row run on different threads, so a loop that reads what another column writes must not be split.
    #[test]
    fn loops_that_read_other_written_columns_are_not_split_over_threads() {
        let src = |read: &str| format!("def k(x: Slice2D[f32], out: MutSlice2D[f32], s: MutSlice[f32]) -> i64:\n    requires(rows(out) == rows(x))\n    requires(cols(out) == cols(x))\n    requires(len(s) == rows(x))\n    requires(cols(x) >= 1)\n    for i in prange(0, rows(x)):\n        t: f32 = f32(0.0)\n        for j in range(0, cols(x)):\n            out[i, j] = x[i, j]\n            t += {read}\n        s[i] = t\n    return 0");
        assert!(source_bundle(&src("x[i, j]")).ptx_src.contains("coop_smem"));
        assert!(source_bundle(&src("out[i, j]")).ptx_src.contains("coop_smem"));
        assert!(!source_bundle(&src("out[i, 0]")).ptx_src.contains("coop_smem"));
    }

    #[test]
    fn occupancy_directives_reach_every_entry_and_default_to_none() {
        let plain = scale_bundle(&CudaTuning::default());
        for d in [".maxnreg", ".maxntid", ".minnctapersm"] {
            assert!(!plain.ptx_src.contains(d));
        }
        let tuning = CudaTuning { maxnreg: Some(64), minnctapersm: Some(4), ..CudaTuning::default() };
        let tuned = scale_bundle(&tuning);
        let entries = tuned.ptx_src.matches(".entry ").count();
        assert!(entries > 0);
        assert_eq!(tuned.ptx_src.matches(".maxntid 256, 1, 1 .minnctapersm 4 .maxnreg 64 {").count(), entries);
        assert!(tuned.zero_local_stack_proved && plain.zero_local_stack_proved);
        assert_eq!(tuned.ptx_sha256, sha256_hex(tuned.ptx_src.as_bytes()));
    }

    #[test]
    fn launches_go_through_one_helper_with_pdl_and_legacy_fallback() {
        let c = scale_bundle(&CudaTuning::default()).c_runtime_and_dispatch;
        assert!(c.contains("typedef PyrCUresult (*pyr_cuLaunchKernelEx_t)"));
        assert!(c.contains(r#"pyr_cuda_dlsym(g_cuda_dl, "cuLaunchKernelEx")"#));
        assert!(c.contains("CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION 6"));
        // Optional symbol: absent from the mandatory-symbol check.
        assert!(!c.contains("!p_cuLaunchKernelEx"));
        assert_eq!(c.matches("p_cuLaunchKernelEx(").count(), 1);
        assert_eq!(c.matches("p_cuLaunchKernel(").count(), 1);
        let helper = &c[c.find("static inline PyrCUresult pyr_cuda_launch(").expect("helper")..];
        let helper = &helper[..helper.find("\n}").or(helper.find("\n         }")).expect("end")];
        for banned in ["malloc", "Synchronize", "Memcpy"] {
            assert!(!helper.contains(banned), "{banned} in pyr_cuda_launch");
        }
        assert!(c.contains("#define PYR_CUDA_PDL_DEFAULT 0"));
        let pdl = CudaTuning { pdl: true, ..CudaTuning::default() };
        assert!(scale_bundle(&pdl).c_runtime_and_dispatch.contains("#define PYR_CUDA_PDL_DEFAULT 1"));
    }

    #[test]
    fn half_storage_tracks_the_c_fallback() {
        assert_eq!(c_elem_ty(ElemTy::F16), "pyr_f16_t");
        assert_eq!(c_elem_ty(ElemTy::F32), "float");
        assert_eq!(c_elem_ty(ElemTy::U8), "uint8_t");
    }

    fn sp() -> Span {
        Span::new(1, 1)
    }

    fn param(name: &str, ty: Ty) -> Param {
        Param {
            name: name.to_string(),
            ty,
            is_secret: false,
            span: sp(),
        }
    }

    #[test]
    fn detect_cuda_llm_kernel_rejects_tampered_rmsnorm_body() {
        let tampered = Function {
            name: "rmsnorm_2d_f32".to_string(),
            params: vec![
                param("x", Ty::Slice2D(ElemTy::F32)),
                param("w", Ty::Slice(ElemTy::F32)),
                param("out", Ty::MutSlice2D(ElemTy::F32)),
                param("eps", Ty::F32),
            ],
            ret_ty: Ty::Void,
            ret_tuple: vec![],
            struct_params: vec![],
            ret_struct: None,
            requires: vec![],
            ensures: vec![],
            body: vec![Stmt::ForRange {
                var: "i".to_string(),
                start: Expr::Int(0, sp()),
                end: Expr::Rows("x".to_string(), sp()),
                step: None,
                parallel: true,
                body: vec![Stmt::ForRange {
                    var: "j".to_string(),
                    start: Expr::Int(0, sp()),
                    end: Expr::Cols("x".to_string(), sp()),
                    step: None,
                    parallel: false,
                    body: vec![Stmt::Index2DAssign {
                        buf: "out".to_string(),
                        row: Expr::Var("i".to_string(), sp()),
                        col: Expr::Var("j".to_string(), sp()),
                        value: Expr::Index2D {
                            buf: "x".to_string(),
                            row: Box::new(Expr::Var("i".to_string(), sp())),
                            col: Box::new(Expr::Var("j".to_string(), sp())),
                            span: sp(),
                        },
                        span: sp(),
                    }],
                    span: sp(),
                }],
                span: sp(),
            }],
            span: sp(),
        };
        assert!(
            detect_cuda_llm_kernel(&tampered).is_none(),
            "tampered rmsnorm_2d_f32 without sqrt/weight/eps math must be rejected"
        );
    }

    #[test]
    fn detect_cuda_llm_kernel_accepts_valid_rmsnorm_and_rejects_tampered_add_bias_and_softmax() {
        let valid_rms = Function {
            name: "rmsnorm_2d_f32".to_string(),
            params: vec![
                param("x", Ty::Slice2D(ElemTy::F32)),
                param("w", Ty::Slice(ElemTy::F32)),
                param("out", Ty::MutSlice2D(ElemTy::F32)),
                param("eps", Ty::F32),
            ],
            ret_ty: Ty::Void,
            ret_tuple: vec![],
            struct_params: vec![],
            ret_struct: None,
            requires: vec![],
            ensures: vec![],
            body: vec![Stmt::ForRange {
                var: "i".to_string(),
                start: Expr::Int(0, sp()),
                end: Expr::Rows("x".to_string(), sp()),
                step: None,
                parallel: true,
                body: vec![
                    Stmt::Let {
                        name: "inv".to_string(),
                        ty: Some(Ty::F32),
                        value: Expr::BinOp {
                            op: BinOp::Div,
                            lhs: Box::new(Expr::Float(1.0, sp())),
                            rhs: Box::new(Expr::Call {
                                name: "sqrt".to_string(),
                                args: vec![Expr::BinOp {
                                    op: BinOp::Add,
                                    lhs: Box::new(Expr::Float(1.0, sp())),
                                    rhs: Box::new(Expr::Var("eps".to_string(), sp())),
                                    span: sp(),
                                }],
                                span: sp(),
                            }),
                            span: sp(),
                        },
                        span: sp(),
                    },
                    Stmt::Index2DAssign {
                        buf: "out".to_string(),
                        row: Expr::Var("i".to_string(), sp()),
                        col: Expr::Int(0, sp()),
                        value: Expr::BinOp {
                            op: BinOp::Mul,
                            lhs: Box::new(Expr::BinOp {
                                op: BinOp::Mul,
                                lhs: Box::new(Expr::Index2D {
                                    buf: "x".to_string(),
                                    row: Box::new(Expr::Var("i".to_string(), sp())),
                                    col: Box::new(Expr::Int(0, sp())),
                                    span: sp(),
                                }),
                                rhs: Box::new(Expr::Var("inv".to_string(), sp())),
                                span: sp(),
                            }),
                            rhs: Box::new(Expr::Index {
                                buf: "w".to_string(),
                                index: Box::new(Expr::Int(0, sp())),
                                span: sp(),
                            }),
                            span: sp(),
                        },
                        span: sp(),
                    },
                ],
                span: sp(),
            }],
            span: sp(),
        };
        assert!(matches!(
            detect_cuda_llm_kernel(&valid_rms),
            Some(CudaKernelKind::RmsNorm2D { .. })
        ));

        let tampered_bias = Function {
            name: "add_bias_2d_f32".to_string(),
            params: vec![
                param("x", Ty::Slice2D(ElemTy::F32)),
                param("b", Ty::Slice(ElemTy::F32)),
                param("out", Ty::MutSlice2D(ElemTy::F32)),
            ],
            ret_ty: Ty::Void,
            ret_tuple: vec![],
            struct_params: vec![],
            ret_struct: None,
            requires: vec![],
            ensures: vec![],
            body: vec![Stmt::ForRange {
                var: "i".to_string(),
                start: Expr::Int(0, sp()),
                end: Expr::Rows("x".to_string(), sp()),
                step: None,
                parallel: true,
                body: vec![Stmt::Index2DAssign {
                    buf: "out".to_string(),
                    row: Expr::Var("i".to_string(), sp()),
                    col: Expr::Int(0, sp()),
                    value: Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: Box::new(Expr::Index2D {
                            buf: "x".to_string(),
                            row: Box::new(Expr::Var("i".to_string(), sp())),
                            col: Box::new(Expr::Int(0, sp())),
                            span: sp(),
                        }),
                        rhs: Box::new(Expr::Index {
                            buf: "b".to_string(),
                            index: Box::new(Expr::Int(0, sp())),
                            span: sp(),
                        }),
                        span: sp(),
                    },
                    span: sp(),
                }],
                span: sp(),
            }],
            span: sp(),
        };
        assert!(detect_cuda_llm_kernel(&tampered_bias).is_none());

        let tampered_softmax = Function {
            name: "row_softmax_2d_f32".to_string(),
            params: vec![
                param("x", Ty::Slice2D(ElemTy::F32)),
                param("out", Ty::MutSlice2D(ElemTy::F32)),
            ],
            ret_ty: Ty::Void,
            ret_tuple: vec![],
            struct_params: vec![],
            ret_struct: None,
            requires: vec![],
            ensures: vec![],
            body: vec![Stmt::ForRange {
                var: "i".to_string(),
                start: Expr::Int(0, sp()),
                end: Expr::Rows("x".to_string(), sp()),
                step: None,
                parallel: true,
                body: vec![Stmt::Index2DAssign {
                    buf: "out".to_string(),
                    row: Expr::Var("i".to_string(), sp()),
                    col: Expr::Int(0, sp()),
                    value: Expr::Index2D {
                        buf: "x".to_string(),
                        row: Box::new(Expr::Var("i".to_string(), sp())),
                        col: Box::new(Expr::Int(0, sp())),
                        span: sp(),
                    },
                    span: sp(),
                }],
                span: sp(),
            }],
            span: sp(),
        };
        assert!(detect_cuda_llm_kernel(&tampered_softmax).is_none());
    }

    #[test]
    fn emit_cuda_c_runtime_includes_device_selection_and_strict_mode() {
        let m = Module {
            name: "test_mod".to_string(),
            structs: vec![],
            functions: vec![],
        };
        let rt = emit_cuda_c_runtime(&m, "", "0000", None, None, &[], &HashMap::new());
        assert!(rt.contains("NYTRO_CUDA_DEVICE"));
        assert!(rt.contains("cuDeviceGetCount"));
        assert!(rt.contains("NYTRO_CUDA_STRICT"));
        assert!(rt.contains("pyr_cuda_strict_fail"));
    }

    #[test]
    fn emit_ptx_lop3_unpack_w4_f16x2_is_valid_ascii_and_emits_lop3() {
        let mut ptx = String::new();
        emit_ptx_lop3_unpack_w4_f16x2(
            &mut ptx,
            "%r_w",
            "%r_tmp",
            "%r_magic",
            "%r_bias",
            ["%r_d0", "%r_d1", "%r_d2", "%r_d3"],
        );
        assert!(ptx.is_ascii(), "PTX output must be strictly 7-bit ASCII");
        assert!(ptx.contains("0x64006400"));
        assert!(ptx.contains("lop3.b32 %r_d0, %r_w, 0x000F000F, %r_magic, 0xEA;"));
        assert!(ptx.contains("lop3.b32 %r_d3, %r_tmp, 0x000F000F, %r_magic, 0xEA;"));
        assert!(ptx.contains("sub.f16x2 %r_d0, %r_d0, %r_bias;"));
        assert!(ptx.contains("sub.f16x2 %r_d3, %r_d3, %r_bias;"));
    }

    #[test]
    fn emit_q4k_u32_dot8_uses_lop3_and_sub_f16x2_ascii() {
        let mut ptx = String::new();
        emit_q4k_u32_dot8(
            &mut ptx,
            "%r_w",
            "%f_sc",
            "%f_mn",
            "%f_acc",
            ["%f1", "%f2", "%f3", "%f4", "%f5", "%f6", "%f7", "%f8"],
        );
        assert!(ptx.is_ascii(), "PTX output must be strictly 7-bit ASCII");
        assert!(ptx.contains("mov.b32 %r_l3m, 0x64006400;"));
        assert!(ptx.contains("lop3.b32 %r_l3d, %r_l3s, 0x000F000F, %r_l3m, 0xEA;"));
        assert!(ptx.contains("sub.f16x2 %r_l3d, %r_l3d, %r_l3m;"));
        assert!(!ptx.contains("bfe.u32"));
        assert!(ptx.contains("neg.f32 %f_xs, %f_xs;"));
        assert!(ptx.contains("fma.rn.f32 %f_acc, %f_xs, %f_mn, %f_acc;"));
    }

    #[test]
    fn emit_cuda_c_runtime_includes_l2_persistence_probe() {
        let m = Module {
            name: "test_mod".to_string(),
            structs: vec![],
            functions: vec![],
        };
        let rt = emit_cuda_c_runtime(&m, "", "0000", None, None, &[], &HashMap::new());
        assert!(rt.contains("NYTRO_CUDA_PERSIST_L2"));
        assert!(rt.contains("cuDeviceGetAttribute"));
        assert!(rt.contains("cuCtxSetLimit"));
        assert!(rt.contains("0x06"));
        assert!(rt.contains("108"));
    }

    #[test]
    fn compute_ptx_reg_decls_handles_exact_dynamic_counts_above_32() {
        let body = "    mov.f32 %f0, 0f00000000;\n    add.f32 %f47, %f0, %f12;\n    mov.u32 %r39, %tid.x;\n    add.u64 %rd25, %rd0, %rd1;\n    setp.lt.u32 %p11, %r0, %r1;\n";
        let decls = compute_ptx_reg_decls(body);
        assert!(decls.contains(".reg .pred %p<12>;"), "{decls}");
        assert!(decls.contains(".reg .b32 %r<40>;"), "{decls}");
        assert!(decls.contains(".reg .b64 %rd<26>;"), "{decls}");
        assert!(decls.contains(".reg .f32 %f<48>;"), "{decls}");
        assert!(!decls.contains(".reg .f64"), "{decls}");
    }

    #[test]
    fn emit_cuda_bundle_emits_ptx80_warp_reductions_for_all_5_patterns() {
        let mk_fn = |name: &str, params: Vec<Param>, body: Vec<Stmt>| Function {
            name: name.to_string(),
            params,
            ret_ty: Ty::I64,
            ret_tuple: vec![],
            struct_params: vec![],
            ret_struct: None,
            requires: vec![],
            ensures: vec![],
            body,
            span: sp(),
        };

        let f_rel_l1 = mk_fn(
            "rel_l1_reduce_f32",
            vec![
                param("cur", Ty::Slice(ElemTy::F32)),
                param("prev", Ty::Slice(ElemTy::F32)),
                param("out_stats", Ty::MutSlice(ElemTy::F32)),
            ],
            vec![Stmt::IndexAssign {
                buf: "out_stats".to_string(),
                index: Expr::Int(0, sp()),
                value: Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::Call {
                        name: "abs".to_string(),
                        args: vec![Expr::BinOp {
                            op: BinOp::Sub,
                            lhs: Box::new(Expr::Index {
                                buf: "cur".to_string(),
                                index: Box::new(Expr::Int(0, sp())),
                                span: sp(),
                            }),
                            rhs: Box::new(Expr::Index {
                                buf: "prev".to_string(),
                                index: Box::new(Expr::Int(0, sp())),
                                span: sp(),
                            }),
                            span: sp(),
                        }],
                        span: sp(),
                    }),
                    rhs: Box::new(Expr::Float(0.0, sp())),
                    span: sp(),
                },
                span: sp(),
            }],
        );

        let f_cos = mk_fn(
            "cosine_l2_reduce_f32",
            vec![
                param("a", Ty::Slice(ElemTy::F32)),
                param("b", Ty::Slice(ElemTy::F32)),
                param("out_stats", Ty::MutSlice(ElemTy::F32)),
            ],
            vec![Stmt::IndexAssign {
                buf: "out_stats".to_string(),
                index: Expr::Int(0, sp()),
                value: Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: Box::new(Expr::Index {
                            buf: "a".to_string(),
                            index: Box::new(Expr::Int(0, sp())),
                            span: sp(),
                        }),
                        rhs: Box::new(Expr::Index {
                            buf: "b".to_string(),
                            index: Box::new(Expr::Int(0, sp())),
                            span: sp(),
                        }),
                        span: sp(),
                    }),
                    rhs: Box::new(Expr::Float(0.0, sp())),
                    span: sp(),
                },
                span: sp(),
            }],
        );

        let f_mv = mk_fn(
            "mean_var_reduce_f32",
            vec![
                param("x", Ty::Slice(ElemTy::F32)),
                param("out_stats", Ty::MutSlice(ElemTy::F32)),
            ],
            vec![Stmt::IndexAssign {
                buf: "out_stats".to_string(),
                index: Expr::Int(0, sp()),
                value: Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: Box::new(Expr::Index {
                            buf: "x".to_string(),
                            index: Box::new(Expr::Int(0, sp())),
                            span: sp(),
                        }),
                        rhs: Box::new(Expr::Index {
                            buf: "x".to_string(),
                            index: Box::new(Expr::Int(0, sp())),
                            span: sp(),
                        }),
                        span: sp(),
                    }),
                    rhs: Box::new(Expr::Float(0.0, sp())),
                    span: sp(),
                },
                span: sp(),
            }],
        );

        let f_lse = mk_fn(
            "row_logsumexp_max_f32",
            vec![
                param("x", Ty::Slice2D(ElemTy::F32)),
                param("out_lse", Ty::MutSlice(ElemTy::F32)),
                param("out_max", Ty::MutSlice(ElemTy::F32)),
            ],
            vec![
                Stmt::IndexAssign {
                    buf: "out_max".to_string(),
                    index: Expr::Int(0, sp()),
                    value: Expr::Index2D {
                        buf: "x".to_string(),
                        row: Box::new(Expr::Int(0, sp())),
                        col: Box::new(Expr::Int(0, sp())),
                        span: sp(),
                    },
                    span: sp(),
                },
                Stmt::IndexAssign {
                    buf: "out_lse".to_string(),
                    index: Expr::Int(0, sp()),
                    value: Expr::Call {
                        name: "log".to_string(),
                        args: vec![Expr::Call {
                            name: "exp".to_string(),
                            args: vec![Expr::Float(0.0, sp())],
                            span: sp(),
                        }],
                        span: sp(),
                    },
                    span: sp(),
                },
            ],
        );

        let f_cfg = mk_fn(
            "cfg_combine_rescale_f32",
            vec![
                param("cond", Ty::Slice(ElemTy::F32)),
                param("uncond", Ty::Slice(ElemTy::F32)),
                param("guidance_scale", Ty::F32),
                param("rescale_factor", Ty::F32),
                param("out", Ty::MutSlice(ElemTy::F32)),
            ],
            vec![Stmt::IndexAssign {
                buf: "out".to_string(),
                index: Expr::Int(0, sp()),
                value: Expr::BinOp {
                    op: BinOp::Div,
                    lhs: Box::new(Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: Box::new(Expr::Var("rescale_factor".to_string(), sp())),
                        rhs: Box::new(Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Index {
                                buf: "uncond".to_string(),
                                index: Box::new(Expr::Int(0, sp())),
                                span: sp(),
                            }),
                            rhs: Box::new(Expr::BinOp {
                                op: BinOp::Mul,
                                lhs: Box::new(Expr::Var("guidance_scale".to_string(), sp())),
                                rhs: Box::new(Expr::BinOp {
                                    op: BinOp::Sub,
                                    lhs: Box::new(Expr::Index {
                                        buf: "cond".to_string(),
                                        index: Box::new(Expr::Int(0, sp())),
                                        span: sp(),
                                    }),
                                    rhs: Box::new(Expr::Index {
                                        buf: "uncond".to_string(),
                                        index: Box::new(Expr::Int(0, sp())),
                                        span: sp(),
                                    }),
                                    span: sp(),
                                }),
                                span: sp(),
                            }),
                            span: sp(),
                        }),
                        span: sp(),
                    }),
                    rhs: Box::new(Expr::Call {
                        name: "sqrt".to_string(),
                        args: vec![Expr::Float(1.0, sp())],
                        span: sp(),
                    }),
                    span: sp(),
                },
                span: sp(),
            }],
        );

        let module = Module {
            name: "reduce_suite".to_string(),
            structs: vec![],
            functions: vec![f_rel_l1, f_cos, f_mv, f_lse, f_cfg],
        };
        let bundle = emit_cuda_bundle(&module, &HashMap::new(), "deadbeef");
        assert!(bundle.ptx_src.is_ascii());
        assert_eq!(bundle.gpu_kernel_names.len(), 5);
        for name in [
            "rel_l1_reduce_f32",
            "cosine_l2_reduce_f32",
            "mean_var_reduce_f32",
            "row_logsumexp_max_f32",
            "cfg_combine_rescale_f32",
        ] {
            assert!(
                bundle.gpu_kernel_names.iter().any(|k| k == name),
                "missing GPU kernel {name}"
            );
            assert!(
                bundle.ptx_src.contains(&format!(".visible .entry {name}(")),
                "missing PTX entry {name}"
            );
        }
        assert!(bundle.ptx_src.contains(".visible .entry cfg_combine_rescale_f32_reduce("));
        assert!(bundle.ptx_src.contains(".visible .entry row_logsumexp_max_f32_splitk("));
        assert!(bundle.ptx_src.contains(".visible .entry row_logsumexp_max_f32_combine("));
        assert!(bundle.ptx_src.contains("ld.global.v4.f32"));
        assert!(bundle.c_runtime_and_dispatch.contains("g_cuda_sm_count"));
        assert!(bundle.ptx_src.contains("shfl.sync.bfly.b32"));
        assert!(bundle.ptx_src.contains(".shared .align 4 .f32 smem_0[32];"));
        assert!(bundle.ptx_src.contains(".shared .align 4 .f32 smem_m[32];"));
        assert!(bundle.ptx_src.contains(".visible .entry rel_l1_reduce_f32_pass2("));
        assert!(bundle.ptx_src.contains(".visible .entry cosine_l2_reduce_f32_pass2("));
        assert!(bundle.ptx_src.contains(".visible .entry mean_var_reduce_f32_pass2("));
        assert!(bundle.ptx_src.contains(".visible .entry cfg_combine_rescale_f32_pass2("));
        assert!(!bundle.ptx_src.contains("atom.global.add.f32"));
        assert!(bundle.ptx_src.contains("lg2.approx.f32"));
        assert!(bundle.c_runtime_and_dispatch.contains("cuMemsetD32Async"));
        assert!(bundle.c_runtime_and_dispatch.contains("pyr_cuda_zero_f32_async"));
        assert!(bundle.c_runtime_and_dispatch.contains("pyr_cuda_active_stream()"));
        assert!(bundle.c_runtime_and_dispatch.contains("pyr_cuda_get_reduce_scratch()"));
        assert!(bundle.c_runtime_and_dispatch.contains("PYR_CUDA_MAX_DEVS"));
        assert!(bundle.c_runtime_and_dispatch.contains("cuStreamIsCapturing"));
        assert!(bundle.c_runtime_and_dispatch.contains("nytro_cuda_warmup_fn"));
        assert!(bundle.c_runtime_and_dispatch.contains("deterministic_reductions"));

        // Verify tampered rel_l1 without abs is rejected
        let mut bad_rel_l1 = module.functions[0].clone();
        bad_rel_l1.body = vec![Stmt::IndexAssign {
            buf: "out_stats".to_string(),
            index: Expr::Int(0, sp()),
            value: Expr::Index {
                buf: "cur".to_string(),
                index: Box::new(Expr::Int(0, sp())),
                span: sp(),
            },
            span: sp(),
        }];
        assert!(detect_cuda_llm_kernel(&bad_rel_l1).is_none());
    }

    #[test]
    fn emit_cuda_bundle_emits_ptx80_prefix_scan_and_scatter_min_and_rejects_tampered() {
        let mk_fn = |name: &str, params: Vec<Param>, body: Vec<Stmt>| Function {
            name: name.to_string(),
            params,
            ret_ty: Ty::I64,
            ret_tuple: vec![],
            struct_params: vec![],
            ret_struct: None,
            requires: vec![],
            ensures: vec![],
            body,
            span: sp(),
        };

        let f_scan = mk_fn(
            "prefix_scan_i32",
            vec![
                param("x", Ty::Slice(ElemTy::I32)),
                param("out", Ty::MutSlice(ElemTy::I32)),
            ],
            vec![
                Stmt::Let {
                    name: "acc".to_string(),
                    ty: Some(Ty::I64),
                    value: Expr::Int(0, sp()),
                    span: sp(),
                },
                Stmt::ForRange {
                    var: "i".to_string(),
                    start: Expr::Int(0, sp()),
                    end: Expr::Len("x".to_string(), sp()),
                    step: None,
                    parallel: false,
                    body: vec![
                        Stmt::AugAssign {
                            name: "acc".to_string(),
                            op: BinOp::Add,
                            value: Expr::Index {
                                buf: "x".to_string(),
                                index: Box::new(Expr::Var("i".to_string(), sp())),
                                span: sp(),
                            },
                            span: sp(),
                        },
                        Stmt::IndexAssign {
                            buf: "out".to_string(),
                            index: Expr::Var("i".to_string(), sp()),
                            value: Expr::Call {
                                name: "i32".to_string(),
                                args: vec![Expr::Var("acc".to_string(), sp())],
                                span: sp(),
                            },
                            span: sp(),
                        },
                    ],
                    span: sp(),
                },
            ],
        );

        let f_scatter = mk_fn(
            "scatter_min_i32",
            vec![
                param("indices", Ty::Slice(ElemTy::I32)),
                param("values", Ty::Slice(ElemTy::I32)),
                param("out_min", Ty::MutSlice(ElemTy::I32)),
            ],
            vec![Stmt::ForRange {
                var: "i".to_string(),
                start: Expr::Int(0, sp()),
                end: Expr::Len("indices".to_string(), sp()),
                step: None,
                parallel: false,
                body: vec![
                    Stmt::Let {
                        name: "idx".to_string(),
                        ty: Some(Ty::I64),
                        value: Expr::Index {
                            buf: "indices".to_string(),
                            index: Box::new(Expr::Var("i".to_string(), sp())),
                            span: sp(),
                        },
                        span: sp(),
                    },
                    Stmt::Let {
                        name: "v".to_string(),
                        ty: Some(Ty::I32),
                        value: Expr::Index {
                            buf: "values".to_string(),
                            index: Box::new(Expr::Var("i".to_string(), sp())),
                            span: sp(),
                        },
                        span: sp(),
                    },
                    Stmt::If {
                        cond: Expr::BinOp {
                            op: BinOp::Lt,
                            lhs: Box::new(Expr::Var("v".to_string(), sp())),
                            rhs: Box::new(Expr::Index {
                                buf: "out_min".to_string(),
                                index: Box::new(Expr::Var("idx".to_string(), sp())),
                                span: sp(),
                            }),
                            span: sp(),
                        },
                        then_body: vec![Stmt::IndexAssign {
                            buf: "out_min".to_string(),
                            index: Expr::Var("idx".to_string(), sp()),
                            value: Expr::Var("v".to_string(), sp()),
                            span: sp(),
                        }],
                        else_body: vec![],
                        span: sp(),
                    },
                ],
                span: sp(),
            }],
        );

        let module = Module {
            name: "scan_scatter_suite".to_string(),
            structs: vec![],
            functions: vec![f_scan.clone(), f_scatter.clone()],
        };
        let bundle = emit_cuda_bundle(&module, &HashMap::new(), "cafebabe");
        assert!(bundle.ptx_src.is_ascii());
        assert_eq!(bundle.gpu_kernel_names.len(), 2);
        assert!(bundle.ptx_src.contains(".visible .entry prefix_scan_i32("));
        assert!(bundle.ptx_src.contains(".visible .entry prefix_scan_i32_add_offsets("));
        assert!(bundle.ptx_src.contains("shfl.sync.up.b32"));
        assert!(bundle.ptx_src.contains("ld.global.v4.s32"));
        assert!(bundle.ptx_src.contains("st.global.v4.s32"));
        assert!(bundle.ptx_src.contains("vote.sync.ballot.b32"));
        assert!(bundle.ptx_src.contains("st.release.gpu.global.u64"));
        assert!(bundle.ptx_src.contains("ld.acquire.gpu.global.u64"));
        assert!(bundle.ptx_src.contains(".shared .align 4 .s32 smem_w[32];"));
        assert!(bundle.ptx_src.contains(".visible .entry scatter_min_i32("));
        assert!(bundle.ptx_src.contains("atom.global.min.s32"));
        assert!(bundle.c_runtime_and_dispatch.contains("pyr_cuda_active_stream()"));
        assert!(bundle.c_runtime_and_dispatch.contains("pyr_cuda_get_scan_scratch"));

        // Verify tampered prefix_scan (copy without addition) is strictly rejected!
        let mut bad_scan = f_scan;
        bad_scan.body = vec![Stmt::ForRange {
            var: "i".to_string(),
            start: Expr::Int(0, sp()),
            end: Expr::Len("x".to_string(), sp()),
            step: None,
            parallel: false,
            body: vec![Stmt::IndexAssign {
                buf: "out".to_string(),
                index: Expr::Var("i".to_string(), sp()),
                value: Expr::Index {
                    buf: "x".to_string(),
                    index: Box::new(Expr::Var("i".to_string(), sp())),
                    span: sp(),
                },
                span: sp(),
            }],
            span: sp(),
        }];
        assert!(detect_cuda_llm_kernel(&bad_scan).is_none());

        // Verify tampered scatter_min (uses `>` instead of `<`) is strictly rejected!
        let mut bad_scatter = f_scatter;
        bad_scatter.body = vec![Stmt::ForRange {
            var: "i".to_string(),
            start: Expr::Int(0, sp()),
            end: Expr::Len("indices".to_string(), sp()),
            step: None,
            parallel: false,
            body: vec![Stmt::If {
                cond: Expr::BinOp {
                    op: BinOp::Gt,
                    lhs: Box::new(Expr::Index {
                        buf: "values".to_string(),
                        index: Box::new(Expr::Var("i".to_string(), sp())),
                        span: sp(),
                    }),
                    rhs: Box::new(Expr::Index {
                        buf: "out_min".to_string(),
                        index: Box::new(Expr::Int(0, sp())),
                        span: sp(),
                    }),
                    span: sp(),
                },
                then_body: vec![Stmt::IndexAssign {
                    buf: "out_min".to_string(),
                    index: Expr::Index {
                        buf: "indices".to_string(),
                        index: Box::new(Expr::Var("i".to_string(), sp())),
                        span: sp(),
                    },
                    value: Expr::Index {
                        buf: "values".to_string(),
                        index: Box::new(Expr::Var("i".to_string(), sp())),
                        span: sp(),
                    },
                    span: sp(),
                }],
                else_body: vec![],
                span: sp(),
            }],
            span: sp(),
        }];
        assert!(detect_cuda_llm_kernel(&bad_scatter).is_none());
    }

    #[test]
    fn emit_cuda_bundle_general_structured_ptx_covers_local_array_coop_row_and_bf16_f16() {
        let mk_fn = |name: &str, params: Vec<Param>, body: Vec<Stmt>| Function {
            name: name.to_string(),
            params,
            ret_ty: Ty::I64,
            ret_tuple: vec![],
            struct_params: vec![],
            ret_struct: None,
            requires: vec![],
            ensures: vec![],
            body,
            span: sp(),
        };

        // 1. mHC Sinkhorn-like kernel: 2D slice + LocalArray[f32, 16] + nested loops + exp
        let f_sink = mk_fn(
            "mhc_sinkhorn_test",
            vec![
                param("x", Ty::Slice2D(ElemTy::F32)),
                param("out", Ty::MutSlice2D(ElemTy::F32)),
            ],
            vec![
                Stmt::Let {
                    name: "n".into(),
                    ty: Some(Ty::I64),
                    value: Expr::Rows("x".into(), sp()),
                    span: sp(),
                },
                Stmt::ForRange {
                    var: "r".into(),
                    start: Expr::Int(0, sp()),
                    end: Expr::Var("n".into(), sp()),
                    step: None,
                    parallel: true,
                    body: vec![
                        Stmt::LocalArray { name: "mat".into(), elem: ElemTy::F32, len: 16, span: sp() },
                        Stmt::ForRange {
                            var: "k".into(),
                            start: Expr::Int(0, sp()),
                            end: Expr::Int(16, sp()),
                            step: None,
                            parallel: false,
                            body: vec![Stmt::IndexAssign {
                                buf: "mat".into(),
                                index: Expr::Var("k".into(), sp()),
                                value: Expr::Call {
                                    name: "exp".into(),
                                    args: vec![Expr::Index2D {
                                        buf: "x".into(),
                                        row: Box::new(Expr::Var("r".into(), sp())),
                                        col: Box::new(Expr::Var("k".into(), sp())),
                                        span: sp(),
                                    }],
                                    span: sp(),
                                },
                                span: sp(),
                            }],
                            span: sp(),
                        },
                        Stmt::ForRange {
                            var: "k".into(),
                            start: Expr::Int(0, sp()),
                            end: Expr::Int(16, sp()),
                            step: None,
                            parallel: false,
                            body: vec![Stmt::Index2DAssign {
                                buf: "out".into(),
                                row: Expr::Var("r".into(), sp()),
                                col: Expr::Var("k".into(), sp()),
                                value: Expr::Index {
                                    buf: "mat".into(),
                                    index: Box::new(Expr::Var("k".into(), sp())),
                                    span: sp(),
                                },
                                span: sp(),
                            }],
                            span: sp(),
                        },
                    ],
                    span: sp(),
                },
                Stmt::Return(Some(Expr::Var("n".into(), sp())), sp()),
            ],
        );

        // 2. Cooperative CTA-per-Row Speculative TV-like reduction
        let f_coop = mk_fn(
            "spec_tv_coop_test",
            vec![
                param("p", Ty::Slice2D(ElemTy::F32)),
                param("q", Ty::Slice2D(ElemTy::F32)),
                param("out", Ty::MutSlice(ElemTy::F32)),
            ],
            vec![
                Stmt::ForRange {
                    var: "r".into(),
                    start: Expr::Int(0, sp()),
                    end: Expr::Rows("p".into(), sp()),
                    step: None,
                    parallel: true,
                    body: vec![
                        Stmt::Let {
                            name: "mp".into(),
                            ty: Some(Ty::F32),
                            value: Expr::Float(-1.0e30, sp()),
                            span: sp(),
                        },
                        Stmt::ForRange {
                            var: "c".into(),
                            start: Expr::Int(0, sp()),
                            end: Expr::Cols("p".into(), sp()),
                            step: None,
                            parallel: false,
                            body: vec![Stmt::Let {
                                name: "mp".into(),
                                ty: Some(Ty::F32),
                                value: Expr::Call {
                                    name: "max".into(),
                                    args: vec![
                                        Expr::Var("mp".into(), sp()),
                                        Expr::Index2D {
                                            buf: "p".into(),
                                            row: Box::new(Expr::Var("r".into(), sp())),
                                            col: Box::new(Expr::Var("c".into(), sp())),
                                            span: sp(),
                                        },
                                    ],
                                    span: sp(),
                                },
                                span: sp(),
                            }],
                            span: sp(),
                        },
                        Stmt::Let {
                            name: "tv".into(),
                            ty: Some(Ty::F32),
                            value: Expr::Float(0.0, sp()),
                            span: sp(),
                        },
                        Stmt::ForRange {
                            var: "c".into(),
                            start: Expr::Int(0, sp()),
                            end: Expr::Cols("p".into(), sp()),
                            step: None,
                            parallel: false,
                            body: vec![Stmt::AugAssign {
                                name: "tv".into(),
                                op: BinOp::Add,
                                value: Expr::Call {
                                    name: "abs".into(),
                                    args: vec![Expr::BinOp {
                                        op: BinOp::Sub,
                                        lhs: Box::new(Expr::Index2D {
                                            buf: "p".into(),
                                            row: Box::new(Expr::Var("r".into(), sp())),
                                            col: Box::new(Expr::Var("c".into(), sp())),
                                            span: sp(),
                                        }),
                                        rhs: Box::new(Expr::Index2D {
                                            buf: "q".into(),
                                            row: Box::new(Expr::Var("r".into(), sp())),
                                            col: Box::new(Expr::Var("c".into(), sp())),
                                            span: sp(),
                                        }),
                                        span: sp(),
                                    }],
                                    span: sp(),
                                },
                                span: sp(),
                            }],
                            span: sp(),
                        },
                        Stmt::IndexAssign {
                            buf: "out".into(),
                            index: Expr::Var("r".into(), sp()),
                            value: Expr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(Expr::Var("tv".into(), sp())),
                                rhs: Box::new(Expr::Var("mp".into(), sp())),
                                span: sp(),
                            },
                            span: sp(),
                        },
                    ],
                    span: sp(),
                },
                Stmt::Return(Some(Expr::Rows("p".into(), sp())), sp()),
            ],
        );

        // 3. BF16 + F16 elementwise kernel
        let f_half = mk_fn(
            "bf16_f16_elem_test",
            vec![
                param("a", Ty::Slice(ElemTy::BF16)),
                param("b", Ty::Slice(ElemTy::F16)),
                param("out_bf", Ty::MutSlice(ElemTy::BF16)),
                param("out_fp", Ty::MutSlice(ElemTy::F16)),
            ],
            vec![Stmt::ForRange {
                var: "i".into(),
                start: Expr::Int(0, sp()),
                end: Expr::Len("a".into(), sp()),
                step: None,
                parallel: true,
                body: vec![
                    Stmt::Let {
                        name: "s".into(),
                        ty: Some(Ty::F32),
                        value: Expr::Call {
                            name: "tanh".into(),
                            args: vec![Expr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(Expr::Index {
                                    buf: "a".into(),
                                    index: Box::new(Expr::Var("i".into(), sp())),
                                    span: sp(),
                                }),
                                rhs: Box::new(Expr::Index {
                                    buf: "b".into(),
                                    index: Box::new(Expr::Var("i".into(), sp())),
                                    span: sp(),
                                }),
                                span: sp(),
                            }],
                            span: sp(),
                        },
                        span: sp(),
                    },
                    Stmt::IndexAssign {
                        buf: "out_bf".into(),
                        index: Expr::Var("i".into(), sp()),
                        value: Expr::Var("s".into(), sp()),
                        span: sp(),
                    },
                    Stmt::IndexAssign {
                        buf: "out_fp".into(),
                        index: Expr::Var("i".into(), sp()),
                        value: Expr::Var("s".into(), sp()),
                        span: sp(),
                    },
                ],
                span: sp(),
            }],
        );

        let mut fn_vt = HashMap::new();
        let mut vt_coop = HashMap::new();
        vt_coop.insert("p".into(), Ty::Slice2D(ElemTy::F32));
        vt_coop.insert("q".into(), Ty::Slice2D(ElemTy::F32));
        vt_coop.insert("out".into(), Ty::MutSlice(ElemTy::F32));
        vt_coop.insert("r".into(), Ty::I64);
        vt_coop.insert("c".into(), Ty::I64);
        vt_coop.insert("mp".into(), Ty::F32);
        vt_coop.insert("tv".into(), Ty::F32);
        fn_vt.insert("spec_tv_coop_test".into(), vt_coop);

        let mut vt_half = HashMap::new();
        vt_half.insert("a".into(), Ty::Slice(ElemTy::BF16));
        vt_half.insert("b".into(), Ty::Slice(ElemTy::F16));
        vt_half.insert("out_bf".into(), Ty::MutSlice(ElemTy::BF16));
        vt_half.insert("out_fp".into(), Ty::MutSlice(ElemTy::F16));
        vt_half.insert("i".into(), Ty::I64);
        vt_half.insert("s".into(), Ty::F32);
        fn_vt.insert("bf16_f16_elem_test".into(), vt_half);

        let module = Module {
            name: "general_ptx_suite".into(),
            structs: vec![],
            functions: vec![f_sink, f_coop, f_half],
        };
        let bundle = emit_cuda_bundle(&module, &fn_vt, "12345678");
        assert!(bundle.ptx_src.is_ascii());
        assert_eq!(bundle.gpu_kernel_names.len(), 3);
        assert!(bundle.ptx_src.contains(".local .align 8 .b8 loc_mat[64];"));
        assert!(bundle.ptx_src.contains("ld.local.f32"));
        assert!(bundle.ptx_src.contains("st.local.f32"));
        // `LocalArray` is the explicit source-level opt-out, so the zero-stack claim is withdrawn.
        assert!(!bundle.zero_local_stack_proved);
        assert!(bundle.c_runtime_and_dispatch.contains("#define PYR_PTX_ZERO_LOCAL_STACK_PROVED 0"));
        assert!(bundle.ptx_src.contains(".shared .align 8 .b8 coop_smem[256];"));
        assert!(bundle.ptx_src.contains("shfl.sync.bfly.b32"));
        assert!(bundle.ptx_src.contains("shl.b32"));
        assert!(bundle.ptx_src.contains("cvt.rn.bf16.f32"));
        assert!(bundle.ptx_src.contains("cvt.f32.f16"));
        assert!(bundle.ptx_src.contains("cvt.rn.f16.f32"));
        assert!(bundle.ptx_src.contains("tanh.approx.f32"));
        assert!(bundle.ptx_src.contains(".reg .b16 %rs<"));
        // Phase 2 AxisInfo + Membar assertions:
        assert!(bundle.ptx_src.contains("Phase2 AxisInfo: vec1d width=8"));
        assert!(bundle.ptx_src.contains("Phase2 AxisInfo: coop_reduce width=4"));
        assert!(bundle.ptx_src.contains("Phase2 Membar: smem_ops="));
        assert!(bundle.ptx_src.contains("ld.global.v4.u32"));
        assert!(bundle.ptx_src.contains("st.global.v4.u32"));
        assert!(bundle.ptx_src.contains("cvt.rn.bf16x2.f32"));
        assert!(bundle.ptx_src.contains("cvt.rn.f16x2.f32"));
        assert!(bundle.ptx_src.contains("ld.global.v4.f32"));
    }

    #[test]
    fn emit_cuda_bundle_tensorcore_gemm_emits_mma_sync_ldmatrix_cp_async_and_rejects_perturbed() {
        let mk_gemm = |name: &str, in_e: ElemTy, out_e: ElemTy, is_nn: bool, op: BinOp| Function {
            name: name.to_string(),
            params: vec![
                param("a", Ty::Slice2D(in_e)),
                param("b", Ty::Slice2D(in_e)),
                param("out", Ty::MutSlice2D(out_e)),
            ],
            ret_ty: Ty::I64,
            ret_tuple: vec![],
            struct_params: vec![],
            ret_struct: None,
            requires: vec![],
            ensures: vec![],
            body: vec![
                Stmt::ForRange {
                    var: "r".into(),
                    start: Expr::Int(0, sp()),
                    end: Expr::Rows("a".into(), sp()),
                    step: None,
                    parallel: true,
                    body: vec![Stmt::ForRange {
                        var: "c".into(),
                        start: Expr::Int(0, sp()),
                        end: Expr::Cols("out".into(), sp()),
                        step: None,
                        parallel: false,
                        body: vec![
                            Stmt::Let {
                                name: "acc".into(),
                                ty: Some(Ty::F32),
                                value: Expr::Float(0.0, sp()),
                                span: sp(),
                            },
                            Stmt::ForRange {
                                var: "k".into(),
                                start: Expr::Int(0, sp()),
                                end: Expr::Cols("a".into(), sp()),
                                step: None,
                                parallel: false,
                                body: vec![Stmt::AugAssign {
                                    name: "acc".into(),
                                    op,
                                    value: Expr::BinOp {
                                        op: BinOp::Mul,
                                        lhs: Box::new(Expr::Call {
                                            name: "f32".into(),
                                            args: vec![Expr::Index2D {
                                                buf: "a".into(),
                                                row: Box::new(Expr::Var("r".into(), sp())),
                                                col: Box::new(Expr::Var("k".into(), sp())),
                                                span: sp(),
                                            }],
                                            span: sp(),
                                        }),
                                        rhs: Box::new(Expr::Call {
                                            name: "f32".into(),
                                            args: vec![Expr::Index2D {
                                                buf: "b".into(),
                                                row: Box::new(Expr::Var(
                                                    if is_nn { "k" } else { "c" }.into(),
                                                    sp(),
                                                )),
                                                col: Box::new(Expr::Var(
                                                    if is_nn { "c" } else { "k" }.into(),
                                                    sp(),
                                                )),
                                                span: sp(),
                                            }],
                                            span: sp(),
                                        }),
                                        span: sp(),
                                    },
                                    span: sp(),
                                }],
                                span: sp(),
                            },
                            Stmt::Index2DAssign {
                                buf: "out".into(),
                                row: Expr::Var("r".into(), sp()),
                                col: Expr::Var("c".into(), sp()),
                                value: if out_e == ElemTy::BF16 {
                                    Expr::Call {
                                        name: "bf16".into(),
                                        args: vec![Expr::Var("acc".into(), sp())],
                                        span: sp(),
                                    }
                                } else {
                                    Expr::Var("acc".into(), sp())
                                },
                                span: sp(),
                            },
                        ],
                        span: sp(),
                    }],
                    span: sp(),
                },
                Stmt::Return(Some(Expr::Rows("a".into(), sp())), sp()),
            ],
            span: sp(),
        };

        let f_bf16_nt = mk_gemm("tc_gemm_bf16_nt", ElemTy::BF16, ElemTy::BF16, false, BinOp::Add);
        let f_f16_nn = mk_gemm("tc_gemm_f16_nn", ElemTy::F16, ElemTy::F32, true, BinOp::Add);
        let f_bad = mk_gemm("tc_gemm_perturbed", ElemTy::BF16, ElemTy::F32, false, BinOp::Sub);

        let vt = HashMap::new();
        assert!(tensorcore::detect_cuda_tensorcore_gemm(&f_bf16_nt, &vt).is_some());
        assert!(tensorcore::detect_cuda_tensorcore_gemm(&f_f16_nn, &vt).is_some());
        assert!(
            tensorcore::detect_cuda_tensorcore_gemm(&f_bad, &vt).is_none(),
            "perturbed `-=` body must NOT match Tensor Core GEMM!"
        );

        let module = Module {
            name: "tc_suite".into(),
            structs: vec![],
            functions: vec![f_bf16_nt, f_f16_nn],
        };
        let bundle = emit_cuda_bundle(&module, &HashMap::new(), "deadbeef");
        assert!(bundle.ptx_src.is_ascii(), "Tensor Core PTX must be strict 7-bit ASCII");
        assert!(bundle.ptx_src.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"));
        assert!(bundle.ptx_src.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"));
        assert!(bundle.ptx_src.contains("ldmatrix.sync.aligned.m8n8.x4.shared.b16"));
        assert!(bundle.ptx_src.contains("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"));
        assert!(bundle.ptx_src.contains("cp.async.cg.shared.global"));
        assert!(bundle.ptx_src.contains("cp.async.wait_group 1;"));
        assert!(bundle.ptx_src.contains(".shared .align 128 .b8 tc_smem[49152];"));
        assert!(bundle.ptx_src.contains("Phase2 LinearLayout A: SMEM_SWIZZLE"));
        assert!(bundle.ptx_src.contains("ldmatrix_bc=1"));
        assert!(bundle.ptx_src.contains(".visible .entry tc_gemm_bf16_nt_tc_fb("));
        assert!(bundle.ptx_src.contains(".visible .entry tc_gemm_bf16_nt_bk64("));
        assert!(bundle.ptx_src.contains("Phase3.5 TensorCore BK=64"));
    }

    #[test]
    fn emit_cuda_bundle_tensorcore_epilogue_and_flashattn_emits_ptx80_and_rejects_perturbed() {
        let sp = || crate::pyvir::Span::new(1, 1);
        // 1. Test fused SiLU epilogue on BK=64 NT Tensor Core GEMM
        let mk_silu_gemm = |name: &str, bad_sign: bool| Function {
            name: name.to_string(),
            params: vec![
                crate::pyvir::Param { name: "a".into(), ty: Ty::Slice2D(ElemTy::BF16), is_secret: false, span: sp() },
                crate::pyvir::Param { name: "b".into(), ty: Ty::Slice2D(ElemTy::BF16), is_secret: false, span: sp() },
                crate::pyvir::Param { name: "out".into(), ty: Ty::MutSlice2D(ElemTy::BF16), is_secret: false, span: sp() },
            ],
            struct_params: vec![],
            ret_ty: Ty::I64,
            ret_struct: None,
            ret_tuple: vec![],
            requires: vec![],
            ensures: vec![],
            body: vec![
                Stmt::ForRange {
                    var: "r".into(),
                    start: Expr::Int(0, sp()),
                    end: Expr::Rows("a".into(), sp()),
                    step: None,
                    parallel: true,
                    body: vec![Stmt::ForRange {
                        var: "c".into(),
                        start: Expr::Int(0, sp()),
                        end: Expr::Cols("out".into(), sp()),
                        step: None,
                        parallel: false,
                        body: vec![
                            Stmt::Let { name: "acc".into(), ty: Some(Ty::F32), value: Expr::Float(0.0, sp()), span: sp() },
                            Stmt::ForRange {
                                var: "k".into(),
                                start: Expr::Int(0, sp()),
                                end: Expr::Cols("a".into(), sp()),
                                step: None,
                                parallel: false,
                                body: vec![Stmt::AugAssign {
                                    name: "acc".into(),
                                    op: BinOp::Add,
                                    value: Expr::BinOp {
                                        op: BinOp::Mul,
                                        lhs: Box::new(Expr::Call {
                                            name: "f32".into(),
                                            args: vec![Expr::Index2D {
                                                buf: "a".into(),
                                                row: Box::new(Expr::Var("r".into(), sp())),
                                                col: Box::new(Expr::Var("k".into(), sp())),
                                                span: sp(),
                                            }],
                                            span: sp(),
                                        }),
                                        rhs: Box::new(Expr::Call {
                                            name: "f32".into(),
                                            args: vec![Expr::Index2D {
                                                buf: "b".into(),
                                                row: Box::new(Expr::Var("c".into(), sp())),
                                                col: Box::new(Expr::Var("k".into(), sp())),
                                                span: sp(),
                                            }],
                                            span: sp(),
                                        }),
                                        span: sp(),
                                    },
                                    span: sp(),
                                }],
                                span: sp(),
                            },
                            Stmt::Index2DAssign {
                                buf: "out".into(),
                                row: Expr::Var("r".into(), sp()),
                                col: Expr::Var("c".into(), sp()),
                                value: Expr::Call {
                                    name: "bf16".into(),
                                    args: vec![Expr::BinOp {
                                        op: BinOp::Div,
                                        lhs: Box::new(Expr::Var("acc".into(), sp())),
                                        rhs: Box::new(Expr::BinOp {
                                            op: BinOp::Add,
                                            lhs: Box::new(Expr::Float(1.0, sp())),
                                            rhs: Box::new(Expr::Call {
                                                name: "exp".into(),
                                                args: vec![if bad_sign {
                                                    Expr::Var("acc".into(), sp())
                                                } else {
                                                    Expr::UnaryOp {
                                                        op: UnaryOp::Neg,
                                                        expr: Box::new(Expr::Var("acc".into(), sp())),
                                                        span: sp(),
                                                    }
                                                }],
                                                span: sp(),
                                            }),
                                            span: sp(),
                                        }),
                                        span: sp(),
                                    }],
                                    span: sp(),
                                },
                                span: sp(),
                            },
                        ],
                        span: sp(),
                    }],
                    span: sp(),
                },
                Stmt::Return(Some(Expr::Rows("a".into(), sp())), sp()),
            ],
            span: sp(),
        };

        let f_silu = mk_silu_gemm("tc_gemm_silu", false);
        let f_silu_bad = mk_silu_gemm("tc_gemm_silu_bad", true);
        let vt = HashMap::new();
        let p_silu = tensorcore::detect_cuda_tensorcore_gemm(&f_silu, &vt).expect("valid SiLU GEMM");
        assert_eq!(p_silu.ep_act, tensorcore::EpAct::Silu);
        assert!(
            tensorcore::detect_cuda_tensorcore_gemm(&f_silu_bad, &vt).is_none(),
            "exp(+acc) must NOT match SiLU epilogue!"
        );

        // 2. Test verified 3D Tensor Core FlashAttention-2 (Style A, BF16 causal + perturbed rejection)
        let mk_fa = |name: &str, causal: bool, bad_exp: bool| {
            let end_j = || {
                if causal {
                    Expr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(Expr::Var("i".into(), sp())),
                        rhs: Box::new(Expr::Int(1, sp())),
                        span: sp(),
                    }
                } else {
                    Expr::Dim1("k".into(), sp())
                }
            };
            let qk_dot = |s_name: &str, j_name: &str| {
                vec![
                    Stmt::Let { name: s_name.into(), ty: Some(Ty::F32), value: Expr::Float(0.0, sp()), span: sp() },
                    Stmt::ForRange {
                        var: "d".into(),
                        start: Expr::Int(0, sp()),
                        end: Expr::Dim2("q".into(), sp()),
                        step: None,
                        parallel: false,
                        body: vec![Stmt::AugAssign {
                            name: s_name.into(),
                            op: BinOp::Add,
                            value: Expr::BinOp {
                                op: BinOp::Mul,
                                lhs: Box::new(Expr::Call {
                                    name: "f32".into(),
                                    args: vec![Expr::Index3D {
                                        buf: "q".into(),
                                        i0: Box::new(Expr::Var("h".into(), sp())),
                                        i1: Box::new(Expr::Var("i".into(), sp())),
                                        i2: Box::new(Expr::Var("d".into(), sp())),
                                        span: sp(),
                                    }],
                                    span: sp(),
                                }),
                                rhs: Box::new(Expr::Call {
                                    name: "f32".into(),
                                    args: vec![Expr::Index3D {
                                        buf: "k".into(),
                                        i0: Box::new(Expr::Var("h".into(), sp())),
                                        i1: Box::new(Expr::Var(j_name.into(), sp())),
                                        i2: Box::new(Expr::Var("d".into(), sp())),
                                        span: sp(),
                                    }],
                                    span: sp(),
                                }),
                                span: sp(),
                            },
                            span: sp(),
                        }],
                        span: sp(),
                    },
                ]
            };
            let scaled_s = |sn: &str| Expr::BinOp {
                op: BinOp::Mul,
                lhs: Box::new(Expr::Var(sn.into(), sp())),
                rhs: Box::new(Expr::Var("scale".into(), sp())),
                span: sp(),
            };
            let exp_arg = |sn: &str| Expr::BinOp {
                op: if bad_exp { BinOp::Add } else { BinOp::Sub },
                lhs: Box::new(scaled_s(sn)),
                rhs: Box::new(Expr::Var("m_i".into(), sp())),
                span: sp(),
            };
            let mut j1_b = qk_dot("s1", "j");
            j1_b.push(Stmt::Let {
                name: "m_i".into(),
                ty: None,
                value: Expr::Call {
                    name: "max".into(),
                    args: vec![Expr::Var("m_i".into(), sp()), scaled_s("s1")],
                    span: sp(),
                },
                span: sp(),
            });
            let mut j2_b = qk_dot("s2", "j");
            j2_b.push(Stmt::AugAssign {
                name: "l_i".into(),
                op: BinOp::Add,
                value: Expr::Call { name: "exp".into(), args: vec![exp_arg("s2")], span: sp() },
                span: sp(),
            });
            let mut j3_b = qk_dot("s3", "j");
            j3_b.push(Stmt::AugAssign {
                name: "acc".into(),
                op: BinOp::Add,
                value: Expr::BinOp {
                    op: BinOp::Mul,
                    lhs: Box::new(Expr::Call { name: "exp".into(), args: vec![exp_arg("s3")], span: sp() }),
                    rhs: Box::new(Expr::Call {
                        name: "f32".into(),
                        args: vec![Expr::Index3D {
                            buf: "v".into(),
                            i0: Box::new(Expr::Var("h".into(), sp())),
                            i1: Box::new(Expr::Var("j".into(), sp())),
                            i2: Box::new(Expr::Var("t".into(), sp())),
                            span: sp(),
                        }],
                        span: sp(),
                    }),
                    span: sp(),
                },
                span: sp(),
            });
            Function {
                name: name.to_string(),
                params: vec![
                    crate::pyvir::Param { name: "q".into(), ty: Ty::Slice3D(ElemTy::BF16), is_secret: false, span: sp() },
                    crate::pyvir::Param { name: "k".into(), ty: Ty::Slice3D(ElemTy::BF16), is_secret: false, span: sp() },
                    crate::pyvir::Param { name: "v".into(), ty: Ty::Slice3D(ElemTy::BF16), is_secret: false, span: sp() },
                    crate::pyvir::Param { name: "out".into(), ty: Ty::MutSlice3D(ElemTy::BF16), is_secret: false, span: sp() },
                    crate::pyvir::Param { name: "scale".into(), ty: Ty::F32, is_secret: false, span: sp() },
                ],
                struct_params: vec![],
                ret_ty: Ty::I64,
                ret_struct: None,
                ret_tuple: vec![],
                requires: vec![],
                ensures: vec![],
                body: vec![
                    Stmt::ForRange {
                        var: "h".into(),
                        start: Expr::Int(0, sp()),
                        end: Expr::Dim0("q".into(), sp()),
                        step: None,
                        parallel: true,
                        body: vec![Stmt::ForRange {
                            var: "i".into(),
                            start: Expr::Int(0, sp()),
                            end: Expr::Dim1("q".into(), sp()),
                            step: None,
                            parallel: false,
                            body: vec![
                                Stmt::Let { name: "m_i".into(), ty: Some(Ty::F32), value: Expr::Float(-1e30, sp()), span: sp() },
                                Stmt::ForRange { var: "j".into(), start: Expr::Int(0, sp()), end: end_j(), step: None, parallel: false, body: j1_b, span: sp() },
                                Stmt::Let { name: "l_i".into(), ty: Some(Ty::F32), value: Expr::Float(0.0, sp()), span: sp() },
                                Stmt::ForRange { var: "j".into(), start: Expr::Int(0, sp()), end: end_j(), step: None, parallel: false, body: j2_b, span: sp() },
                                Stmt::ForRange {
                                    var: "t".into(),
                                    start: Expr::Int(0, sp()),
                                    end: Expr::Dim2("q".into(), sp()),
                                    step: None,
                                    parallel: false,
                                    body: vec![
                                        Stmt::Let { name: "acc".into(), ty: Some(Ty::F32), value: Expr::Float(0.0, sp()), span: sp() },
                                        Stmt::ForRange { var: "j".into(), start: Expr::Int(0, sp()), end: end_j(), step: None, parallel: false, body: j3_b, span: sp() },
                                        Stmt::Index3DAssign {
                                            buf: "out".into(),
                                            i0: Expr::Var("h".into(), sp()),
                                            i1: Expr::Var("i".into(), sp()),
                                            i2: Expr::Var("t".into(), sp()),
                                            value: Expr::Call {
                                                name: "bf16".into(),
                                                args: vec![Expr::BinOp {
                                                    op: BinOp::Div,
                                                    lhs: Box::new(Expr::Var("acc".into(), sp())),
                                                    rhs: Box::new(Expr::Var("l_i".into(), sp())),
                                                    span: sp(),
                                                }],
                                                span: sp(),
                                            },
                                            span: sp(),
                                        },
                                    ],
                                    span: sp(),
                                },
                            ],
                            span: sp(),
                        }],
                        span: sp(),
                    },
                    Stmt::Return(Some(Expr::Dim0("q".into(), sp())), sp()),
                ],
                span: sp(),
            }
        };

        let f_fa_causal = mk_fa("fa2_bf16_causal", true, false);
        let f_fa_bad = mk_fa("fa2_bf16_bad", true, true);
        let p_fa = flashattn::detect_cuda_tensorcore_flashattn(&f_fa_causal, &vt).expect("valid FA2");
        assert!(p_fa.causal);
        assert!(
            flashattn::detect_cuda_tensorcore_flashattn(&f_fa_bad, &vt).is_none(),
            "perturbed exp(s + m_i) must NOT match FlashAttention-2!"
        );

        let module = Module {
            name: "p35_suite".into(),
            structs: vec![],
            functions: vec![f_silu, f_fa_causal],
        };
        let bundle = emit_cuda_bundle(&module, &HashMap::new(), "deadbeef");
        assert!(bundle.ptx_src.is_ascii());
        assert!(bundle.ptx_src.contains("ex2.approx.f32"));
        assert!(bundle.ptx_src.contains(".visible .entry fa2_bf16_causal_fa64("));
        assert!(bundle.ptx_src.contains(".visible .entry fa2_bf16_causal_fa128("));
        assert!(bundle.ptx_src.contains(".visible .entry fa2_bf16_causal_fa_fb("));
        assert!(bundle.ptx_src.contains(".shared .align 256 .b8 fa_smem[24576];"));
        assert!(bundle.ptx_src.contains(".shared .align 256 .b8 fa_smem[49152];"));
        assert!(bundle.ptx_src.contains("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"));
        // Phase 4B Split-K & Phase 4C Hopper sm_90a assertions
        assert!(bundle.ptx_src.contains(".visible .entry tc_gemm_silu_splitk("));
        assert!(bundle.ptx_src.contains(".visible .entry tc_gemm_silu_splitk_red("));
        let h_ptx = bundle.hopper_ptx_src.as_ref().expect("Hopper sm_90a companion PTX emitted");
        assert!(h_ptx.is_ascii());
        assert!(h_ptx.contains(".target sm_90a"));
        assert!(h_ptx.contains(".visible .entry tc_gemm_silu_sm90a_wgmma("));
        assert!(h_ptx.contains("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16"));
        assert!(h_ptx.contains("mbarrier.init.shared::cta.b64"));
        assert!(h_ptx.contains("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"));
        let standalone_h = hopper::emit_ptx_hopper_wgmma_module(
            &module.functions[0],
            &p_silu,
            compute_ptx_reg_decls,
        );
        assert!(standalone_h.contains(".target sm_90a"));
    }

    #[test]
    fn phase4_flashattn_lse_and_backward_strict_matching_and_ptx_emission() {
        let mk_bwd = |name: &str, bad_sign: bool| {
            let sign = if bad_sign { "+" } else { "-" };
            let py = format!(
                r#"
from nytro import verified, Slice3D, Slice2D, MutSlice3D, bf16, f32, i64, prange, requires
@verified
def {name}(
    q: Slice3D[bf16], k: Slice3D[bf16], v: Slice3D[bf16],
    out: Slice3D[bf16], dout: Slice3D[bf16], lse: Slice2D[f32],
    dq: MutSlice3D[bf16], dk: MutSlice3D[bf16], dv: MutSlice3D[bf16],
    scale: f32,
) -> i64:
    requires(dim0(q) >= 1 and dim1(q) >= 1 and dim2(q) >= 1)
    requires(dim0(k) == dim0(q) and dim1(k) == dim1(q) and dim2(k) == dim2(q))
    requires(dim0(v) == dim0(q) and dim1(v) == dim1(q) and dim2(v) == dim2(q))
    requires(dim0(out) == dim0(q) and dim1(out) == dim1(q) and dim2(out) == dim2(q))
    requires(dim0(dout) == dim0(q) and dim1(dout) == dim1(q) and dim2(dout) == dim2(q))
    requires(rows(lse) == dim0(q) and cols(lse) == dim1(q))
    requires(dim0(dq) == dim0(q) and dim1(dq) == dim1(q) and dim2(dq) == dim2(q))
    requires(dim0(dk) == dim0(q) and dim1(dk) == dim1(q) and dim2(dk) == dim2(q))
    requires(dim0(dv) == dim0(q) and dim1(dv) == dim1(q) and dim2(dv) == dim2(q))
    heads: i64 = dim0(q)
    sq: i64 = dim1(q)
    sk: i64 = dim1(k)
    hd: i64 = dim2(q)
    for h in prange(0, heads):
        for i in range(0, sq):
            di: f32 = f32(0.0)
            for d in range(0, hd):
                di += f32(dout[h, i, d]) * f32(out[h, i, d])
            li: f32 = lse[h, i]
            for t in range(0, hd):
                acc_dq: f32 = f32(0.0)
                for j in range(0, i + 1):
                    s: f32 = f32(0.0)
                    dp: f32 = f32(0.0)
                    for d in range(0, hd):
                        s += f32(q[h, i, d]) * f32(k[h, j, d])
                        dp += f32(dout[h, i, d]) * f32(v[h, j, d])
                    p: f32 = exp(s * scale - li)
                    ds: f32 = p * (dp {sign} di)
                    acc_dq += ds * f32(k[h, j, t])
                dq[h, i, t] = bf16(acc_dq * scale)
        for j in range(0, sk):
            for t in range(0, hd):
                acc_dk: f32 = f32(0.0)
                acc_dv: f32 = f32(0.0)
                for i in range(j, sq):
                    di2: f32 = f32(0.0)
                    s2: f32 = f32(0.0)
                    dp2: f32 = f32(0.0)
                    for d in range(0, hd):
                        di2 += f32(dout[h, i, d]) * f32(out[h, i, d])
                        s2 += f32(q[h, i, d]) * f32(k[h, j, d])
                        dp2 += f32(dout[h, i, d]) * f32(v[h, j, d])
                    p2: f32 = exp(s2 * scale - lse[h, i])
                    ds2: f32 = p2 * (dp2 {sign} di2)
                    acc_dv += p2 * f32(dout[h, i, t])
                    acc_dk += ds2 * f32(q[h, i, t])
                dv[h, j, t] = bf16(acc_dv)
                dk[h, j, t] = bf16(acc_dk * scale)
    return heads
"#
            );
            crate::frontend::parse_python_module(name, &py).expect("parse bwd")
        };

        let m_good = mk_bwd("fa2_bwd_causal", false);
        let m_bad = mk_bwd("fa2_bwd_bad", true);
        let vt = HashMap::new();
        let p_good = flashattn_bwd::detect_cuda_tensorcore_flashattn_bwd(&m_good.functions[0], &vt)
            .expect("valid FA2 backward must match");
        assert!(p_good.causal);
        assert!(
            flashattn_bwd::detect_cuda_tensorcore_flashattn_bwd(&m_bad.functions[0], &vt).is_none(),
            "perturbed dp + di must NOT match FlashAttention-2 backward!"
        );
        let bundle = emit_cuda_bundle(&m_good, &HashMap::new(), "deadbeef");
        assert!(bundle.ptx_src.is_ascii());
        assert!(bundle.ptx_src.contains(".visible .entry fa2_bwd_causal_bwd_prep("));
        assert!(bundle.ptx_src.contains(".visible .entry fa2_bwd_causal_bwd_dq_64("));
        assert!(bundle.ptx_src.contains(".visible .entry fa2_bwd_causal_bwd_dq_128("));
        assert!(bundle.ptx_src.contains(".visible .entry fa2_bwd_causal_bwd_dkv_64("));
        assert!(bundle.ptx_src.contains(".visible .entry fa2_bwd_causal_bwd_dkv_128("));
        assert!(bundle.ptx_src.contains(".visible .entry fa2_bwd_causal_bwd_dq_fb("));
        assert!(bundle.ptx_src.contains(".visible .entry fa2_bwd_causal_bwd_dkv_fb("));
        assert!(!bundle.ptx_src.contains("atom.global"), "FA2 backward must have ZERO atomicAdd!");
    }

    #[test]
    fn phase45_fp8_sm89_and_splitk_m32_strict_matching_and_emission() {
        let mk_fp8 = |name: &str, bad_act: bool| {
            let exp_arg = if bad_act { "v" } else { "-v" };
            let py = format!(
                r#"
from nytro import verified, Slice, Slice2D, MutSlice2D, u8, bf16, f32, i64, prange, requires, fp8_e4m3_to_f32
@verified
def {name}(a: Slice2D[u8], b: Slice2D[u8], bias: Slice[f32], out: MutSlice2D[bf16], scale: f32) -> i64:
    requires(rows(a) == rows(out) and rows(b) == cols(out) and cols(a) == cols(b) and len(bias) == rows(b))
    m: i64 = rows(a)
    n: i64 = rows(b)
    k_dim: i64 = cols(a)
    for r in prange(0, m):
        for c in range(0, n):
            acc: f32 = f32(0.0)
            for k in range(0, k_dim):
                acc += fp8_e4m3_to_f32(a[r, k]) * fp8_e4m3_to_f32(b[c, k])
            v: f32 = acc * scale + bias[c]
            out[r, c] = bf16(v / (f32(1.0) + exp({exp_arg})))
    return m
"#
            );
            crate::frontend::parse_python_module(name, &py).expect("parse fp8")
        };

        let m_good = mk_fp8("fp8_gemm_silu", false);
        let m_bad = mk_fp8("fp8_gemm_bad", true);
        let vt = HashMap::new();
        let p_good = fp8::detect_cuda_fp8_tensorcore_gemm(&m_good.functions[0], &vt)
            .expect("valid FP8 GEMM must match");
        assert_eq!(p_good.ep_act, tensorcore::EpAct::Silu);
        assert!(
            fp8::detect_cuda_fp8_tensorcore_gemm(&m_bad.functions[0], &vt).is_none(),
            "perturbed exp(+v) must NOT match FP8 SiLU GEMM!"
        );
        let bundle = emit_cuda_bundle(&m_good, &HashMap::new(), "deadbeef");
        assert!(bundle.ptx_src.is_ascii());
        assert!(bundle.ptx_src.contains(".visible .entry fp8_gemm_silu_fp8_fb("));
        let ada = bundle.ada_ptx_src.as_ref().expect("Ada sm_89 companion PTX emitted");
        assert!(ada.is_ascii());
        assert!(ada.contains(".version 8.4"));
        assert!(ada.contains(".target sm_89"));
        assert!(ada.contains(".visible .entry fp8_gemm_silu_fp8_sm89("));
        assert!(ada.contains("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"));
        assert!(ada.contains(".shared .align 128 .b8 fp8_smem[49152];"));
    }

    #[test]
    fn v430_vllm_omni_wave2_128bit_ptx_strict_matching_and_tamper_rejection() {
        // 1. video_bcthw_bf16_to_bthwc_u8 (good vs missing isnan)
        let py_vid_ok = r#"
from nytro import verified, Slice3D, MutSlice2D, bf16, f32, i64, u8, prange, dim0, dim1, dim2, rows, isnan
@verified
def video_bcthw_bf16_to_bthwc_u8(src: Slice3D[bf16], low: f32, scale: f32, out: MutSlice2D[u8]) -> i64:
    n: i64 = rows(out)
    for bs in prange(0, n):
        v: f32 = f32(src[0, 0, bs])
        if isnan(v):
            v = f32(0.0)
        out[bs, 0] = u8(i64((v - low) * scale))
    return n
"#;
        let py_vid_bad = py_vid_ok.replace("        if isnan(v):\n            v = f32(0.0)\n", "");
        let m_vid_ok = crate::frontend::parse_python_module("vid_ok", py_vid_ok).expect("parse vid_ok");
        let m_vid_bad = crate::frontend::parse_python_module("vid_bad", &py_vid_bad).expect("parse vid_bad");
        assert!(matches!(
            detect_cuda_llm_kernel(&m_vid_ok.functions[0]),
            Some(CudaKernelKind::VideoBcthwToBthwcU8 { elem: ElemTy::BF16, .. })
        ));
        assert!(
            detect_cuda_llm_kernel(&m_vid_bad.functions[0]).is_none(),
            "tampered video kernel without isnan must NOT match!"
        );
        let b_vid = emit_cuda_bundle(&m_vid_ok, &HashMap::new(), "deadbeef");
        assert!(b_vid.ptx_src.contains("ld.global.cs.v4.u32"));
        assert!(b_vid.ptx_src.contains("st.global.cs.v2.u32"));
        assert!(b_vid.ptx_src.contains("cvt.rni.u32.f32"));

        // 2. snake1d_bf16 (good vs missing sin)
        let py_snk_ok = r#"
from nytro import verified, Slice, MutSlice, bf16, f32, i64, prange, sin
@verified
def snake1d_bf16(x: Slice[bf16], alpha: Slice[f32], t_dim: i64, eps: f32, out: MutSlice[bf16]) -> i64:
    n: i64 = len(x)
    for i in prange(0, n):
        a: f32 = alpha[0]
        xv: f32 = f32(x[i])
        s: f32 = sin(a * xv)
        out[i] = bf16(xv + (f32(1.0) / (a + eps)) * s * s)
    return n
"#;
        let py_snk_bad = py_snk_ok.replace("sin(a * xv)", "(a * xv)");
        let m_snk_ok = crate::frontend::parse_python_module("snk_ok", py_snk_ok).expect("parse snk_ok");
        let m_snk_bad = crate::frontend::parse_python_module("snk_bad", &py_snk_bad).expect("parse snk_bad");
        assert!(matches!(
            detect_cuda_llm_kernel(&m_snk_ok.functions[0]),
            Some(CudaKernelKind::Snake1d { elem: ElemTy::BF16, beta_buf: None, .. })
        ));
        assert!(
            detect_cuda_llm_kernel(&m_snk_bad.functions[0]).is_none(),
            "tampered snake1d without sin must NOT match!"
        );
        let b_snk = emit_cuda_bundle(&m_snk_ok, &HashMap::new(), "deadbeef");
        assert!(b_snk.ptx_src.contains("ld.global.cs.v4.u32"));
        assert!(b_snk.ptx_src.contains("cvt.rn.bf16x2.f32"));

        // 3. SeedVR2 3-kernel suite (good + tamper rejection)
        let py_sv = r#"
from nytro import verified, Slice2D, MutSlice2D, Slice3D, MutSlice, f32, i64, u8, prange, cols, exp, log, isnan
@verified
def seedvr2_srgb_to_lab_f32(rgb_chw: Slice2D[f32], out_lab_chw: MutSlice2D[f32]) -> i64:
    hw: i64 = cols(rgb_chw)
    for i in prange(0, hw):
        v: f32 = rgb_chw[0, i]
        out_lab_chw[0, i] = exp(f32(2.4) * log((v + f32(0.055)) / f32(1.055))) - f32(16.0)
    return hw
@verified
def seedvr2_lab_to_srgb_u8_hwc_f32(lab_chw: Slice2D[f32], out_hwc_u8: MutSlice2D[u8]) -> i64:
    hw: i64 = cols(lab_chw)
    for i in prange(0, hw):
        v: f32 = lab_chw[0, i]
        if isnan(v):
            v = f32(0.0)
        out_hwc_u8[i, 0] = u8(i64(exp(f32(0.41666666) * log(v + f32(1.0))) * f32(255.0) - f32(0.055)))
    return hw
@verified
def seedvr2_atrous_lowpass_121_f32(src: Slice3D[f32], radius: i64, out: MutSlice[f32]) -> i64:
    n: i64 = len(out)
    for i in prange(0, n):
        out[i] = (src[0, 0, i] + f32(2.0) * src[0, 0, i - radius]) * f32(0.0625)
    return n
"#;
        let m_sv = crate::frontend::parse_python_module("sv", py_sv).expect("parse sv");
        assert!(matches!(detect_cuda_llm_kernel(&m_sv.functions[0]), Some(CudaKernelKind::Seedvr2SrgbToLabF32 { .. })));
        assert!(matches!(detect_cuda_llm_kernel(&m_sv.functions[1]), Some(CudaKernelKind::Seedvr2LabToSrgbU8HwcF32 { .. })));
        assert!(matches!(detect_cuda_llm_kernel(&m_sv.functions[2]), Some(CudaKernelKind::Seedvr2AtrousLowpass121F32 { .. })));
        let b_sv = emit_cuda_bundle(&m_sv, &HashMap::new(), "deadbeef");
        assert!(b_sv.ptx_src.contains("ld.global.cs.v4.f32"));
        assert!(b_sv.ptx_src.contains("st.global.cs.v4.f32"));
        assert!(b_sv.ptx_src.contains("cvt.rni.u32.f32"));
    }
}
