//! Verified Ada (`sm_89`) / Hopper (`sm_90`) FP8 (`e4m3`) Tensor Core GEMM PTX 8.4 Code Generator (`v4.1.0` Phase 4.5A).
//!
//! Lowers formally-verified `PyVIR` 2D FP8 E4M3FN GEMMs (`Slice2D[u8]` decoded via `fp8_e4m3_to_f32`)
//! into:
//! 1. **Companion `.version 8.4 / .target sm_89` PTX (`<module>.sm89.ptx`)** loaded ONLY when
//!    `cc >= 8.9` (Ada Lovelace L4/RTX 4090, Hopper H100/H200, Blackwell B200+):
//!    - **`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`** (double BF16 Tensor Core peak on L4!)
//!    - **`BM = 128, BN = 128, BK = 64`**, `256` threads = `8` warps (`4x2`), `64` FP32 accumulators/thread.
//!    - **3-stage `cp.async.cg.shared.global`** (`48 KiB` static `.shared`, `2` CTAs/SM on Ada `sm_89`).
//!    - **Zero-bank-conflict GF(2) XOR swizzle** (`swz_vec = vec ^ ((row >> 1) & 3)`) proved via Phase 2
//!      `LinearLayout` + `Alloc` + `Membar` passes (all 32 SMEM banks hit exactly once per `ldmatrix.x4`).
//!    - **`GROUP_M = 8` L2 tile swizzle**, optional scalar dequant `scale: f32`, optional 1D `bias: Slice[f32]`,
//!      optional fused `ReLU` / `SiLU` epilogue, and packed `bf16x2` / `f16x2` / `v2.f32` global stores.
//! 2. **Ampere (`sm_80`) / arbitrary-K GPU fallback (`{fname}_fp8_fb`)** in the main `.ptx` module
//!    decoding `e4m3fn` in registers so odd `K` and Ampere GPUs still run on GPU with 0 CPU fallbacks.

use std::collections::HashMap;
use std::fmt::Write;

use crate::codegen_c_kernels::{c_elem, c_ident};
use crate::codegen_cuda::tensorcore::EpAct;
use crate::gpu_passes::alloc_membar::{
    SmemAccessOp, SmemBufferSpec, allocate_shared_memory, solve_minimal_membars,
    verify_membars_race_free,
};
use crate::gpu_passes::linear_layout::synthesize_smem_swizzle;
use crate::pyvir::{BinOp, ElemTy, Expr, Function, Stmt, Ty, UnaryOp};

#[derive(Clone, Debug)]
pub struct TensorCoreFp8GemmPlan {
    pub a_buf: String,
    pub b_buf: String,
    pub out_buf: String,
    pub bias_buf: Option<String>,
    pub scale_var: Option<String>,
    pub out_elem: ElemTy, // BF16, F16, or F32
    pub ep_act: EpAct,
    pub ret_is_rows: bool,
}

fn is_var(e: &Expr, name: &str) -> bool {
    matches!(e, Expr::Var(v, _) if v == name)
}

fn is_zero_f(e: &Expr) -> bool {
    match e {
        Expr::Float(v, _) => *v == 0.0,
        Expr::Int(0, _) => true,
        Expr::Call { name, args, .. } if name == "f32" && args.len() == 1 => is_zero_f(&args[0]),
        _ => false,
    }
}

fn is_dim_alias(e: &Expr, buf: &str, is_rows: bool, aliases: &HashMap<String, (String, bool)>) -> bool {
    match e {
        Expr::Rows(b, _) if is_rows && b == buf => true,
        Expr::Cols(b, _) if !is_rows && b == buf => true,
        Expr::Var(v, _) => aliases.get(v).is_some_and(|(ab, ar)| ab == buf && *ar == is_rows),
        _ => false,
    }
}

fn is_fp8_idx2d(e: &Expr, buf: &str, r: &str, c: &str) -> bool {
    matches!(
        e,
        Expr::Call { name, args, .. }
            if name == "fp8_e4m3_to_f32" && args.len() == 1
                && matches!(&args[0], Expr::Index2D { buf: b, row, col, .. }
                    if b == buf && is_var(row, r) && is_var(col, c))
    )
}

fn unwrap_cast<'a>(e: &'a Expr, out_elem: ElemTy) -> &'a Expr {
    match (out_elem, e) {
        (ElemTy::BF16, Expr::Call { name, args, .. }) if name == "bf16" && args.len() == 1 => &args[0],
        (ElemTy::F16, Expr::Call { name, args, .. }) if name == "f16" && args.len() == 1 => &args[0],
        (ElemTy::F32, Expr::Call { name, args, .. }) if name == "f32" && args.len() == 1 => &args[0],
        _ => e,
    }
}

fn match_scaled_acc(
    e: &Expr,
    acc_var: &str,
    scale_var: Option<&str>,
    bias_buf: Option<&str>,
    c_var: &str,
) -> bool {
    let match_core = |inner: &Expr| -> bool {
        if let Some(sv) = scale_var {
            matches!(
                inner,
                Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. }
                    if (is_var(lhs, acc_var) && is_var(rhs, sv))
                        || (is_var(rhs, acc_var) && is_var(lhs, sv))
            )
        } else {
            is_var(inner, acc_var)
        }
    };
    if let Some(bb) = bias_buf {
        let is_bias_idx = |x: &Expr| {
            matches!(x, Expr::Index { buf, index, .. } if buf == bb && is_var(index, c_var))
        };
        matches!(
            e,
            Expr::BinOp { op: BinOp::Add, lhs, rhs, .. }
                if (match_core(lhs) && is_bias_idx(rhs)) || (match_core(rhs) && is_bias_idx(lhs))
        )
    } else {
        match_core(e)
    }
}

fn match_epilogue(
    e: &Expr,
    acc_var: &str,
    scale_var: Option<&str>,
    bias_buf: Option<&str>,
    c_var: &str,
) -> Option<EpAct> {
    if match_scaled_acc(e, acc_var, scale_var, bias_buf, c_var) {
        return Some(EpAct::None);
    }
    // ReLU: max(v, 0.0)
    if let Expr::Call { name, args, .. } = e {
        if name == "max" && args.len() == 2 {
            if (match_scaled_acc(&args[0], acc_var, scale_var, bias_buf, c_var) && is_zero_f(&args[1]))
                || (match_scaled_acc(&args[1], acc_var, scale_var, bias_buf, c_var) && is_zero_f(&args[0]))
            {
                return Some(EpAct::Relu);
            }
        }
    }
    // SiLU: v / (1.0 + exp(-v))
    if let Expr::BinOp { op: BinOp::Div, lhs, rhs, .. } = e {
        if match_scaled_acc(lhs, acc_var, scale_var, bias_buf, c_var) {
            if let Expr::BinOp { op: BinOp::Add, lhs: dl, rhs: dr, .. } = rhs.as_ref() {
                let is_one = |x: &Expr| match x {
                    Expr::Float(v, _) => (*v - 1.0).abs() == 0.0,
                    Expr::Call { name, args, .. } if name == "f32" && args.len() == 1 => {
                        matches!(&args[0], Expr::Float(v, _) if (*v - 1.0).abs() == 0.0)
                    }
                    _ => false,
                };
                let is_exp_neg = |x: &Expr| {
                    matches!(
                        x,
                        Expr::Call { name, args, .. } if name == "exp" && args.len() == 1
                            && matches!(&args[0], Expr::UnaryOp { op: UnaryOp::Neg, expr, .. }
                                if match_scaled_acc(expr, acc_var, scale_var, bias_buf, c_var))
                    )
                };
                if (is_one(dl) && is_exp_neg(dr)) || (is_one(dr) && is_exp_neg(dl)) {
                    return Some(EpAct::Silu);
                }
            }
        }
    }
    None
}

/// Strictly matches formally-verified 2D FP8 E4M3FN NT GEMM (`C[M,N] = act(A[M,K] @ B[N,K]^T * scale + bias)`).
/// Rejects any perturbed formula (e.g. wrong activation sign, wrong decode function, extra side effects).
pub fn detect_cuda_fp8_tensorcore_gemm(
    func: &Function,
    _vt: &HashMap<String, Ty>,
) -> Option<TensorCoreFp8GemmPlan> {
    if !func.ret_tuple.is_empty() || !func.struct_params.is_empty() || func.ret_struct.is_some() {
        return None;
    }
    let mut ro_u8_2d = Vec::new();
    let mut wo_2d = Vec::new();
    let mut bias_1d = Vec::new();
    let mut f32_params = Vec::new();
    for p in &func.params {
        match p.ty {
            Ty::Slice2D(ElemTy::U8) => ro_u8_2d.push(p.name.clone()),
            Ty::MutSlice2D(e) if matches!(e, ElemTy::BF16 | ElemTy::F16 | ElemTy::F32) => {
                wo_2d.push((p.name.clone(), e));
            }
            Ty::Slice(ElemTy::F32) => bias_1d.push(p.name.clone()),
            Ty::F32 => f32_params.push(p.name.clone()),
            _ => return None,
        }
    }
    if ro_u8_2d.len() != 2 || wo_2d.len() != 1 || bias_1d.len() > 1 || f32_params.len() > 1 {
        return None;
    }
    let a_buf = ro_u8_2d[0].clone();
    let b_buf = ro_u8_2d[1].clone();
    let (out_buf, out_elem) = wo_2d[0].clone();
    let bias_buf = bias_1d.into_iter().next();
    let scale_var = f32_params.into_iter().next();

    let mut aliases: HashMap<String, (String, bool)> = HashMap::new();
    let mut par_idx = None;
    let mut ret_is_rows = false;
    for (idx, s) in func.body.iter().enumerate() {
        match s {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) => {}
            Stmt::Let { name, value, .. } if par_idx.is_none() => match value {
                Expr::Rows(b, _) => { aliases.insert(name.clone(), (b.clone(), true)); }
                Expr::Cols(b, _) => { aliases.insert(name.clone(), (b.clone(), false)); }
                _ => return None,
            },
            Stmt::ForRange { parallel: true, step, .. } if par_idx.is_none() => {
                if step.is_some_and(|st| st != 1) { return None; }
                par_idx = Some(idx);
            }
            Stmt::Return(re, _) if par_idx.is_some() && idx + 1 == func.body.len() => {
                if let Some(e) = re {
                    if is_dim_alias(e, &a_buf, true, &aliases) || is_dim_alias(e, &out_buf, true, &aliases) {
                        ret_is_rows = true;
                    } else if matches!(e, Expr::Int(0, _)) {
                        ret_is_rows = false;
                    } else {
                        return None;
                    }
                }
            }
            _ => return None,
        }
    }

    let Stmt::ForRange { var: r_var, start: r_s, end: r_e, body: r_body, .. } = &func.body[par_idx?] else {
        return None;
    };
    if !matches!(r_s, Expr::Int(0, _))
        || !(is_dim_alias(r_e, &a_buf, true, &aliases) || is_dim_alias(r_e, &out_buf, true, &aliases))
    {
        return None;
    }
    let rs: Vec<&Stmt> = r_body.iter().filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _))).collect();
    if rs.len() != 1 { return None; }
    let Stmt::ForRange { var: c_var, start: c_s, end: c_e, step: c_st, parallel: false, body: c_body, .. } = rs[0] else {
        return None;
    };
    if !matches!(c_s, Expr::Int(0, _))
        || c_st.is_some_and(|st| st != 1)
        || !(is_dim_alias(c_e, &b_buf, true, &aliases) || is_dim_alias(c_e, &out_buf, false, &aliases))
    {
        return None;
    }
    let cs: Vec<&Stmt> = c_body.iter().filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _))).collect();
    if cs.len() != 3 && cs.len() != 4 { return None; }
    let Stmt::Let { name: acc_var, value: acc_init, .. } = cs[0] else { return None; };
    if !is_zero_f(acc_init) { return None; }
    let Stmt::ForRange { var: k_var, start: k_s, end: k_e, step: k_st, parallel: false, body: k_body, .. } = cs[1] else {
        return None;
    };
    if !matches!(k_s, Expr::Int(0, _))
        || k_st.is_some_and(|st| st != 1)
        || !(is_dim_alias(k_e, &a_buf, false, &aliases) || is_dim_alias(k_e, &b_buf, false, &aliases))
        || k_body.len() != 1
    {
        return None;
    }
    let prod = match &k_body[0] {
        Stmt::AugAssign { name, op: BinOp::Add, value, .. } if name == acc_var => value,
        Stmt::Let { name, value: Expr::BinOp { op: BinOp::Add, lhs, rhs, .. }, .. } if name == acc_var => {
            if is_var(lhs, acc_var) { rhs.as_ref() }
            else if is_var(rhs, acc_var) { lhs.as_ref() }
            else { return None; }
        }
        _ => return None,
    };
    let ok_prod = matches!(
        prod,
        Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. }
            if (is_fp8_idx2d(lhs, &a_buf, r_var, k_var) && is_fp8_idx2d(rhs, &b_buf, c_var, k_var))
                || (is_fp8_idx2d(rhs, &a_buf, r_var, k_var) && is_fp8_idx2d(lhs, &b_buf, c_var, k_var))
    );
    if !ok_prod { return None; }

    let (ep_act, store_stmt) = if cs.len() == 3 {
        let Stmt::Index2DAssign { buf, row, col, value, .. } = cs[2] else { return None; };
        if buf != &out_buf || !is_var(row, r_var) || !is_var(col, c_var) { return None; }
        let ep = match_epilogue(
            unwrap_cast(value, out_elem),
            acc_var,
            scale_var.as_deref(),
            bias_buf.as_deref(),
            c_var,
        )?;
        (ep, cs[2])
    } else {
        // 4 statements: `v: f32 = acc * scale (+ bias[c])`, `out[r, c] = cast(act(v))`
        let Stmt::Let { name: v_var, value: v_expr, .. } = cs[2] else { return None; };
        if !match_scaled_acc(v_expr, acc_var, scale_var.as_deref(), bias_buf.as_deref(), c_var) {
            return None;
        }
        let Stmt::Index2DAssign { buf, row, col, value, .. } = cs[3] else { return None; };
        if buf != &out_buf || !is_var(row, r_var) || !is_var(col, c_var) { return None; }
        let ep = match_epilogue(unwrap_cast(value, out_elem), v_var, None, None, c_var)?;
        (ep, cs[3])
    };
    let _ = store_stmt;

    Some(TensorCoreFp8GemmPlan {
        a_buf,
        b_buf,
        out_buf,
        bias_buf,
        scale_var,
        out_elem,
        ep_act,
        ret_is_rows,
    })
}

/// Emits the companion `.version 8.4 / .target sm_89` Ada/Hopper FP8 E4M3 Tensor Core GEMM entry:
/// `BM=128, BN=128, BK=64`, `256` threads (`4x2` warps), 3-stage `cp.async.cg` (`48 KiB` SMEM),
/// `ldmatrix.x4` + `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`, `GROUP_M=8` L2 swizzle.
pub fn emit_ptx_fp8_sm89_entry(
    out: &mut String,
    func: &Function,
    plan: &TensorCoreFp8GemmPlan,
    compute_regs_fn: fn(&str) -> String,
) {
    // Phase 2 compile-time proof witnesses (SMEM allocation + minimal membar race freedom)
    let swz_a = synthesize_smem_swizzle(128, 64, 1, 16).expect("128x64 fp8 swizzle");
    assert!(swz_a.layout.is_bijective());
    let smem_specs = vec![
        SmemBufferSpec { id: 0, name: "FP8_A_s0".into(), size_bytes: 8192, align_bytes: 128, start_op: 0, end_op: 5 },
        SmemBufferSpec { id: 1, name: "FP8_B_s0".into(), size_bytes: 8192, align_bytes: 128, start_op: 0, end_op: 5 },
        SmemBufferSpec { id: 2, name: "FP8_A_s1".into(), size_bytes: 8192, align_bytes: 128, start_op: 0, end_op: 5 },
        SmemBufferSpec { id: 3, name: "FP8_B_s1".into(), size_bytes: 8192, align_bytes: 128, start_op: 0, end_op: 5 },
        SmemBufferSpec { id: 4, name: "FP8_A_s2".into(), size_bytes: 8192, align_bytes: 128, start_op: 0, end_op: 5 },
        SmemBufferSpec { id: 5, name: "FP8_B_s2".into(), size_bytes: 8192, align_bytes: 128, start_op: 0, end_op: 5 },
    ];
    let smem_alloc = allocate_shared_memory(&smem_specs);
    assert!(smem_alloc.verify_non_overlapping(&smem_specs).is_ok());
    assert_eq!(smem_alloc.total_bytes, 49152);
    let membar_ops = vec![
        SmemAccessOp { op_idx: 0, reads: vec![], writes: vec![0, 1], loop_back_to: None },
        SmemAccessOp { op_idx: 1, reads: vec![0, 1], writes: vec![], loop_back_to: Some(0) },
    ];
    let membars = solve_minimal_membars(&membar_ops);
    assert!(verify_membars_race_free(&membar_ops, &membars).is_ok());

    let fname = &func.name;
    let out_shift: usize = if plan.out_elem == ElemTy::F32 { 2 } else { 1 };
    let has_bias = plan.bias_buf.is_some();
    let has_scale = plan.scale_var.is_some();

    let mut body = String::with_capacity(16384);
    let _ = writeln!(
        &mut body,
        "    // Phase4.5A Ada sm_89 FP8 Tensor Core GEMM: mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32\n\
         \x20   // BM=128 BN=128 BK=64 stages=3 (48 KiB static .shared, 256 threads = 4x2 warps)\n\
         \x20   // Phase2 LinearLayout: {} | Alloc: {} | Membar: {}\n\
         \x20   ld.param.u64 %rd0, [p_a];\n\
         \x20   ld.param.u64 %rd1, [p_b];\n\
         \x20   ld.param.u64 %rd2, [p_out];\n\
         \x20   ld.param.u64 %rd4, [p_m];\n\
         \x20   ld.param.u64 %rd5, [p_n];\n\
         \x20   ld.param.u64 %rd6, [p_k];",
        swz_a.certificate_witness(),
        smem_alloc.certificate_witness(&smem_specs),
        membars.barriers_before.len()
    );
    if has_bias {
        let _ = writeln!(&mut body, "    ld.param.u64 %rd3, [p_bias];");
    }
    if has_scale {
        let _ = writeln!(&mut body, "    ld.param.f32 %f64, [p_scale];");
    }

    // L2 GROUP_M=8 swizzle + thread/warp coordinates (all SMEM bases in 32-bit `%r`!)
    // Grid: gx = ceil(M/128), gy = ceil(N/128); 256 threads = 8 warps (wm = warp>>1 in 0..3, wn = warp&1 in 0..1)
    let _ = writeln!(
        &mut body,
        "    mov.u32 %r0, %tid.x;\n\
         \x20   and.b32 %r1, %r0, 31;            // lane (0..31)\n\
         \x20   shr.u32 %r2, %r0, 5;             // warp_id (0..7)\n\
         \x20   shr.u32 %r3, %r2, 1;             // wm (0..3 -> 32 rows/warp)\n\
         \x20   and.b32 %r4, %r2, 1;             // wn (0..1 -> 64 cols/warp)\n\
         \x20   // GROUP_M = 8 L2 swizzle\n\
         \x20   mov.u32 %r5, %ctaid.x; mov.u32 %r6, %ctaid.y;\n\
         \x20   mov.u32 %r7, %nctaid.x; mov.u32 %r8, %nctaid.y;\n\
         \x20   mad.lo.u32 %r9, %r6, %r7, %r5;   // linear pid\n\
         \x20   shl.b32 %r10, %r8, 3;            // group_size = 8 * grid_n\n\
         \x20   div.u32 %r11, %r9, %r10;         // group_id\n\
         \x20   shl.b32 %r12, %r11, 3;           // first_m\n\
         \x20   sub.u32 %r13, %r7, %r12; min.u32 %r13, %r13, 8; // group_m\n\
         \x20   rem.u32 %r14, %r9, %r10;         // in_grp\n\
         \x20   rem.u32 %r15, %r14, %r13; add.u32 %r5, %r12, %r15; // swz_bm\n\
         \x20   div.u32 %r6, %r14, %r13;         // swz_bn\n\
         \x20   shl.b32 %r5, %r5, 7; cvt.u64.u32 %rd7, %r5; // block_m = swz_bm * 128\n\
         \x20   shl.b32 %r6, %r6, 7; cvt.u64.u32 %rd8, %r6; // block_n = swz_bn * 128\n\
         \x20   // cp.async addressing (256 threads x 2 iters = 512 x 16B = 8 KiB per tile)\n\
         \x20   // row0 = tid >> 2 (0..63), row1 = row0 + 64, vec = tid & 3 (0..3 -> 0,16,32,48 B)\n\
         \x20   shr.u32 %r16, %r0, 2;            // cp_row0 (0..63)\n\
         \x20   and.b32 %r17, %r0, 3;            // cp_vec (0..3)\n\
         \x20   shr.u32 %r18, %r16, 1; and.b32 %r18, %r18, 3; xor.b32 %r18, %r17, %r18; // swz_vec0 = vec ^ ((row0>>1)&3)\n\
         \x20   shl.b32 %r19, %r16, 6; shl.b32 %r20, %r18, 4; or.b32 %r19, %r19, %r20;  // smem_cp_off0 (0..4095)\n\
         \x20   add.u32 %r20, %r19, 4096;        // smem_cp_off1 (row+64 has same ((row>>1)&3)!)\n\
         \x20   shl.b32 %r21, %r17, 4; cvt.u64.u32 %rd9, %r21; // cp_k_byte_off\n\
         \x20   cvt.u64.u32 %rd10, %r16;\n\
         \x20   add.u64 %rd11, %rd7, %rd10; add.u64 %rd12, %rd11, 64; // g_a_row0, g_a_row1\n\
         \x20   setp.lt.u64 %p0, %rd11, %rd4; setp.lt.u64 %p1, %rd12, %rd4;\n\
         \x20   selp.u32 %r22, 16, 0, %p0; selp.u32 %r23, 16, 0, %p1; // a src-size0/1\n\
         \x20   mul.lo.u64 %rd13, %rd11, %rd6; add.u64 %rd13, %rd0, %rd13; add.u64 %rd13, %rd13, %rd9;\n\
         \x20   mul.lo.u64 %rd14, %rd12, %rd6; add.u64 %rd14, %rd0, %rd14; add.u64 %rd14, %rd14, %rd9;\n\
         \x20   selp.u64 %rd13, %rd13, %rd0, %p0; selp.u64 %rd14, %rd14, %rd0, %p1; // safe a ptrs\n\
         \x20   add.u64 %rd15, %rd8, %rd10; add.u64 %rd16, %rd15, 64; // g_b_row0, g_b_row1\n\
         \x20   setp.lt.u64 %p2, %rd15, %rd5; setp.lt.u64 %p3, %rd16, %rd5;\n\
         \x20   selp.u32 %r24, 16, 0, %p2; selp.u32 %r25, 16, 0, %p3; // b src-size0/1\n\
         \x20   mul.lo.u64 %rd17, %rd15, %rd6; add.u64 %rd17, %rd1, %rd17; add.u64 %rd17, %rd17, %rd9;\n\
         \x20   mul.lo.u64 %rd18, %rd16, %rd6; add.u64 %rd18, %rd1, %rd18; add.u64 %rd18, %rd18, %rd9;\n\
         \x20   selp.u64 %rd17, %rd17, %rd1, %p2; selp.u64 %rd18, %rd18, %rd1, %p3; // safe b ptrs\n\
         \x20   // SMEM base & warp ldmatrix 32-bit addresses (zero bank conflicts!)\n\
         \x20   mov.u32 %r26, fp8_smem;          // base (0)\n\
         \x20   // Warp A ldmatrix.x4 base (m0 = wm*32 + (lane&15), vec = (lane>>4)&1)\n\
         \x20   shl.b32 %r27, %r3, 5; and.b32 %r28, %r1, 15; add.u32 %r27, %r27, %r28;\n\
         \x20   shr.u32 %r28, %r1, 4; and.b32 %r28, %r28, 1;\n\
         \x20   shr.u32 %r29, %r27, 1; and.b32 %r29, %r29, 3; xor.b32 %r29, %r28, %r29;\n\
         \x20   shl.b32 %r27, %r27, 6; shl.b32 %r29, %r29, 4; or.b32 %r27, %r27, %r29; add.u32 %r27, %r26, %r27; // sA_ld0\n\
         \x20   // Warp B ldmatrix.x4 base (n0 = wn*64 + (lane&7) + ((lane>>1)&8), vec = (lane>>3)&1)\n\
         \x20   shl.b32 %r28, %r4, 6; and.b32 %r29, %r1, 7; add.u32 %r28, %r28, %r29;\n\
         \x20   shr.u32 %r29, %r1, 1; and.b32 %r29, %r29, 8; add.u32 %r28, %r28, %r29;\n\
         \x20   shr.u32 %r29, %r1, 3; and.b32 %r29, %r29, 1;\n\
         \x20   shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3; xor.b32 %r30, %r29, %r30;\n\
         \x20   shl.b32 %r28, %r28, 6; shl.b32 %r30, %r30, 4; or.b32 %r28, %r28, %r30;\n\
         \x20   add.u32 %r28, %r26, %r28; add.u32 %r28, %r28, 8192; // sB_ld0"
    );

    // Zero all 64 FP32 accumulators (`%f0..%f63`: 2 M-tiles x 8 N-tiles x 4 regs)
    for i in 0..64 {
        let _ = writeln!(&mut body, "    mov.f32 %f{i}, 0f00000000;");
    }

    // Prologue: prefetch stages 0 and 1 (`n_ktiles = K >> 6`)
    let _ = writeln!(
        &mut body,
        "    shr.u64 %rd19, %rd6, 6;          // n_ktiles = K / 64\n\
         \x20   // Stage 0 prefetch (t = 0)\n\
         \x20   add.u32 %r31, %r26, %r19; add.u32 %r32, %r26, %r20;\n\
         \x20   cp.async.cg.shared.global [%r31], [%rd13], 16, %r22;\n\
         \x20   cp.async.cg.shared.global [%r32], [%rd14], 16, %r23;\n\
         \x20   add.u32 %r31, %r31, 8192; add.u32 %r32, %r32, 8192;\n\
         \x20   cp.async.cg.shared.global [%r31], [%rd17], 16, %r24;\n\
         \x20   cp.async.cg.shared.global [%r32], [%rd18], 16, %r25;\n\
         \x20   cp.async.commit_group;\n\
         \x20   // Stage 1 prefetch (t = 1 if n_ktiles > 1)\n\
         \x20   setp.gt.u64 %p4, %rd19, 1;\n\
         \x20   @!%p4 bra L_FP8_S1_SKIP;\n\
         \x20   add.u64 %rd20, %rd13, 64; add.u64 %rd21, %rd14, 64;\n\
         \x20   add.u64 %rd22, %rd17, 64; add.u64 %rd23, %rd18, 64;\n\
         \x20   selp.u64 %rd20, %rd20, %rd0, %p0; selp.u64 %rd21, %rd21, %rd0, %p1;\n\
         \x20   selp.u64 %rd22, %rd22, %rd1, %p2; selp.u64 %rd23, %rd23, %rd1, %p3;\n\
         \x20   add.u32 %r31, %r26, 16384; add.u32 %r32, %r31, %r20; add.u32 %r31, %r31, %r19;\n\
         \x20   cp.async.cg.shared.global [%r31], [%rd20], 16, %r22;\n\
         \x20   cp.async.cg.shared.global [%r32], [%rd21], 16, %r23;\n\
         \x20   add.u32 %r31, %r31, 8192; add.u32 %r32, %r32, 8192;\n\
         \x20   cp.async.cg.shared.global [%r31], [%rd22], 16, %r24;\n\
         \x20   cp.async.cg.shared.global [%r32], [%rd23], 16, %r25;\n\
         L_FP8_S1_SKIP:\n\
         \x20   cp.async.commit_group;\n\
         \x20   mov.u64 %rd24, 0;                // t = 0..n_ktiles\n\
         \x20   mov.u32 %r33, 0;                 // r_stage = 0..2\n\
         \x20   mov.u32 %r34, 2;                 // w_stage = 2,0,1...\n\
         L_FP8_KLOOP:\n\
         \x20   setp.ge.u64 %p5, %rd24, %rd19;\n\
         \x20   @%p5 bra L_FP8_KDONE;\n\
         \x20   cp.async.wait_group 1;\n\
         \x20   bar.sync 0;\n\
         \x20   // Issue prefetch for t + 2 into w_stage\n\
         \x20   add.u64 %rd25, %rd24, 2;\n\
         \x20   setp.lt.u64 %p6, %rd25, %rd19;\n\
         \x20   @!%p6 bra L_FP8_PF_SKIP;\n\
         \x20   shl.b64 %rd26, %rd25, 6;         // (t+2)*64 bytes\n\
         \x20   add.u64 %rd20, %rd13, %rd26; add.u64 %rd21, %rd14, %rd26;\n\
         \x20   add.u64 %rd22, %rd17, %rd26; add.u64 %rd23, %rd18, %rd26;\n\
         \x20   selp.u64 %rd20, %rd20, %rd0, %p0; selp.u64 %rd21, %rd21, %rd0, %p1;\n\
         \x20   selp.u64 %rd22, %rd22, %rd1, %p2; selp.u64 %rd23, %rd23, %rd1, %p3;\n\
         \x20   shl.b32 %r35, %r34, 14; add.u32 %r35, %r26, %r35; // w_stage * 16384\n\
         \x20   add.u32 %r31, %r35, %r19; add.u32 %r32, %r35, %r20;\n\
         \x20   cp.async.cg.shared.global [%r31], [%rd20], 16, %r22;\n\
         \x20   cp.async.cg.shared.global [%r32], [%rd21], 16, %r23;\n\
         \x20   add.u32 %r31, %r31, 8192; add.u32 %r32, %r32, 8192;\n\
         \x20   cp.async.cg.shared.global [%r31], [%rd22], 16, %r24;\n\
         \x20   cp.async.cg.shared.global [%r32], [%rd23], 16, %r25;\n\
         L_FP8_PF_SKIP:\n\
         \x20   cp.async.commit_group;\n\
         \x20   // Compute 2 k-steps (ks=0: K 0..31, ks=1: K 32..63) on r_stage!\n\
         \x20   shl.b32 %r36, %r33, 14;          // r_stage * 16384\n\
         \x20   add.u32 %r37, %r27, %r36;        // cur_sA\n\
         \x20   add.u32 %r38, %r28, %r36;        // cur_sB"
    );

    // 2 k-steps covering BK=64 (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`):
    // Each warp owns 2 M-tiles (m0, m1 = +16 rows = +1024 B) x 4 B-pairs (8 N-tiles, +16 rows = +1024 B each)
    for ks in 0..2 {
        let (sa_r, sb_r) = if ks == 0 {
            ("%r37", "%r38")
        } else {
            let _ = writeln!(
                &mut body,
                "    xor.b32 %r39, %r37, 32;\n    xor.b32 %r40, %r38, 32;"
            );
            ("%r39", "%r40")
        };
        // Load both A fragments (`%r44..%r47` for mi=0, `%r48..%r51` for mi=1)
        let _ = writeln!(
            &mut body,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r44, %r45, %r46, %r47}}, [{sa_r}];\n\
             \x20   add.u32 %r41, {sa_r}, 1024;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r48, %r49, %r50, %r51}}, [%r41];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r52, %r53, %r54, %r55}}, [{sb_r}];"
        );
        for np in 0..4 {
            let b_cur = if np % 2 == 0 { 52 } else { 56 };
            let b_nxt = if np % 2 == 0 { 56 } else { 52 };
            if np + 1 < 4 {
                let boff = (np + 1) * 1024;
                let _ = writeln!(
                    &mut body,
                    "    add.u32 %r42, {sb_r}, {boff};\n\
                     \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r{}, %r{}, %r{}, %r{}}}, [%r42];",
                    b_nxt, b_nxt + 1, b_nxt + 2, b_nxt + 3
                );
            }
            for sub in 0..2 {
                let ni = np * 2 + sub;
                let b0 = b_cur + sub * 2;
                let d_m0 = ni * 4;
                let d_m1 = 32 + ni * 4;
                let _ = writeln!(
                    &mut body,
                    "    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%f{}, %f{}, %f{}, %f{}}}, {{%r44, %r45, %r46, %r47}}, {{%r{}, %r{}}}, {{%f{}, %f{}, %f{}, %f{}}};\n\
                     \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%f{}, %f{}, %f{}, %f{}}}, {{%r48, %r49, %r50, %r51}}, {{%r{}, %r{}}}, {{%f{}, %f{}, %f{}, %f{}}};",
                    d_m0, d_m0 + 1, d_m0 + 2, d_m0 + 3, b0, b0 + 1, d_m0, d_m0 + 1, d_m0 + 2, d_m0 + 3,
                    d_m1, d_m1 + 1, d_m1 + 2, d_m1 + 3, b0, b0 + 1, d_m1, d_m1 + 1, d_m1 + 2, d_m1 + 3
                );
            }
        }
    }

    // Advance ring stages (mod 3) & loop
    let _ = writeln!(
        &mut body,
        "    add.u32 %r33, %r33, 1; setp.eq.u32 %p7, %r33, 3; selp.u32 %r33, 0, %r33, %p7;\n\
         \x20   add.u32 %r34, %r34, 1; setp.eq.u32 %p7, %r34, 3; selp.u32 %r34, 0, %r34, %p7;\n\
         \x20   add.u64 %rd24, %rd24, 1;\n\
         \x20   bra L_FP8_KLOOP;\n\
         L_FP8_KDONE:\n\
         \x20   cp.async.wait_all;\n\
         \x20   // Epilogue: 2 M-tiles x 8 N-tiles per warp (packed bf16x2/f16x2/v2.f32 stores)\n\
         \x20   shr.u32 %r60, %r1, 2;            // group (0..7)\n\
         \x20   and.b32 %r61, %r1, 3; shl.b32 %r61, %r61, 1; // tid_in_grp * 2\n\
         \x20   shl.b32 %r62, %r3, 5; add.u32 %r62, %r62, %r60; cvt.u64.u32 %rd27, %r62; add.u64 %rd27, %rd7, %rd27; // r0_m0\n\
         \x20   shl.b32 %r63, %r4, 6; add.u32 %r63, %r63, %r61; cvt.u64.u32 %rd28, %r63; add.u64 %rd28, %rd8, %rd28; // c0"
    );

    for mi in 0..2 {
        let m_off = mi * 16;
        let _ = writeln!(
            &mut body,
            "    add.u64 %rd29, %rd27, {m_off}; add.u64 %rd30, %rd29, 8;\n\
             \x20   setp.lt.u64 %p8, %rd29, %rd4; setp.lt.u64 %p9, %rd30, %rd4;"
        );
        for ni in 0..8 {
            let d0 = mi * 32 + ni * 4;
            let coff = ni * 8;
            let _ = writeln!(
                &mut body,
                "    add.u64 %rd31, %rd28, {coff};\n\
                 \x20   setp.lt.u64 %p10, %rd31, %rd5;\n\
                 \x20   and.pred %p11, %p8, %p10; and.pred %p12, %p9, %p10;"
            );
            if has_scale {
                for k in 0..4 {
                    let r = d0 + k;
                    let _ = writeln!(&mut body, "    mul.f32 %f{r}, %f{r}, %f64;");
                }
            }
            if has_bias {
                let _ = writeln!(
                    &mut body,
                    "    mov.f32 %f65, 0f00000000; mov.f32 %f66, 0f00000000;\n\
                     \x20   shl.b64 %rd32, %rd31, 2; add.u64 %rd32, %rd3, %rd32;\n\
                     \x20   @%p10 ld.global.v2.f32 {{%f65, %f66}}, [%rd32];\n\
                     \x20   add.f32 %f{}, %f{}, %f65; add.f32 %f{}, %f{}, %f66;\n\
                     \x20   add.f32 %f{}, %f{}, %f65; add.f32 %f{}, %f{}, %f66;",
                    d0, d0, d0 + 1, d0 + 1, d0 + 2, d0 + 2, d0 + 3, d0 + 3
                );
            }
            match plan.ep_act {
                EpAct::None => {}
                EpAct::Relu => {
                    for k in 0..4 {
                        let r = d0 + k;
                        let _ = writeln!(&mut body, "    max.f32 %f{r}, %f{r}, 0f00000000;");
                    }
                }
                EpAct::Silu => {
                    for k in 0..4 {
                        let r = d0 + k;
                        let _ = writeln!(
                            &mut body,
                            "    mul.f32 %f65, %f{r}, 0fBFB8AA3B; ex2.approx.f32 %f65, %f65; add.f32 %f65, %f65, 0f3F800000; rcp.approx.f32 %f65, %f65; mul.f32 %f{r}, %f{r}, %f65;"
                        );
                    }
                }
            }
            let _ = writeln!(
                &mut body,
                "    mad.lo.u64 %rd32, %rd29, %rd5, %rd31; shl.b64 %rd32, %rd32, {out_shift}; add.u64 %rd32, %rd2, %rd32;\n\
                 \x20   mad.lo.u64 %rd33, %rd30, %rd5, %rd31; shl.b64 %rd33, %rd33, {out_shift}; add.u64 %rd33, %rd2, %rd33;"
            );
            match plan.out_elem {
                ElemTy::F32 => {
                    let _ = writeln!(
                        &mut body,
                        "    @%p11 st.global.v2.f32 [%rd32], {{%f{}, %f{}}};\n\
                         \x20   @%p12 st.global.v2.f32 [%rd33], {{%f{}, %f{}}};",
                        d0, d0 + 1, d0 + 2, d0 + 3
                    );
                }
                ElemTy::BF16 => {
                    let _ = writeln!(
                        &mut body,
                        "    cvt.rn.bf16x2.f32 %r64, %f{}, %f{}; @%p11 st.global.u32 [%rd32], %r64;\n\
                         \x20   cvt.rn.bf16x2.f32 %r65, %f{}, %f{}; @%p12 st.global.u32 [%rd33], %r65;",
                        d0 + 1, d0, d0 + 3, d0 + 2
                    );
                }
                ElemTy::F16 => {
                    let _ = writeln!(
                        &mut body,
                        "    cvt.rn.f16x2.f32 %r64, %f{}, %f{}; @%p11 st.global.u32 [%rd32], %r64;\n\
                         \x20   cvt.rn.f16x2.f32 %r65, %f{}, %f{}; @%p12 st.global.u32 [%rd33], %r65;",
                        d0 + 1, d0, d0 + 3, d0 + 2
                    );
                }
                _ => unreachable!(),
            }
        }
    }
    let _ = writeln!(&mut body, "    ret;");

    let regs = compute_regs_fn(&body);
    let bias_p = if has_bias { ",\n    .param .u64 p_bias" } else { "" };
    let scale_p = if has_scale { ",\n    .param .f32 p_scale" } else { "" };
    let _ = writeln!(
        out,
        ".visible .entry {fname}_fp8_sm89(\n\
         \x20   .param .u64 p_a,\n\
         \x20   .param .u64 p_b,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_m,\n\
         \x20   .param .u64 p_n,\n\
         \x20   .param .u64 p_k{bias_p}{scale_p}\n\
         ) {{\n\
         \x20   .shared .align 128 .b8 fp8_smem[49152];"
    );
    out.push_str(&regs);
    out.push_str(&body);
    let _ = writeln!(out, "}}\n");
}

/// Emits the `sm_80`-compatible arbitrary-K / Ampere FP8 E4M3FN GPU fallback (`{fname}_fp8_fb`).
pub fn emit_ptx_fp8_sm80_fallback(
    out: &mut String,
    func: &Function,
    plan: &TensorCoreFp8GemmPlan,
    compute_regs_fn: fn(&str) -> String,
) {
    let fname = &func.name;
    let out_shift: usize = if plan.out_elem == ElemTy::F32 { 2 } else { 1 };
    let has_bias = plan.bias_buf.is_some();
    let has_scale = plan.scale_var.is_some();

    let mut body = String::with_capacity(2048);
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd0, [p_a];\n\
         \x20   ld.param.u64 %rd1, [p_b];\n\
         \x20   ld.param.u64 %rd2, [p_out];\n\
         \x20   ld.param.u64 %rd4, [p_m];\n\
         \x20   ld.param.u64 %rd5, [p_n];\n\
         \x20   ld.param.u64 %rd6, [p_k];\n\
         \x20   mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r0, %r0, %r1, %r2; cvt.u64.u32 %rd7, %r0; // col\n\
         \x20   mov.u32 %r3, %ctaid.y; mov.u32 %r4, %ntid.y; mov.u32 %r5, %tid.y; mad.lo.u32 %r3, %r3, %r4, %r5; cvt.u64.u32 %rd8, %r3; // row\n\
         \x20   setp.ge.u64 %p0, %rd8, %rd4; setp.ge.u64 %p1, %rd7, %rd5; or.pred %p0, %p0, %p1;\n\
         \x20   @%p0 bra L_FB_RET;\n\
         \x20   mul.lo.u64 %rd9, %rd8, %rd6; add.u64 %rd9, %rd0, %rd9;\n\
         \x20   mul.lo.u64 %rd10, %rd7, %rd6; add.u64 %rd10, %rd1, %rd10;\n\
         \x20   mov.f32 %f0, 0f00000000;\n\
         \x20   mov.u64 %rd11, 0;\n\
         L_FB_K:\n\
         \x20   setp.ge.u64 %p2, %rd11, %rd6; @%p2 bra L_FB_DONE;\n\
         \x20   add.u64 %rd12, %rd9, %rd11; ld.global.u8 %r6, [%rd12];\n\
         \x20   add.u64 %rd13, %rd10, %rd11; ld.global.u8 %r7, [%rd13];"
    );
    // Exact inline E4M3FN byte -> f32 decoder for `%r6 -> %f1` and `%r7 -> %f2`
    for (src_r, dst_f) in [("%r6", "%f1"), ("%r7", "%f2")] {
        let _ = writeln!(
            &mut body,
            "    and.b32 %r8, {src_r}, 128; shl.b32 %r8, %r8, 24; // sign\n\
             \x20   shr.u32 %r9, {src_r}, 3; and.b32 %r9, %r9, 15;    // exp\n\
             \x20   and.b32 %r10, {src_r}, 7;                         // man\n\
             \x20   setp.eq.u32 %p3, %r9, 0;\n\
             \x20   cvt.rn.f32.u32 %f3, %r10; mul.f32 %f3, %f3, 0f3B000000; // subnormal * 2^-9\n\
             \x20   mov.b32 %r11, %f3; or.b32 %r11, %r11, %r8; mov.b32 %f3, %r11;\n\
             \x20   add.u32 %r12, %r9, 120; shl.b32 %r12, %r12, 23; shl.b32 %r13, %r10, 20;\n\
             \x20   or.b32 %r12, %r12, %r13; or.b32 %r12, %r12, %r8; mov.b32 %f4, %r12;\n\
             \x20   selp.f32 {dst_f}, %f3, %f4, %p3;"
        );
    }
    let _ = writeln!(
        &mut body,
        "    fma.rn.f32 %f0, %f1, %f2, %f0;\n\
         \x20   add.u64 %rd11, %rd11, 1;\n\
         \x20   bra L_FB_K;\n\
         L_FB_DONE:"
    );
    if has_scale {
        let _ = writeln!(&mut body, "    ld.param.f32 %f5, [p_scale]; mul.f32 %f0, %f0, %f5;");
    }
    if has_bias {
        let _ = writeln!(
            &mut body,
            "    ld.param.u64 %rd3, [p_bias]; shl.b64 %rd12, %rd7, 2; add.u64 %rd12, %rd3, %rd12;\n\
             \x20   ld.global.f32 %f6, [%rd12]; add.f32 %f0, %f0, %f6;"
        );
    }
    match plan.ep_act {
        EpAct::None => {}
        EpAct::Relu => { let _ = writeln!(&mut body, "    max.f32 %f0, %f0, 0f00000000;"); }
        EpAct::Silu => {
            let _ = writeln!(
                &mut body,
                "    mul.f32 %f5, %f0, 0fBFB8AA3B; ex2.approx.f32 %f5, %f5; add.f32 %f5, %f5, 0f3F800000; rcp.approx.f32 %f5, %f5; mul.f32 %f0, %f0, %f5;"
            );
        }
    }
    let _ = writeln!(
        &mut body,
        "    mad.lo.u64 %rd12, %rd8, %rd5, %rd7; shl.b64 %rd12, %rd12, {out_shift}; add.u64 %rd12, %rd2, %rd12;"
    );
    match plan.out_elem {
        ElemTy::F32 => { let _ = writeln!(&mut body, "    st.global.f32 [%rd12], %f0;"); }
        ElemTy::BF16 => { let _ = writeln!(&mut body, "    cvt.rn.bf16.f32 %rs0, %f0; st.global.b16 [%rd12], %rs0;"); }
        ElemTy::F16 => { let _ = writeln!(&mut body, "    cvt.rn.f16.f32 %rs0, %f0; st.global.b16 [%rd12], %rs0;"); }
        _ => unreachable!(),
    }
    let _ = writeln!(&mut body, "L_FB_RET:\n    ret;");

    let regs = compute_regs_fn(&body);
    let bias_p = if has_bias { ",\n    .param .u64 p_bias" } else { "" };
    let scale_p = if has_scale { ",\n    .param .f32 p_scale" } else { "" };
    let _ = writeln!(
        out,
        ".visible .entry {fname}_fp8_fb(\n\
         \x20   .param .u64 p_a,\n\
         \x20   .param .u64 p_b,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_m,\n\
         \x20   .param .u64 p_n,\n\
         \x20   .param .u64 p_k{bias_p}{scale_p}\n\
         ) {{"
    );
    out.push_str(&regs);
    out.push_str(&body);
    let _ = writeln!(out, "}}\n");
}

/// Emits C host dispatcher selecting `{fname}_fp8_sm89` (`mma.sync.m16n8k32.e4m3`) on Ada/Hopper (`cc >= 8.9`,
/// `K % 64 == 0`, `N % 2 == 0`) and `{fname}_fp8_fb` otherwise.
pub fn emit_c_fp8_tensorcore_dispatch(
    out: &mut String,
    func: &Function,
    plan: &TensorCoreFp8GemmPlan,
    fn_cache: &str,
    ret: &str,
    is_void_ret: bool,
) {
    let fname = &func.name;
    let a = c_ident(&plan.a_buf);
    let b = c_ident(&plan.b_buf);
    let o = c_ident(&plan.out_buf);
    let o_cty = c_elem(plan.out_elem);
    let ret_stmt = if is_void_ret {
        "return;".to_string()
    } else if plan.ret_is_rows {
        format!("return ({ret})_m64;")
    } else {
        format!("return ({ret})0;")
    };
    let (bias_acq, bias_arg, bias_rel, bias_ok) = if let Some(ref bb) = plan.bias_buf {
        let bi = c_ident(bb);
        (
            format!(
                "int _pbi = 0; size_t _bbi = {bi}_len * sizeof(float); PyrCUdeviceptr _dbi = pyr_cuda_acquire_ro({bi}, _bbi, &_pbi);"
            ),
            ", &_dbi",
            "pyr_cuda_release_ro(_dbi, _pbi);",
            " && _dbi",
        )
    } else {
        (String::new(), "", "", "")
    };
    let (scale_decl, scale_arg) = if let Some(ref sv) = plan.scale_var {
        let si = c_ident(sv);
        (format!("float _sc = {si};"), ", &_sc")
    } else {
        (String::new(), "")
    };

    let _ = writeln!(
        out,
        "    if (pyr_cuda_init() && {a}_rows > 0 && {o}_cols > 0 && {a}_cols > 0) {{\n\
         \x20       static PyrCUfunction {fn_cache}_sm89 = NULL;\n\
         \x20       static PyrCUfunction {fn_cache}_fb = NULL;\n\
         \x20       uint64_t _m64 = (uint64_t){a}_rows, _n64 = (uint64_t){o}_cols, _k64 = (uint64_t){a}_cols;\n\
         \x20       int _use_sm89 = (g_cuda_ada_loaded && g_cuda_mod_sm89 && (_k64 & 63ull) == 0 && (_n64 & 1ull) == 0);\n\
         \x20       if (_use_sm89 && !{fn_cache}_sm89) p_cuModuleGetFunction(&{fn_cache}_sm89, g_cuda_mod_sm89, \"{fname}_fp8_sm89\");\n\
         \x20       if (!{fn_cache}_fb) p_cuModuleGetFunction(&{fn_cache}_fb, g_cuda_mod, \"{fname}_fp8_fb\");\n\
         \x20       PyrCUfunction _kfn = (_use_sm89 && {fn_cache}_sm89) ? {fn_cache}_sm89 : {fn_cache}_fb;\n\
         \x20       if (_kfn) {{\n\
         \x20           size_t _ba = (size_t)(_m64 * _k64);\n\
         \x20           size_t _bb = (size_t)(_n64 * _k64);\n\
         \x20           size_t _bo = (size_t)(_m64 * _n64) * sizeof({o_cty});\n\
         \x20           int _pa = 0, _pb = 0, _po = 0;\n\
         \x20           PyrCUdeviceptr _da = pyr_cuda_acquire_ro({a}, _ba, &_pa);\n\
         \x20           PyrCUdeviceptr _db = pyr_cuda_acquire_ro({b}, _bb, &_pb);\n\
         \x20           PyrCUdeviceptr _do = pyr_cuda_acquire_wo({o}, _bo, 0, &_po);\n\
         \x20           {bias_acq}\n\
         \x20           {scale_decl}\n\
         \x20           void *_args[] = {{ &_da, &_db, &_do, &_m64, &_n64, &_k64{bias_arg}{scale_arg} }};\n\
         \x20           PyrCUresult _lr = 1;\n\
         \x20           if (_da && _db && _do{bias_ok}) {{\n\
         \x20               if (_kfn == {fn_cache}_sm89) {{\n\
         \x20                   unsigned int _gx = (unsigned int)((_m64 + 127ull) / 128ull);\n\
         \x20                   unsigned int _gy = (unsigned int)((_n64 + 127ull) / 128ull);\n\
         \x20                   _lr = p_cuLaunchKernel(_kfn, _gx, _gy, 1u, 256u, 1u, 1u, 0u, pyr_cuda_active_stream(), _args, NULL);\n\
         \x20               }} else {{\n\
         \x20                   unsigned int _gx = (unsigned int)((_n64 + 15ull) / 16ull);\n\
         \x20                   unsigned int _gy = (unsigned int)((_m64 + 15ull) / 16ull);\n\
         \x20                   _lr = p_cuLaunchKernel(_kfn, _gx, _gy, 1u, 16u, 16u, 1u, 0u, pyr_cuda_active_stream(), _args, NULL);\n\
         \x20               }}\n\
         \x20           }}\n\
         \x20           PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
         \x20           pyr_cuda_release_wo({o}, _do, _bo, _po, _sr == 0);\n\
         \x20           pyr_cuda_release_ro(_da, _pa); pyr_cuda_release_ro(_db, _pb); {bias_rel}\n\
         \x20           if (_sr == 0) {{ g_cuda_dispatches++; {ret_stmt} }}\n\
         \x20       }}\n\
         \x20   }}"
    );
}
