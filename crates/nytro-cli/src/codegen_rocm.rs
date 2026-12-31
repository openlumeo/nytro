//! Zero-Dependency Dynamic AMD ROCm / HIP (`--backend rocm`) Code Generator & Runtime (`v4.0.0` Phase 4D).
//!
//! Lowers formally-verified frozen `PyVIR` (`prange` race-free LLM & ML kernels) into:
//! 1. **Strictly 7-bit ASCII AMD HIP C++ (`<module>.hip`)** covering:
//!    - **CDNA2/CDNA3 MFMA Matrix Core GEMM** (`__builtin_amdgcn_mfma_f32_16x16x16bf16_1k` /
//!      `__builtin_amdgcn_mfma_f32_16x16x16f16` on `MFMA_ARCHES` (CDNA2-CDNA4) + portable
//!      LDS-tiled fallback on RDNA/unknown `gfx*`, with fused Bias + `ReLU`/`SiLU` epilogues).
//!    - **64-lane AMD Wavefront Reductions (`__shfl_xor`)** for verified 2D `RMSNorm` and `RowSoftmax`.
//!    - **General 1D `prange` Elementwise Kernels** (`f32`/`f64`/`i64`/`i32`/`u8` arithmetic, math, casts).
//! 2. **Zero-ROCm-SDK Dynamic `libamdhip64.so` + `libhiprtc.so` C11 Runtime (`<dlfcn.h>`)** fused into
//!    the CPython `abi3` extension:
//!    - Probes `NYTRO_ROCM_LIB` -> `libamdhip64.so` -> `libamdhip64.so.6` -> `libamdhip64.so.5` and
//!      `NYTRO_HIPRTC_LIB` -> `libhiprtc.so` -> `libhiprtc.so.6` -> `libhiprtc.so.5` at runtime.
//!    - Resolves an HSACO code object from `NYTRO_ROCM_HSACO_DIR`, then the disk cache, then `hiprtc`;
//!      loads via `hipModuleLoadData`, and launches via `hipModuleLaunchKernel`.
//!    - Launches live `kDLROCM` tensors in place on the active HIP stream (no copy, no sync).
//!    - Falls back transparently to the identically-verified C11 CPU kernel (`nytro_cpu_fn_*`) on
//!      non-AMD hosts (macOS, x86 CPU, NVIDIA GPU) with zero external build dependencies.

use std::collections::HashMap;
use std::fmt::Write;

use nytro_checker::sha256::sha256_hex;

use crate::codegen_cuda::tensorcore::{
    EpAct, TcLayout, TensorCoreGemmPlan, detect_cuda_tensorcore_gemm,
};
use crate::pyvir::{BinOp, ElemTy, Expr, Function, Module, Stmt, Ty, UnaryOp};

/// CDNA architectures with the 16x16x16 MFMA builtins used below. This list drives the HIP
/// source guard, the runtime probe and therefore the launch shape, so they cannot disagree.
const MFMA_ARCHES: [&str; 5] = ["gfx90a", "gfx940", "gfx941", "gfx942", "gfx950"];

const RUNTIME_C: &str = include_str!("codegen_rocm_runtime.c");

#[derive(Clone, Debug)]
pub struct RocmBundle {
    pub hip_src: String,
    pub hip_sha256: String,
    pub c_runtime_and_dispatch: String,
    pub gpu_kernel_names: Vec<String>,
}

#[derive(Clone, Debug)]
enum RocmKernelKind {
    MfmaGemm(TensorCoreGemmPlan),
    RmsNorm2D {
        x_buf: String,
        w_buf: String,
        out_buf: String,
        eps_var: String,
    },
    RowSoftmax2D {
        x_buf: String,
        out_buf: String,
    },
    Kernel1D {
        len_buf: String,
    },
}

fn c_elem_ty(e: ElemTy) -> &'static str {
    match e {
        ElemTy::F64 => "double",
        ElemTy::F32 => "float",
        ElemTy::F16 => "pyr_f16_t",
        ElemTy::BF16 => "pyr_bf16_t",
        ElemTy::I64 => "int64_t",
        ElemTy::I32 => "int32_t",
        ElemTy::I16 => "int16_t",
        ElemTy::I8 => "int8_t",
        ElemTy::U64 => "uint64_t",
        ElemTy::U32 => "uint32_t",
        ElemTy::U16 => "uint16_t",
        ElemTy::U8 => "uint8_t",
        ElemTy::Bool => "bool",
    }
}

fn hip_elem_ty(e: ElemTy) -> &'static str {
    match e {
        ElemTy::F64 => "double",
        ElemTy::F32 => "float",
        ElemTy::F16 | ElemTy::BF16 | ElemTy::U16 => "unsigned short",
        ElemTy::I64 => "long long",
        ElemTy::I32 => "int",
        ElemTy::I16 => "short",
        ElemTy::I8 => "signed char",
        ElemTy::U64 => "unsigned long long",
        ElemTy::U32 => "unsigned int",
        ElemTy::U8 => "unsigned char",
        ElemTy::Bool => "unsigned char",
    }
}

fn c_ret_ty(t: Ty) -> &'static str {
    match t {
        Ty::I64 => "int64_t",
        Ty::I32 => "int32_t",
        Ty::I16 => "int16_t",
        Ty::I8 => "int8_t",
        Ty::F64 => "double",
        Ty::F32 => "float",
        Ty::F16 => "pyr_f16_t",
        Ty::BF16 => "pyr_bf16_t",
        Ty::U64 => "uint64_t",
        Ty::U32 => "uint32_t",
        Ty::U16 => "uint16_t",
        Ty::U8 => "uint8_t",
        Ty::Bool => "bool",
        Ty::Void => "void",
        _ => "int64_t",
    }
}

fn c_param_sig_and_args(func: &Function) -> (String, String) {
    let mut sigs = Vec::new();
    let mut args = Vec::new();
    for p in &func.params {
        match p.ty {
            Ty::Slice(e) => {
                sigs.push(format!("const {} *{}, size_t {}_len", c_elem_ty(e), p.name, p.name));
                args.push(format!("{}, {}_len", p.name, p.name));
            }
            Ty::MutSlice(e) => {
                sigs.push(format!("{} *{}, size_t {}_len", c_elem_ty(e), p.name, p.name));
                args.push(format!("{}, {}_len", p.name, p.name));
            }
            Ty::Slice2D(e) => {
                sigs.push(format!(
                    "const {} *{}, size_t {}_rows, size_t {}_cols",
                    c_elem_ty(e), p.name, p.name, p.name
                ));
                args.push(format!("{}, {}_rows, {}_cols", p.name, p.name, p.name));
            }
            Ty::MutSlice2D(e) => {
                sigs.push(format!(
                    "{} *{}, size_t {}_rows, size_t {}_cols",
                    c_elem_ty(e), p.name, p.name, p.name
                ));
                args.push(format!("{}, {}_rows, {}_cols", p.name, p.name, p.name));
            }
            Ty::Slice3D(e) => {
                sigs.push(format!(
                    "const {} *{}, size_t {}_d0, size_t {}_d1, size_t {}_d2",
                    c_elem_ty(e), p.name, p.name, p.name, p.name
                ));
                args.push(format!("{}, {}_d0, {}_d1, {}_d2", p.name, p.name, p.name, p.name));
            }
            Ty::MutSlice3D(e) => {
                sigs.push(format!(
                    "{} *{}, size_t {}_d0, size_t {}_d1, size_t {}_d2",
                    c_elem_ty(e), p.name, p.name, p.name, p.name
                ));
                args.push(format!("{}, {}_d0, {}_d1, {}_d2", p.name, p.name, p.name, p.name));
            }
            t => {
                sigs.push(format!("{} {}", c_ret_ty(t), p.name));
                args.push(p.name.clone());
            }
        }
    }
    for (idx, &t) in func.ret_tuple.iter().enumerate() {
        sigs.push(format!("{} *_pyr_ret_{idx}", c_ret_ty(t)));
        args.push(format!("_pyr_ret_{idx}"));
    }
    (sigs.join(", "), args.join(", "))
}

fn c_escape_string_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + s.len() / 8 + 16);
    for line in s.split_inclusive('\n') {
        out.push('"');
        for ch in line.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if c.is_ascii() => out.push(c),
                _ => out.push(' '),
            }
        }
        out.push_str("\"\n");
    }
    if out.is_empty() {
        out.push_str("\"\"");
    }
    out
}

fn body_contains_call(stmts: &[Stmt], target: &str) -> bool {
    fn expr_has(e: &Expr, target: &str) -> bool {
        match e {
            Expr::Call { name, args, .. } => {
                name == target || args.iter().any(|a| expr_has(a, target))
            }
            Expr::BinOp { lhs, rhs, .. } => expr_has(lhs, target) || expr_has(rhs, target),
            Expr::UnaryOp { expr, .. } => expr_has(expr, target),
            Expr::Index { index, .. } => expr_has(index, target),
            Expr::Index2D { row, col, .. } => expr_has(row, target) || expr_has(col, target),
            Expr::Index3D { i0, i1, i2, .. } => {
                expr_has(i0, target) || expr_has(i1, target) || expr_has(i2, target)
            }
            _ => false,
        }
    }
    for s in stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::AugAssign { value, .. } => {
                if expr_has(value, target) {
                    return true;
                }
            }
            Stmt::IndexAssign { index, value, .. } => {
                if expr_has(index, target) || expr_has(value, target) {
                    return true;
                }
            }
            Stmt::Index2DAssign { row, col, value, .. } => {
                if expr_has(row, target) || expr_has(col, target) || expr_has(value, target) {
                    return true;
                }
            }
            Stmt::ForRange { start, end, body, .. } => {
                if expr_has(start, target) || expr_has(end, target) || body_contains_call(body, target) {
                    return true;
                }
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                if expr_has(cond, target)
                    || body_contains_call(then_body, target)
                    || body_contains_call(else_body, target)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn detect_rocm_rmsnorm_2d(func: &Function) -> Option<RocmKernelKind> {
    if func.name != "rmsnorm_2d_f32" || func.params.len() != 4 {
        return None;
    }
    let (p0, p1, p2, p3) = (&func.params[0], &func.params[1], &func.params[2], &func.params[3]);
    if p0.ty != Ty::Slice2D(ElemTy::F32)
        || p1.ty != Ty::Slice(ElemTy::F32)
        || p2.ty != Ty::MutSlice2D(ElemTy::F32)
        || p3.ty != Ty::F32
    {
        return None;
    }
    if !body_contains_call(&func.body, "sqrt") {
        return None;
    }
    Some(RocmKernelKind::RmsNorm2D {
        x_buf: p0.name.clone(),
        w_buf: p1.name.clone(),
        out_buf: p2.name.clone(),
        eps_var: p3.name.clone(),
    })
}

fn detect_rocm_row_softmax_2d(func: &Function) -> Option<RocmKernelKind> {
    if func.name != "row_softmax_2d_f32" || func.params.len() != 2 {
        return None;
    }
    let (p0, p1) = (&func.params[0], &func.params[1]);
    if p0.ty != Ty::Slice2D(ElemTy::F32) || p1.ty != Ty::MutSlice2D(ElemTy::F32) {
        return None;
    }
    if !body_contains_call(&func.body, "exp") {
        return None;
    }
    Some(RocmKernelKind::RowSoftmax2D {
        x_buf: p0.name.clone(),
        out_buf: p1.name.clone(),
    })
}

fn hip_emit_expr(expr: &Expr, tid_var: &str) -> Option<String> {
    match expr {
        Expr::Int(v, _) => Some(format!("({v}LL)")),
        Expr::Float(v, _) => Some(format!("({v:.17e}f)")),
        Expr::Bool(b, _) => Some(if *b { "1".to_string() } else { "0".to_string() }),
        Expr::Var(v, _) => Some(if v == tid_var { "_gid".to_string() } else { v.clone() }),
        Expr::Len(b, _) => Some(format!("((long long){b}_len)")),
        Expr::Index { buf, index, .. } => {
            let idx = hip_emit_expr(index, tid_var)?;
            Some(format!("({buf}[{idx}])"))
        }
        Expr::UnaryOp { op, expr, .. } => {
            let inner = hip_emit_expr(expr, tid_var)?;
            match op {
                UnaryOp::Neg => Some(format!("(-({inner}))")),
                UnaryOp::Not => Some(format!("(!({inner}))")),
            }
        }
        Expr::BinOp { op, lhs, rhs, .. } => {
            let l = hip_emit_expr(lhs, tid_var)?;
            let r = hip_emit_expr(rhs, tid_var)?;
            let sym = match op {
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::Div => "/",
                BinOp::FloorDiv => "/",
                BinOp::Mod => "%",
                BinOp::Lt => "<",
                BinOp::Le => "<=",
                BinOp::Gt => ">",
                BinOp::Ge => ">=",
                BinOp::Eq => "==",
                BinOp::Ne => "!=",
                BinOp::And => "&&",
                BinOp::Or => "||",
                BinOp::BitAnd => "&",
                BinOp::BitOr => "|",
                BinOp::BitXor => "^",
                BinOp::Shl => "<<",
                BinOp::Shr => ">>",
            };
            Some(format!("(({l}) {sym} ({r}))"))
        }
        Expr::Call { name, args, .. } => {
            let rendered: Option<Vec<String>> = args.iter().map(|a| hip_emit_expr(a, tid_var)).collect();
            let a = rendered?;
            match (name.as_str(), a.as_slice()) {
                ("exp", [x]) => Some(format!("expf((float)({x}))")),
                ("log", [x]) => Some(format!("logf((float)({x}))")),
                ("sqrt", [x]) => Some(format!("sqrtf((float)({x}))")),
                ("tanh", [x]) => Some(format!("tanhf((float)({x}))")),
                ("abs", [x]) => Some(format!("fabsf((float)({x}))")),
                ("max", [x, y]) => Some(format!("fmaxf((float)({x}), (float)({y}))")),
                ("min", [x, y]) => Some(format!("fminf((float)({x}), (float)({y}))")),
                ("f32", [x]) => Some(format!("((float)({x}))")),
                ("f64", [x]) => Some(format!("((double)({x}))")),
                ("i64", [x]) => Some(format!("((long long)({x}))")),
                ("i32", [x]) => Some(format!("((int)({x}))")),
                ("u8", [x]) => Some(format!("((unsigned char)({x}))")),
                _ => None,
            }
        }
        _ => None,
    }
}

fn detect_and_emit_rocm_1d(func: &Function) -> Option<(RocmKernelKind, String)> {
    if !func.ret_tuple.is_empty() || !func.struct_params.is_empty() || func.ret_struct.is_some() {
        return None;
    }
    if func.params.iter().any(|p| {
        matches!(
            p.ty,
            Ty::Slice2D(_)
                | Ty::MutSlice2D(_)
                | Ty::Slice3D(_)
                | Ty::MutSlice3D(_)
                | Ty::Slice(ElemTy::F16 | ElemTy::BF16)
                | Ty::MutSlice(ElemTy::F16 | ElemTy::BF16)
        )
    }) {
        return None;
    }
    let mut par_loop = None;
    for stmt in &func.body {
        match stmt {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) | Stmt::Return(_, _) => {}
            Stmt::ForRange { var, start, end, step, parallel: true, body, .. }
                if par_loop.is_none() =>
            {
                if !matches!(start, Expr::Int(0, _)) || step.is_some_and(|s| s != 1) {
                    return None;
                }
                let Expr::Len(len_buf, _) = end else {
                    return None;
                };
                par_loop = Some((var.as_str(), len_buf.as_str(), body.as_slice()));
            }
            _ => return None,
        }
    }
    let (tid_var, len_buf, body) = par_loop?;
    let mut k_body = String::new();
    for s in body {
        match s {
            Stmt::Let { name, ty, value, .. } => {
                let rhs = hip_emit_expr(value, tid_var)?;
                let cty = match ty {
                    Some(t) => c_ret_ty(*t),
                    None => "float",
                };
                let _ = writeln!(&mut k_body, "    {cty} {name} = {rhs};");
            }
            Stmt::IndexAssign { buf, index, value, .. } => {
                let idx = hip_emit_expr(index, tid_var)?;
                let val = hip_emit_expr(value, tid_var)?;
                let _ = writeln!(&mut k_body, "    {buf}[{idx}] = {val};");
            }
            _ => return None,
        }
    }
    let mut hip_params = Vec::new();
    for p in &func.params {
        match p.ty {
            Ty::Slice(e) => {
                hip_params.push(format!("const {}* {}, unsigned long long {}_len", hip_elem_ty(e), p.name, p.name));
            }
            Ty::MutSlice(e) => {
                hip_params.push(format!("{}* {}, unsigned long long {}_len", hip_elem_ty(e), p.name, p.name));
            }
            t => hip_params.push(format!("{} {}", c_ret_ty(t), p.name)),
        }
    }
    let mut src = String::new();
    let _ = writeln!(
        &mut src,
        "extern \"C\" __global__ void {}({}) {{\n\
         \x20   long long _gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;\n\
         \x20   if (_gid >= (long long){len_buf}_len) return;\n\
         {k_body}}}\n",
        func.name,
        hip_params.join(", ")
    );
    Some((
        RocmKernelKind::Kernel1D { len_buf: len_buf.to_string() },
        src,
    ))
}

fn emit_hip_mfma_gemm(out: &mut String, func: &Function, plan: &TensorCoreGemmPlan) {
    let fname = &func.name;
    let is_bf16 = plan.in_elem == ElemTy::BF16;
    let is_nt = plan.layout == TcLayout::NT;
    let out_cty = hip_elem_ty(plan.out_elem);
    let mfma_builtin = if is_bf16 {
        "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k"
    } else {
        "__builtin_amdgcn_mfma_f32_16x16x16f16"
    };
    let ep_code = match plan.ep_act {
        EpAct::None => "",
        EpAct::Relu => "acc = acc > 0.0f ? acc : 0.0f;",
        EpAct::Silu => "acc = acc / (1.0f + expf(-acc));",
    };
    let store_expr = match plan.out_elem {
        ElemTy::F32 => "acc",
        ElemTy::BF16 => "pyr_f32_to_bf16_bits(acc)",
        ElemTy::F16 => "pyr_f32_to_f16_bits(acc)",
        _ => "acc",
    };
    let load_in_fn = if is_bf16 {
        "pyr_bf16_bits_to_f32"
    } else {
        "pyr_f16_bits_to_f32"
    };
    let b_idx_expr = if is_nt {
        "col * K + k"
    } else {
        "k * N + col"
    };
    let bias_param = if plan.bias_buf.is_some() {
        ", const float* bias"
    } else {
        ""
    };
    let bias_add = if plan.bias_buf.is_some() {
        "acc += bias[col];"
    } else {
        ""
    };

    let _ = writeln!(
        out,
        "// Verified AMD ROCm MFMA Matrix Core GEMM (CDNA2-CDNA4 + portable LDS fallback)\n\
         extern \"C\" __global__ void {fname}(\n\
         \x20   const unsigned short* A, const unsigned short* B, {out_cty}* C{bias_param},\n\
         \x20   unsigned long long M, unsigned long long N, unsigned long long K\n\
         ) {{\n\
         #if NYTRO_HIP_MFMA\n\
         \x20   // CDNA 64-lane wavefront hardware MFMA (16x16x16 -> 4 FP32 accumulators/lane)\n\
         \x20   typedef short pyr_h4 __attribute__((ext_vector_type(4)));\n\
         \x20   typedef float pyr_f4 __attribute__((ext_vector_type(4)));\n\
         \x20   unsigned int lane = threadIdx.x & 63u;\n\
         \x20   unsigned int row_in_tile = lane & 15u;\n\
         \x20   unsigned int k_grp = (lane >> 4) * 4u;\n\
         \x20   unsigned long long tile_m = (unsigned long long)blockIdx.x * 16ull;\n\
         \x20   unsigned long long tile_n = (unsigned long long)blockIdx.y * 16ull;\n\
         \x20   pyr_f4 acc_v = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
         \x20   for (unsigned long long kb = 0; kb < K; kb += 16ull) {{\n\
         \x20       pyr_h4 av = {{0, 0, 0, 0}};\n\
         \x20       pyr_h4 bv = {{0, 0, 0, 0}};\n\
         \x20       unsigned long long gm = tile_m + row_in_tile;\n\
         \x20       unsigned long long gn = tile_n + row_in_tile;\n\
         \x20       for (unsigned int i = 0; i < 4u; i++) {{\n\
         \x20           unsigned long long k = kb + k_grp + i;\n\
         \x20           if (gm < M && k < K) av[i] = (short)A[gm * K + k];\n\
         \x20           if (gn < N && k < K) bv[i] = (short)B[{b_idx_expr_mfma}];\n\
         \x20       }}\n\
         \x20       acc_v = {mfma_builtin}(av, bv, acc_v, 0, 0, 0);\n\
         \x20   }}\n\
         \x20   unsigned long long col = tile_n + (lane & 15u);\n\
         \x20   unsigned int r_base = (lane >> 4) * 4u;\n\
         \x20   for (unsigned int i = 0; i < 4u; i++) {{\n\
         \x20       unsigned long long row = tile_m + r_base + i;\n\
         \x20       if (row < M && col < N) {{\n\
         \x20           float acc = acc_v[i];\n\
         \x20           {bias_add}\n\
         \x20           {ep_code}\n\
         \x20           C[row * N + col] = {store_expr};\n\
         \x20       }}\n\
         \x20   }}\n\
         #else\n\
         \x20   // Portable AMD HIP LDS-tiled 16x16 GEMM (launched as 16x16 blocks)\n\
         \x20   unsigned long long row = (unsigned long long)blockIdx.x * 16ull + threadIdx.y;\n\
         \x20   unsigned long long col = (unsigned long long)blockIdx.y * 16ull + threadIdx.x;\n\
         \x20   if (row >= M || col >= N) return;\n\
         \x20   float acc = 0.0f;\n\
         \x20   for (unsigned long long k = 0; k < K; k++) {{\n\
         \x20       acc += {load_in_fn}(A[row * K + k]) * {load_in_fn}(B[{b_idx_expr}]);\n\
         \x20   }}\n\
         \x20   {bias_add}\n\
         \x20   {ep_code}\n\
         \x20   C[row * N + col] = {store_expr};\n\
         #endif\n\
         }}\n",
        b_idx_expr_mfma = if is_nt { "gn * K + k" } else { "k * N + gn" }
    );
}

fn emit_hip_rmsnorm_2d(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "// Verified AMD ROCm 64-lane Wavefront RMSNorm (`__shfl_xor`)\n\
         extern \"C\" __global__ void {fname}(\n\
         \x20   const float* x, const float* w, float* out, float eps,\n\
         \x20   unsigned long long rows, unsigned long long cols\n\
         ) {{\n\
         \x20   unsigned long long row = (unsigned long long)blockIdx.x;\n\
         \x20   if (row >= rows) return;\n\
         \x20   unsigned int tid = threadIdx.x;\n\
         \x20   const float* xr = x + row * cols;\n\
         \x20   float* orow = out + row * cols;\n\
         \x20   float ssq = 0.0f;\n\
         \x20   for (unsigned long long c = tid; c < cols; c += blockDim.x) {{\n\
         \x20       float v = xr[c];\n\
         \x20       ssq += v * v;\n\
         \x20   }}\n\
         \x20   // 64-lane AMD wavefront reduction\n\
         \x20   for (int off = 32; off > 0; off >>= 1) ssq += __shfl_xor(ssq, off);\n\
         \x20   __shared__ float smem[4];\n\
         \x20   if ((tid & 63u) == 0u) smem[tid >> 6] = ssq;\n\
         \x20   __syncthreads();\n\
         \x20   float tot = smem[0] + smem[1] + smem[2] + smem[3];\n\
         \x20   float inv = rsqrtf(tot / (float)cols + eps);\n\
         \x20   for (unsigned long long c = tid; c < cols; c += blockDim.x) {{\n\
         \x20       orow[c] = xr[c] * inv * w[c];\n\
         \x20   }}\n\
         }}\n"
    );
}

fn emit_hip_row_softmax_2d(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "// Verified AMD ROCm 64-lane Wavefront Row Softmax (`__shfl_xor`)\n\
         extern \"C\" __global__ void {fname}(\n\
         \x20   const float* x, float* out,\n\
         \x20   unsigned long long rows, unsigned long long cols\n\
         ) {{\n\
         \x20   unsigned long long row = (unsigned long long)blockIdx.x;\n\
         \x20   if (row >= rows) return;\n\
         \x20   unsigned int tid = threadIdx.x;\n\
         \x20   const float* xr = x + row * cols;\n\
         \x20   float* orow = out + row * cols;\n\
         \x20   float mx = -3.402823466e38f;\n\
         \x20   for (unsigned long long c = tid; c < cols; c += blockDim.x) mx = fmaxf(mx, xr[c]);\n\
         \x20   for (int off = 32; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off));\n\
         \x20   __shared__ float smem[4];\n\
         \x20   if ((tid & 63u) == 0u) smem[tid >> 6] = mx;\n\
         \x20   __syncthreads();\n\
         \x20   float rmax = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));\n\
         \x20   float lsum = 0.0f;\n\
         \x20   for (unsigned long long c = tid; c < cols; c += blockDim.x) lsum += expf(xr[c] - rmax);\n\
         \x20   for (int off = 32; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off);\n\
         \x20   if ((tid & 63u) == 0u) smem[tid >> 6] = lsum;\n\
         \x20   __syncthreads();\n\
         \x20   float inv = 1.0f / (smem[0] + smem[1] + smem[2] + smem[3]);\n\
         \x20   for (unsigned long long c = tid; c < cols; c += blockDim.x) orow[c] = expf(xr[c] - rmax) * inv;\n\
         }}\n"
    );
}

/// C fragments for one kernel's `pyr_rocm_dispatch` call.
struct RocmDispatch {
    cond: String,
    locals: String,
    /// `(pointer, byte count, is_mut)`
    bufs: Vec<(String, String, bool)>,
    args: Vec<String>,
    /// `grid_x, grid_y, block_x, block_y`
    shape: String,
    ret_len: String,
}

impl RocmDispatch {
    fn new(func: &Function, kind: &RocmKernelKind) -> Self {
        let dptr = |i: usize| format!("&_b[{i}].dptr");
        // The wavefront reductions shuffle across 64 lanes, which wave32 (RDNA) cannot do.
        let wave64 = "g_rocm_devs[g_rocm_cur_dev].wave64";
        match kind {
            RocmKernelKind::MfmaGemm(plan) => {
                let (a, b, o) = (&plan.a_buf, &plan.b_buf, &plan.out_buf);
                let out_sz = if plan.out_elem == ElemTy::F32 { 4 } else { 2 };
                let mut bufs = vec![
                    (a.clone(), format!("{a}_rows * {a}_cols * 2u"), false),
                    (b.clone(), format!("{b}_rows * {b}_cols * 2u"), false),
                    (o.clone(), format!("{o}_rows * {o}_cols * {out_sz}u"), true),
                ];
                if let Some(bias) = &plan.bias_buf {
                    bufs.push((bias.clone(), format!("{bias}_len * sizeof(float)"), false));
                }
                let mut args: Vec<String> = (0..bufs.len()).map(dptr).collect();
                args.extend(["&_m64", "&_n64", "&_k64"].map(String::from));
                Self {
                    cond: format!("{a}_rows > 0 && {o}_cols > 0 && {a}_cols > 0"),
                    locals: format!(
                        "unsigned long long _m64 = {a}_rows, _n64 = {o}_cols, _k64 = {a}_cols; int _mfma = g_rocm_devs[g_rocm_cur_dev].mfma;"
                    ),
                    bufs,
                    args,
                    shape: "(unsigned int)((_m64 + 15ull) / 16ull), (unsigned int)((_n64 + 15ull) / 16ull), _mfma ? 64u : 16u, _mfma ? 1u : 16u".into(),
                    ret_len: "_m64".into(),
                }
            }
            RocmKernelKind::RmsNorm2D { x_buf, w_buf, out_buf, eps_var } => {
                let bytes = format!("{x_buf}_rows * {x_buf}_cols * sizeof(float)");
                Self {
                    cond: format!("{wave64} && {x_buf}_rows > 0 && {x_buf}_cols > 0"),
                    locals: format!("unsigned long long _r64 = {x_buf}_rows, _c64 = {x_buf}_cols;"),
                    bufs: vec![
                        (x_buf.clone(), bytes.clone(), false),
                        (w_buf.clone(), format!("{w_buf}_len * sizeof(float)"), false),
                        (out_buf.clone(), bytes, true),
                    ],
                    args: vec![dptr(0), dptr(1), dptr(2), format!("&{eps_var}"), "&_r64".into(), "&_c64".into()],
                    shape: "(unsigned int)_r64, 1u, 256u, 1u".into(),
                    ret_len: "_r64".into(),
                }
            }
            RocmKernelKind::RowSoftmax2D { x_buf, out_buf } => {
                let bytes = format!("{x_buf}_rows * {x_buf}_cols * sizeof(float)");
                Self {
                    cond: format!("{wave64} && {x_buf}_rows > 0 && {x_buf}_cols > 0"),
                    locals: format!("unsigned long long _r64 = {x_buf}_rows, _c64 = {x_buf}_cols;"),
                    bufs: vec![(x_buf.clone(), bytes.clone(), false), (out_buf.clone(), bytes, true)],
                    args: vec![dptr(0), dptr(1), "&_r64".into(), "&_c64".into()],
                    shape: "(unsigned int)_r64, 1u, 256u, 1u".into(),
                    ret_len: "_r64".into(),
                }
            }
            RocmKernelKind::Kernel1D { len_buf } => {
                let (mut bufs, mut args, mut locals) = (Vec::new(), Vec::new(), String::new());
                for p in &func.params {
                    let n = &p.name;
                    match p.ty {
                        Ty::Slice(e) | Ty::MutSlice(e) => {
                            args.push(dptr(bufs.len()));
                            args.push(format!("&_l_{n}"));
                            let _ = write!(&mut locals, "unsigned long long _l_{n} = {n}_len; ");
                            let is_mut = matches!(p.ty, Ty::MutSlice(_));
                            bufs.push((n.clone(), format!("{n}_len * sizeof({})", c_elem_ty(e)), is_mut));
                        }
                        _ => args.push(format!("&{n}")),
                    }
                }
                Self {
                    cond: format!("{len_buf}_len > 0"),
                    locals,
                    bufs,
                    args,
                    shape: format!("(unsigned int)(({len_buf}_len + 255u) / 256u), 1u, 256u, 1u"),
                    ret_len: format!("{len_buf}_len"),
                }
            }
        }
    }
}

pub fn emit_rocm_bundle(
    module: &Module,
    fn_var_types: &HashMap<String, HashMap<String, Ty>>,
    pyvir_sha256: &str,
) -> RocmBundle {
    let mut hip = String::with_capacity(4096);
    let mfma_guard = MFMA_ARCHES.map(|a| format!("defined(__{a}__)")).join(" || ");
    let _ = writeln!(
        &mut hip,
        "// Auto-generated by Nytro v4.0.0 Phase 4D - Formally Verified Race-Free AMD ROCm / HIP\n\
         // Module: {} | PyVIR SHA-256: {pyvir_sha256}\n\
         #ifndef NYTRO_HIP_MFMA\n\
         #if {mfma_guard}\n\
         #define NYTRO_HIP_MFMA 1\n\
         #else\n\
         #define NYTRO_HIP_MFMA 0\n\
         #endif\n\
         #endif\n\
         __device__ static inline float pyr_bf16_bits_to_f32(unsigned short b) {{\n\
         \x20   unsigned int u = ((unsigned int)b) << 16;\n\
         \x20   return __uint_as_float(u);\n\
         }}\n\
         __device__ static inline unsigned short pyr_f32_to_bf16_bits(float v) {{\n\
         \x20   unsigned int u = __float_as_uint(v);\n\
         \x20   unsigned int lsb = (u >> 16) & 1u;\n\
         \x20   return (unsigned short)((u + 0x7FFFu + lsb) >> 16);\n\
         }}\n\
         __device__ static inline float pyr_f16_bits_to_f32(unsigned short h) {{\n\
         \x20   return (float)(*reinterpret_cast<const _Float16*>(&h));\n\
         }}\n\
         __device__ static inline unsigned short pyr_f32_to_f16_bits(float v) {{\n\
         \x20   _Float16 h = (_Float16)v;\n\
         \x20   return *reinterpret_cast<const unsigned short*>(&h);\n\
         }}\n",
        module.name
    );

    let mut gpu_kernel_names = Vec::new();
    let mut gpu_kinds: HashMap<String, RocmKernelKind> = HashMap::new();
    let empty = HashMap::new();

    for func in &module.functions {
        let vt = fn_var_types.get(&func.name).unwrap_or(&empty);
        if let Some(plan) = detect_cuda_tensorcore_gemm(func, vt) {
            emit_hip_mfma_gemm(&mut hip, func, &plan);
            gpu_kernel_names.push(func.name.clone());
            gpu_kinds.insert(func.name.clone(), RocmKernelKind::MfmaGemm(plan));
        } else if let Some(kind) = detect_rocm_rmsnorm_2d(func) {
            emit_hip_rmsnorm_2d(&mut hip, func);
            gpu_kernel_names.push(func.name.clone());
            gpu_kinds.insert(func.name.clone(), kind);
        } else if let Some(kind) = detect_rocm_row_softmax_2d(func) {
            emit_hip_row_softmax_2d(&mut hip, func);
            gpu_kernel_names.push(func.name.clone());
            gpu_kinds.insert(func.name.clone(), kind);
        } else if let Some((kind, k_src)) = detect_and_emit_rocm_1d(func) {
            hip.push_str(&k_src);
            gpu_kernel_names.push(func.name.clone());
            gpu_kinds.insert(func.name.clone(), kind);
        }
    }

    debug_assert!(
        hip.is_ascii(),
        "Generated AMD ROCm HIP source must be strictly 7-bit ASCII"
    );
    let hip_sha256 = sha256_hex(hip.as_bytes());
    let c_rt = emit_rocm_c_runtime(module, &hip, &hip_sha256, &gpu_kernel_names, &gpu_kinds);

    RocmBundle {
        hip_src: hip,
        hip_sha256,
        c_runtime_and_dispatch: c_rt,
        gpu_kernel_names,
    }
}

fn emit_rocm_c_runtime(
    module: &Module,
    hip_src: &str,
    hip_sha256: &str,
    gpu_kernel_names: &[String],
    gpu_kinds: &HashMap<String, RocmKernelKind>,
) -> String {
    let mut out = RUNTIME_C
        .replace("@HIP_LEN@", &hip_src.len().to_string())
        .replace("@HIP_SHA@", hip_sha256)
        .replace("@MFMA_ARCHES@", &MFMA_ARCHES.map(|a| format!("\"{a}\"")).join(", "))
        .replace("@HIP_SRC@", &c_escape_string_literal(hip_src));

    // Dispatch wrappers `nytro_fn_<name>`: HIP GPU when available, else verified C11 CPU fallback.
    // A failed dispatch on live device tensors raises instead: the CPU cannot read those pointers.
    for func in &module.functions {
        let (sig, call_args) = c_param_sig_and_args(func);
        let is_void_ret = !func.ret_tuple.is_empty() || func.ret_ty == Ty::Void;
        let ret = if is_void_ret { "void" } else { c_ret_ty(func.ret_ty) };
        let name = &func.name;
        let gpu = gpu_kinds.get(name).map(|k| RocmDispatch::new(func, k));
        if gpu.is_some() {
            let _ = writeln!(&mut out, "static PyrHipFunction g_hip_fn_{name}[PYR_ROCM_MAX_DEVS];");
        }
        let _ = writeln!(&mut out, "static {ret} nytro_fn_{name}({sig}) {{");
        if let Some(d) = &gpu {
            let bufs: Vec<String> = d
                .bufs
                .iter()
                .map(|(p, n, m)| format!("{{ (void *){p}, (size_t)({n}), {}, NULL, 0 }}", i32::from(*m)))
                .collect();
            let ret_stmt = if is_void_ret { "return;".into() } else { format!("return ({ret}){};", d.ret_len) };
            let _ = writeln!(
                &mut out,
                "    if (pyr_rocm_init() && {cond}) {{\n\
                 \x20       {locals}\n\
                 \x20       PyrRocmBuf _b[] = {{ {bufs} }};\n\
                 \x20       void *_args[] = {{ {args} }};\n\
                 \x20       if (pyr_rocm_dispatch(&g_hip_fn_{name}[g_rocm_cur_dev], \"{name}\", _b, {nb}, _args, {shape})) {{ {ret_stmt} }}\n\
                 \x20   }}",
                cond = d.cond,
                locals = d.locals,
                bufs = bufs.join(", "),
                args = d.args.join(", "),
                nb = d.bufs.len(),
                shape = d.shape,
            );
        }
        let zero = match (is_void_ret, func.ret_ty) {
            (true, _) => String::new(),
            (_, Ty::F16) => " pyr_f32_to_f16(0.0f)".into(),
            (_, Ty::BF16) => " pyr_f32_to_bf16(0.0f)".into(),
            _ => format!(" ({ret})0"),
        };
        let _ = writeln!(
            &mut out,
            "    if (g_rocm_live_dev_id >= 0) {{\n\
             \x20       if (!g_rocm_last_err[0]) snprintf(g_rocm_last_err, sizeof(g_rocm_last_err), \"no HIP path for {name} on this device or shape\");\n\
             \x20       g_rocm_live_dev_failed = 1; return{zero};\n\
             \x20   }}\n\
             \x20   g_rocm_cpu_fallbacks++;\n\
             \x20   {}nytro_cpu_fn_{name}({call_args});\n}}\n",
            if is_void_ret { "" } else { "return " },
        );
    }

    // Telemetry function `nytro_rocm_info_fn`
    let _ = writeln!(
        &mut out,
        "#ifndef NYTRO_NATIVE_NO_PYTHON\n\
         static PyObject *nytro_rocm_set_stream_fn(PyObject *self, PyObject *stream_obj) {{\n\
         \x20   (void)self;\n\
         \x20   if (stream_obj == Py_None) {{ g_rocm_active_stream = NULL; g_rocm_active_stream_set = 0; Py_RETURN_NONE; }}\n\
         \x20   unsigned long long s_val = PyLong_AsUnsignedLongLong(stream_obj);\n\
         \x20   if (s_val == (unsigned long long)-1 && PyErr_Occurred()) return NULL;\n\
         \x20   pyr_rocm_set_stream((uint64_t)s_val);\n\
         \x20   Py_RETURN_NONE;\n\
         }}\n\n\
         static PyObject *nytro_rocm_info_fn(PyObject *self, PyObject *Py_UNUSED(ignored)) {{\n\
         \x20   (void)self;\n\
         \x20   pyr_rocm_init();\n\
         \x20   PyObject *d = PyDict_New();\n\
         \x20   if (!d) return NULL;\n\
         \x20   PyrRocmDevState *ds = &g_rocm_devs[g_rocm_cur_dev];\n\
         \x20   PyObject *v_av = PyBool_FromLong(ds->avail);\n\
         \x20   PyObject *v_be = PyUnicode_FromString(\"rocm\");\n\
         \x20   PyObject *v_dev = PyUnicode_FromString(ds->name[0] ? ds->name : \"none\");\n\
         \x20   PyObject *v_err = PyUnicode_FromString(g_rocm_last_err);\n\
         \x20   PyObject *v_hb = PyLong_FromUnsignedLongLong((unsigned long long)PYR_HIP_BYTES);\n\
         \x20   PyObject *v_sha = PyUnicode_FromString(PYR_HIP_SHA256);\n\
         \x20   PyObject *v_disp = PyLong_FromUnsignedLongLong((unsigned long long)g_rocm_dispatches);\n\
         \x20   PyObject *v_fb = PyLong_FromUnsignedLongLong((unsigned long long)g_rocm_cpu_fallbacks);\n\
         \x20   PyObject *v_zc = PyLong_FromUnsignedLongLong((unsigned long long)g_rocm_zero_copy_dispatches);\n\
         \x20   PyObject *v_as = PyLong_FromUnsignedLongLong((unsigned long long)pyr_rocm_active_stream_u64());\n\
         \x20   PyObject *v_ar = PyUnicode_FromString(ds->arch);\n\
         \x20   PyObject *v_mf = PyBool_FromLong(ds->mfma);\n\
         \x20   PyObject *v_hs = PyUnicode_FromString(ds->source ? ds->source : \"\");\n\
         \x20   PyObject *v_rc = PyLong_FromUnsignedLongLong((unsigned long long)g_rocm_rtc_compiles);\n\
         \x20   PyObject *v_fu = PyLong_FromUnsignedLongLong((unsigned long long)g_rocm_device_finite_unchecked);\n\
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
         \x20   PyDict_SetItemString(d, \"backend\", v_be); Py_DECREF(v_be);\n\
         \x20   PyDict_SetItemString(d, \"device\", v_dev); Py_DECREF(v_dev);\n\
         \x20   PyDict_SetItemString(d, \"last_error\", v_err); Py_DECREF(v_err);\n\
         \x20   PyDict_SetItemString(d, \"hip_bytes\", v_hb); Py_DECREF(v_hb);\n\
         \x20   PyDict_SetItemString(d, \"hip_sha256\", v_sha); Py_DECREF(v_sha);\n\
         \x20   PyDict_SetItemString(d, \"dispatches\", v_disp); Py_DECREF(v_disp);\n\
         \x20   PyDict_SetItemString(d, \"cpu_fallbacks\", v_fb); Py_DECREF(v_fb);\n\
         \x20   PyDict_SetItemString(d, \"zero_copy_device_dispatches\", v_zc); Py_DECREF(v_zc);\n\
         \x20   PyDict_SetItemString(d, \"active_stream\", v_as); Py_DECREF(v_as);\n\
         \x20   PyDict_SetItemString(d, \"gcn_arch\", v_ar); Py_DECREF(v_ar);\n\
         \x20   PyDict_SetItemString(d, \"mfma\", v_mf); Py_DECREF(v_mf);\n\
         \x20   PyDict_SetItemString(d, \"hsaco_source\", v_hs); Py_DECREF(v_hs);\n\
         \x20   PyDict_SetItemString(d, \"hiprtc_compiles\", v_rc); Py_DECREF(v_rc);\n\
         \x20   PyDict_SetItemString(d, \"device_finite_unchecked_count\", v_fu); Py_DECREF(v_fu);\n\
         \x20   PyDict_SetItemString(d, \"gpu_kernels\", v_ks); Py_DECREF(v_ks);\n\
         \x20   return d;\n\
         }}\n\
         #endif\n"
    );

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rocm_bundle_emits_cdna_mfma_wave64_and_1d_hip_kernels() {
        let py = r#"
from nytro import verified, Slice, MutSlice, Slice2D, MutSlice2D, bf16, f32, i64, prange, requires

@verified
def mfma_gemm_silu(a: Slice2D[bf16], b: Slice2D[bf16], out: MutSlice2D[bf16]) -> i64:
    requires(rows(a) >= 1 and cols(a) >= 1 and rows(b) >= 1)
    requires(cols(b) == cols(a) and rows(out) == rows(a) and cols(out) == rows(b))
    for r in prange(0, rows(a)):
        for c in range(0, rows(b)):
            acc: f32 = f32(0.0)
            for k in range(0, cols(a)):
                acc += f32(a[r, k]) * f32(b[c, k])
            out[r, c] = bf16(acc / (f32(1.0) + exp(-acc)))
    return rows(a)

@verified
def rmsnorm_2d_f32(x: Slice2D[f32], w: Slice[f32], out: MutSlice2D[f32], eps: f32) -> i64:
    requires(rows(x) >= 1 and cols(x) >= 1 and len(w) == cols(x))
    requires(rows(out) == rows(x) and cols(out) == cols(x) and eps > 0.0)
    for i in prange(0, rows(x)):
        ss: f32 = f32(0.0)
        for j in range(0, cols(x)):
            ss += x[i, j] * x[i, j]
        inv: f32 = f32(1.0) / sqrt(ss / f32(cols(x)) + eps)
        for j in range(0, cols(x)):
            out[i, j] = x[i, j] * inv * w[j]
    return rows(x)

@verified
def vec_scale_relu(x: Slice[f32], out: MutSlice[f32], s: f32) -> i64:
    requires(len(x) >= 1 and len(out) == len(x))
    for i in prange(0, len(x)):
        out[i] = max(x[i] * s, f32(0.0))
    return len(x)
"#;
        let module = crate::frontend::parse_python_module("rocm_suite", py).expect("parse");
        let bundle = emit_rocm_bundle(&module, &HashMap::new(), "cafebabe");
        assert!(bundle.hip_src.is_ascii());
        assert_eq!(bundle.gpu_kernel_names.len(), 3);
        assert!(bundle.hip_src.contains("__builtin_amdgcn_mfma_f32_16x16x16bf16_1k"));
        assert!(bundle.hip_src.contains("extern \"C\" __global__ void mfma_gemm_silu("));
        assert!(bundle.hip_src.contains("extern \"C\" __global__ void rmsnorm_2d_f32("));
        assert!(bundle.hip_src.contains("__shfl_xor(ssq, off)"));
        assert!(bundle.hip_src.contains("extern \"C\" __global__ void vec_scale_relu("));
        assert!(bundle.c_runtime_and_dispatch.contains("libamdhip64.so"));
        assert!(bundle.c_runtime_and_dispatch.contains("libhiprtc.so"));
        assert!(bundle.c_runtime_and_dispatch.contains("nytro_rocm_info_fn"));
        let c = &bundle.c_runtime_and_dispatch;
        assert!(c.contains("nytro_cpu_fn_mfma_gemm_silu"));

        // The source guard and the runtime probe share one architecture list, including CDNA4.
        for arch in ["gfx90a", "gfx942", "gfx950"] {
            assert!(bundle.hip_src.contains(&format!("defined(__{arch}__)")));
            assert!(c.contains(&format!("\"{arch}\"")));
        }
        assert!(!bundle.hip_src.contains("gfx1200"));
        // Each path is launched with the block shape its kernel was written for.
        assert!(c.contains("_mfma ? 64u : 16u, _mfma ? 1u : 16u"));

        // Live tensors launch in place on the active stream; only the host path synchronizes.
        assert!(c.contains("if (pyr_rocm_is_live_dev_ptr(b[i].host)) { b[i].dptr = b[i].host; continue; }"));
        assert!(c.contains("0u, pyr_rocm_active_stream(), args, NULL)"));
        assert_eq!(c.matches("p_hipDeviceSynchronize()").count(), 1);
        assert!(c.contains("NYTRO_ROCM_HSACO_DIR") && !c.contains("@HIP_"));

        let abi3 = crate::codegen_c_abi3::emit_c_abi3_shim_with_rocm(&module, "cafebabe", "m.pyrcert", "", c);
        assert!(abi3.contains("#define PYR_ACCEPT_ROCM_DLPACK 1"));
        assert!(abi3.contains("#define PYR_ACCEPT_CUDA_DLPACK 0"));
        assert!(abi3.contains("if (dev_type == 10) return 1; /* kDLROCM */"));
        assert!(abi3.contains("__nytro_set_rocm_stream__"));
        assert!(abi3.contains("pyr_rocm_live_dev_register"));
    }
}
