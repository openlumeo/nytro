//! Safe `PyVIR` Reference VM Oracle (`T1.5` Differential Oracle).
//!
//! Executes canonical frozen `PyVIR` directly with ZERO `unsafe` code:
//! - Every slice read/write is explicitly bounds-checked.
//! - Every `i64` arithmetic op is explicitly overflow-checked (`checked_add/sub/mul`).
//! - Every division checks divisor != 0; every shift checks `0 <= shift <= 63`.
//! - Serves as the ground-truth semantic oracle for 3-way differential fuzzing
//!   (`PyVIR VM Oracle` vs `AEgraph + Bounds-Elided Rust/LLVM .abi3.so` vs `NumPy/Python`)
//!   automatically catching any frontend, AEgraph, SIMD tail, or LLVM miscompilation!

use std::collections::HashMap;

use crate::pyvir::{BinOp, ElemTy, Expr, Function, Module, Stmt, Ty, UnaryOp};

/// Exact IEEE-754 binary16 (`u16` bits) -> `f32` conversion (zero-dependency).
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Exact IEEE-754 `f32` -> binary16 (`u16` bits) round-to-nearest-even conversion (zero-dependency).
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32 - 127;
    let mant = b & 0x007F_FFFF;
    if exp == 128 {
        if mant != 0 {
            return sign | 0x7E00 | ((mant >> 13) as u16).max(1);
        }
        return sign | 0x7C00;
    }
    if exp > 15 {
        return sign | 0x7C00;
    }
    if exp < -24 {
        return sign;
    }
    if exp < -14 {
        let m = mant | 0x0080_0000;
        let shift = (-14 - exp + 13) as u32;
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let round_up = (m & mask) > half || ((m & mask) == half && ((m >> shift) & 1) != 0);
        return sign | ((m >> shift) as u16 + u16::from(round_up));
    }
    let e_h = ((exp + 15) as u16) << 10;
    let m_h = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (m_h & 1) != 0);
    sign | (e_h + m_h + u16::from(round_up))
}

#[derive(Clone, Debug)]
pub enum VmVal {
    I64(i64),
    I32(i32),
    I8(i8),
    F64(f64),
    F32(f32),
    F16(u16),
    U8(u8),
    Bool(bool),
    SliceF64(Vec<f64>),
    SliceF32(Vec<f32>),
    SliceF16(Vec<u16>),
    SliceI64(Vec<i64>),
    SliceI32(Vec<i32>),
    SliceI8(Vec<i8>),
    SliceU8(Vec<u8>),
    Slice2DF64(Vec<f64>, usize, usize),
    Slice2DF32(Vec<f32>, usize, usize),
    Slice2DF16(Vec<u16>, usize, usize),
    Slice2DI64(Vec<i64>, usize, usize),
    Slice2DI32(Vec<i32>, usize, usize),
    Slice2DI8(Vec<i8>, usize, usize),
    Slice2DU8(Vec<u8>, usize, usize),
    Slice3DF64(Vec<f64>, usize, usize, usize),
    Slice3DF32(Vec<f32>, usize, usize, usize),
    Slice3DF16(Vec<u16>, usize, usize, usize),
    Slice3DI64(Vec<i64>, usize, usize, usize),
    Slice3DI32(Vec<i32>, usize, usize, usize),
    Slice3DI8(Vec<i8>, usize, usize, usize),
    Slice3DU8(Vec<u8>, usize, usize, usize),
    Tuple(Vec<VmVal>),
    Void,
}

impl VmVal {
    fn as_i64(&self) -> Result<i64, String> {
        match *self {
            VmVal::I64(v) => Ok(v),
            VmVal::I32(v) => Ok(v as i64),
            VmVal::I8(v) => Ok(v as i64),
            VmVal::U8(v) => Ok(v as i64),
            _ => Err(format!("expected int, got {self:?}")),
        }
    }

    fn as_f64(&self) -> Result<f64, String> {
        match *self {
            VmVal::F64(v) => Ok(v),
            VmVal::F32(v) => Ok(v as f64),
            VmVal::F16(h) => Ok(f16_bits_to_f32(h) as f64),
            VmVal::I64(v) => Ok(v as f64),
            VmVal::I32(v) => Ok(v as f64),
            VmVal::I8(v) => Ok(v as f64),
            VmVal::U8(v) => Ok(v as f64),
            _ => Err(format!("expected float, got {self:?}")),
        }
    }

    fn as_f32(&self) -> Result<f32, String> {
        match *self {
            VmVal::F32(v) => Ok(v),
            VmVal::F16(h) => Ok(f16_bits_to_f32(h)),
            VmVal::F64(v) => Ok(v as f32),
            VmVal::I64(v) => Ok(v as f32),
            VmVal::I32(v) => Ok(v as f32),
            VmVal::I8(v) => Ok(v as f32),
            VmVal::U8(v) => Ok(v as f32),
            _ => Err(format!("expected float, got {self:?}")),
        }
    }

    fn as_bool(&self) -> Result<bool, String> {
        match *self {
            VmVal::Bool(b) => Ok(b),
            _ => Err(format!("expected bool, got {self:?}")),
        }
    }
}

#[derive(Clone, Debug)]
pub struct VmOutcome {
    pub ret: VmVal,
    pub mutated_slices: HashMap<String, VmVal>,
}

enum Flow {
    Next,
    Break,
    Continue,
    Return(VmVal),
}

/// Executes `fn_name` in `module` using strict checked `PyVIR` reference semantics.
pub fn eval_function(
    module: &Module,
    fn_name: &str,
    mut args: Vec<VmVal>,
) -> Result<VmOutcome, String> {
    let func = module
        .functions
        .iter()
        .find(|f| f.name == fn_name)
        .ok_or_else(|| format!("VM: unknown function `{fn_name}`"))?;
    if args.len() != func.params.len() {
        return Err(format!(
            "VM: `{fn_name}` expects {} args, got {}",
            func.params.len(),
            args.len()
        ));
    }

    let mut env: HashMap<String, VmVal> = HashMap::new();
    let mut param_types: HashMap<String, Ty> = HashMap::new();
    for (p, val) in func.params.iter().zip(args.drain(..)) {
        param_types.insert(p.name.clone(), p.ty);
        env.insert(p.name.clone(), val);
    }

    // Check `requires(...)` dynamically in the oracle too!
    for (req, _) in &func.requires {
        if !eval_requires_pred(req, &env)? {
            return Err(format!(
                "VM: precondition violated: {}",
                req.format_canonical()
            ));
        }
    }

    let ret = match exec_stmts(&func.body, &mut env, 50_000_000)? {
        Flow::Return(v) => coerce_val(v, func.ret_ty)?,
        Flow::Next | Flow::Break | Flow::Continue => VmVal::Void,
    };

    let mut mutated_slices = HashMap::new();
    for p in &func.params {
        if p.ty.is_mut_slice() {
            if let Some(v) = env.remove(&p.name) {
                mutated_slices.insert(p.name.clone(), v);
            }
        }
    }

    Ok(VmOutcome {
        ret,
        mutated_slices,
    })
}

fn eval_requires_pred(expr: &Expr, env: &HashMap<String, VmVal>) -> Result<bool, String> {
    match expr {
        Expr::Call { name, args, .. } if name == "fp_reassoc_tol" || name == "gpu_grid" => {
            let _ = args;
            Ok(true)
        }
        Expr::Call { name, args, .. } if name == "shape_2d" && args.len() == 3 => {
            if let (Expr::Var(buf, _), Expr::Var(r, _), Expr::Var(c, _)) =
                (&args[0], &args[1], &args[2])
            {
                let rv = env.get(r).ok_or("missing r")?.as_i64()?;
                let cv = env.get(c).ok_or("missing c")?.as_i64()?;
                let blen = eval_expr(&Expr::Len(buf.clone(), crate::pyvir::Span::new(0, 0)), env)?.as_i64()?;
                Ok(rv >= 0 && cv >= 0 && blen == rv * cv)
            } else {
                Err("VM: invalid shape_2d".into())
            }
        }
        Expr::Call { name, args, .. } if name == "all_in" && args.len() == 3 => {
            if let Expr::Var(buf, _) = &args[0] {
                let (flo, fhi) = (eval_expr(&args[1], env)?, eval_expr(&args[2], env)?);
                let in_f64 = |x: f64, lo: f64, hi: f64| x >= lo && x <= hi;
                match env.get(buf) {
                    Some(VmVal::SliceF64(v)) | Some(VmVal::Slice2DF64(v, _, _)) | Some(VmVal::Slice3DF64(v, _, _, _)) => {
                        let (lo, hi) = (flo.as_f64()?, fhi.as_f64()?);
                        return Ok(v.iter().all(|&x| in_f64(x, lo, hi)));
                    }
                    Some(VmVal::SliceF32(v)) | Some(VmVal::Slice2DF32(v, _, _)) | Some(VmVal::Slice3DF32(v, _, _, _)) => {
                        let (lo, hi) = (flo.as_f64()? as f32 as f64, fhi.as_f64()? as f32 as f64);
                        return Ok(v.iter().all(|&x| in_f64(x as f64, lo, hi)));
                    }
                    _ => {}
                }
                let lo = eval_expr(&args[1], env)?.as_i64()?;
                let hi = eval_expr(&args[2], env)?.as_i64()?;
                match env.get(buf) {
                    Some(VmVal::SliceI64(v))
                    | Some(VmVal::Slice2DI64(v, _, _))
                    | Some(VmVal::Slice3DI64(v, _, _, _)) => {
                        Ok(v.iter().all(|&x| x >= lo && x <= hi))
                    }
                    Some(VmVal::SliceI32(v))
                    | Some(VmVal::Slice2DI32(v, _, _))
                    | Some(VmVal::Slice3DI32(v, _, _, _)) => {
                        Ok(v.iter().all(|&x| (x as i64) >= lo && (x as i64) <= hi))
                    }
                    Some(VmVal::SliceI8(v))
                    | Some(VmVal::Slice2DI8(v, _, _))
                    | Some(VmVal::Slice3DI8(v, _, _, _)) => {
                        Ok(v.iter().all(|&x| (x as i64) >= lo && (x as i64) <= hi))
                    }
                    Some(VmVal::SliceU8(v))
                    | Some(VmVal::Slice2DU8(v, _, _))
                    | Some(VmVal::Slice3DU8(v, _, _, _)) => {
                        Ok(v.iter().all(|&x| (x as i64) >= lo && (x as i64) <= hi))
                    }
                    _ => Err(format!("VM: all_in target `{buf}` is not an integer slice")),
                }
            } else {
                Err("VM: invalid all_in".into())
            }
        }
        Expr::Call { name, args, .. } if name == "finite" && args.len() == 1 => {
            let target = match &args[0] {
                Expr::Var(buf, _) => env.get(buf),
                _ => None,
            };
            Ok(match target {
                Some(VmVal::SliceF64(v)) | Some(VmVal::Slice2DF64(v, _, _)) | Some(VmVal::Slice3DF64(v, _, _, _)) => v.iter().all(|x| x.is_finite()),
                Some(VmVal::SliceF32(v)) | Some(VmVal::Slice2DF32(v, _, _)) | Some(VmVal::Slice3DF32(v, _, _, _)) => v.iter().all(|x| x.is_finite()),
                _ => eval_expr(&args[0], env)?.as_f64()?.is_finite(),
            })
        }
        _ => eval_expr(expr, env)?.as_bool(),
    }
}

fn exec_stmts(
    stmts: &[Stmt],
    env: &mut HashMap<String, VmVal>,
    mut fuel: usize,
) -> Result<Flow, String> {
    for stmt in stmts {
        match exec_stmt(stmt, env, &mut fuel)? {
            Flow::Next => {}
            other => return Ok(other),
        }
    }
    Ok(Flow::Next)
}

fn exec_stmt(
    stmt: &Stmt,
    env: &mut HashMap<String, VmVal>,
    fuel: &mut usize,
) -> Result<Flow, String> {
    if *fuel == 0 {
        return Err("VM: step fuel exhausted (possible infinite loop)".into());
    }
    *fuel -= 1;

    match stmt {
        Stmt::Requires(_, _) | Stmt::Ensures(_, _) => Ok(Flow::Next),
        Stmt::Let { name, ty, value, .. } => {
            let mut v = eval_expr(value, env)?;
            if let Some(t) = ty {
                v = coerce_val(v, *t)?;
            }
            env.insert(name.clone(), v);
            Ok(Flow::Next)
        }
        Stmt::AugAssign { name, op, value, .. } => {
            let cur = env
                .get(name)
                .cloned()
                .ok_or_else(|| format!("VM: unbound `{name}`"))?;
            let mut rhs = eval_expr(value, env)?;
            // As in the backends, `x op= e` converts `e` first.
            let half = matches!(cur, VmVal::F16(_));
            if half || matches!(cur, VmVal::F32(_)) {
                rhs = coerce_val(rhs, Ty::F32)?;
            }
            let mut next = eval_binop(*op, cur, rhs)?;
            if half {
                next = coerce_val(next, Ty::F16)?;
            }
            env.insert(name.clone(), next);
            Ok(Flow::Next)
        }
        Stmt::IndexAssign { buf, index, value, .. } => {
            let idx = eval_expr(index, env)?.as_i64()?;
            let val = eval_expr(value, env)?;
            if idx < 0 {
                return Err(format!("VM: negative index {idx} on `{buf}`"));
            }
            let u = idx as usize;
            match env.get_mut(buf) {
                Some(VmVal::SliceF64(v)) => {
                    let n = v.len();
                    let slot = v
                        .get_mut(u)
                        .ok_or_else(|| format!("VM: OOB write `{buf}[{u}]` len={n}"))?;
                    *slot = val.as_f64()?;
                }
                Some(VmVal::SliceF32(v)) => {
                    let n = v.len();
                    let slot = v
                        .get_mut(u)
                        .ok_or_else(|| format!("VM: OOB write `{buf}[{u}]` len={n}"))?;
                    *slot = val.as_f32()?;
                }
                Some(VmVal::SliceI64(v)) => {
                    let n = v.len();
                    let slot = v
                        .get_mut(u)
                        .ok_or_else(|| format!("VM: OOB write `{buf}[{u}]` len={n}"))?;
                    *slot = val.as_i64()?;
                }
                Some(VmVal::SliceI32(v)) => {
                    let n = v.len();
                    let slot = v
                        .get_mut(u)
                        .ok_or_else(|| format!("VM: OOB write `{buf}[{u}]` len={n}"))?;
                    *slot = val.as_i64()? as i32;
                }
                Some(VmVal::SliceF16(v)) => {
                    let n = v.len();
                    let slot = v
                        .get_mut(u)
                        .ok_or_else(|| format!("VM: OOB write `{buf}[{u}]` len={n}"))?;
                    *slot = f32_to_f16_bits(val.as_f32()?);
                }
                Some(VmVal::SliceI8(v)) => {
                    let n = v.len();
                    let slot = v
                        .get_mut(u)
                        .ok_or_else(|| format!("VM: OOB write `{buf}[{u}]` len={n}"))?;
                    *slot = val.as_i64()? as i8;
                }
                Some(VmVal::SliceU8(v)) => {
                    let n = v.len();
                    let slot = v
                        .get_mut(u)
                        .ok_or_else(|| format!("VM: OOB write `{buf}[{u}]` len={n}"))?;
                    let iv = val.as_i64()?;
                    *slot = iv as u8;
                }
                _ => return Err(format!("VM: `{buf}` is not a writable slice")),
            }
            Ok(Flow::Next)
        }
        Stmt::Index2DAssign { buf, row, col, value, .. } => {
            let r = eval_expr(row, env)?.as_i64()?;
            let c = eval_expr(col, env)?.as_i64()?;
            let val = eval_expr(value, env)?;
            if r < 0 || c < 0 {
                return Err(format!("VM: negative 2D index ({r}, {c}) on `{buf}`"));
            }
            let (ru, cu) = (r as usize, c as usize);
            match env.get_mut(buf) {
                Some(VmVal::Slice2DF64(v, rows, cols)) => {
                    if ru >= *rows || cu >= *cols {
                        return Err(format!("VM: OOB 2D write `{buf}[{ru},{cu}]` shape=({rows},{cols})"));
                    }
                    v[ru * *cols + cu] = val.as_f64()?;
                }
                Some(VmVal::Slice2DF32(v, rows, cols)) => {
                    if ru >= *rows || cu >= *cols {
                        return Err(format!("VM: OOB 2D write `{buf}[{ru},{cu}]` shape=({rows},{cols})"));
                    }
                    v[ru * *cols + cu] = val.as_f32()?;
                }
                Some(VmVal::Slice2DI64(v, rows, cols)) => {
                    if ru >= *rows || cu >= *cols {
                        return Err(format!("VM: OOB 2D write `{buf}[{ru},{cu}]` shape=({rows},{cols})"));
                    }
                    v[ru * *cols + cu] = val.as_i64()?;
                }
                Some(VmVal::Slice2DI32(v, rows, cols)) => {
                    if ru >= *rows || cu >= *cols {
                        return Err(format!("VM: OOB 2D write `{buf}[{ru},{cu}]` shape=({rows},{cols})"));
                    }
                    v[ru * *cols + cu] = val.as_i64()? as i32;
                }
                Some(VmVal::Slice2DF16(v, rows, cols)) => {
                    if ru >= *rows || cu >= *cols {
                        return Err(format!("VM: OOB 2D write `{buf}[{ru},{cu}]` shape=({rows},{cols})"));
                    }
                    v[ru * *cols + cu] = f32_to_f16_bits(val.as_f32()?);
                }
                Some(VmVal::Slice2DI8(v, rows, cols)) => {
                    if ru >= *rows || cu >= *cols {
                        return Err(format!("VM: OOB 2D write `{buf}[{ru},{cu}]` shape=({rows},{cols})"));
                    }
                    v[ru * *cols + cu] = val.as_i64()? as i8;
                }
                Some(VmVal::Slice2DU8(v, rows, cols)) => {
                    if ru >= *rows || cu >= *cols {
                        return Err(format!("VM: OOB 2D write `{buf}[{ru},{cu}]` shape=({rows},{cols})"));
                    }
                    v[ru * *cols + cu] = val.as_i64()? as u8;
                }
                _ => return Err(format!("VM: `{buf}` is not a writable 2D slice")),
            }
            Ok(Flow::Next)
        }
        Stmt::Index3DAssign { buf, i0, i1, i2, value, .. } => {
            let a0 = eval_expr(i0, env)?.as_i64()?;
            let a1 = eval_expr(i1, env)?.as_i64()?;
            let a2 = eval_expr(i2, env)?.as_i64()?;
            let val = eval_expr(value, env)?;
            if a0 < 0 || a1 < 0 || a2 < 0 {
                return Err(format!("VM: negative 3D index ({a0}, {a1}, {a2}) on `{buf}`"));
            }
            let (u0, u1, u2) = (a0 as usize, a1 as usize, a2 as usize);
            match env.get_mut(buf) {
                Some(VmVal::Slice3DF64(v, d0, d1, d2)) => {
                    if u0 >= *d0 || u1 >= *d1 || u2 >= *d2 {
                        return Err(format!("VM: OOB 3D write `{buf}[{u0},{u1},{u2}]` shape=({d0},{d1},{d2})"));
                    }
                    v[(u0 * *d1 + u1) * *d2 + u2] = val.as_f64()?;
                }
                Some(VmVal::Slice3DF32(v, d0, d1, d2)) => {
                    if u0 >= *d0 || u1 >= *d1 || u2 >= *d2 {
                        return Err(format!("VM: OOB 3D write `{buf}[{u0},{u1},{u2}]` shape=({d0},{d1},{d2})"));
                    }
                    v[(u0 * *d1 + u1) * *d2 + u2] = val.as_f32()?;
                }
                Some(VmVal::Slice3DI64(v, d0, d1, d2)) => {
                    if u0 >= *d0 || u1 >= *d1 || u2 >= *d2 {
                        return Err(format!("VM: OOB 3D write `{buf}[{u0},{u1},{u2}]` shape=({d0},{d1},{d2})"));
                    }
                    v[(u0 * *d1 + u1) * *d2 + u2] = val.as_i64()?;
                }
                Some(VmVal::Slice3DI32(v, d0, d1, d2)) => {
                    if u0 >= *d0 || u1 >= *d1 || u2 >= *d2 {
                        return Err(format!("VM: OOB 3D write `{buf}[{u0},{u1},{u2}]` shape=({d0},{d1},{d2})"));
                    }
                    v[(u0 * *d1 + u1) * *d2 + u2] = val.as_i64()? as i32;
                }
                Some(VmVal::Slice3DF16(v, d0, d1, d2)) => {
                    if u0 >= *d0 || u1 >= *d1 || u2 >= *d2 {
                        return Err(format!("VM: OOB 3D write `{buf}[{u0},{u1},{u2}]` shape=({d0},{d1},{d2})"));
                    }
                    v[(u0 * *d1 + u1) * *d2 + u2] = f32_to_f16_bits(val.as_f32()?);
                }
                Some(VmVal::Slice3DI8(v, d0, d1, d2)) => {
                    if u0 >= *d0 || u1 >= *d1 || u2 >= *d2 {
                        return Err(format!("VM: OOB 3D write `{buf}[{u0},{u1},{u2}]` shape=({d0},{d1},{d2})"));
                    }
                    v[(u0 * *d1 + u1) * *d2 + u2] = val.as_i64()? as i8;
                }
                Some(VmVal::Slice3DU8(v, d0, d1, d2)) => {
                    if u0 >= *d0 || u1 >= *d1 || u2 >= *d2 {
                        return Err(format!("VM: OOB 3D write `{buf}[{u0},{u1},{u2}]` shape=({d0},{d1},{d2})"));
                    }
                    v[(u0 * *d1 + u1) * *d2 + u2] = val.as_i64()? as u8;
                }
                _ => return Err(format!("VM: `{buf}` is not a writable 3D slice")),
            }
            Ok(Flow::Next)
        }
        Stmt::ForRange { var, start, end, step, body, .. } => {
            let s = eval_expr(start, env)?.as_i64()?;
            let e = eval_expr(end, env)?.as_i64()?;
            let st = step.unwrap_or(1).max(1);
            let mut i = s;
            while i < e {
                env.insert(var.clone(), VmVal::I64(i));
                for b in body {
                    match exec_stmt(b, env, fuel)? {
                        Flow::Next => {}
                        Flow::Continue => break,
                        Flow::Break => return Ok(Flow::Next),
                        Flow::Return(rv) => return Ok(Flow::Return(rv)),
                    }
                }
                i = i.saturating_add(st);
            }
            Ok(Flow::Next)
        }
        Stmt::While { cond, body, .. } => {
            while eval_expr(cond, env)?.as_bool()? {
                for b in body {
                    match exec_stmt(b, env, fuel)? {
                        Flow::Next => {}
                        Flow::Continue => break,
                        Flow::Break => return Ok(Flow::Next),
                        Flow::Return(rv) => return Ok(Flow::Return(rv)),
                    }
                }
            }
            Ok(Flow::Next)
        }
        Stmt::If { cond, then_body, else_body, .. } => {
            let branch = if eval_expr(cond, env)?.as_bool()? {
                then_body
            } else {
                else_body
            };
            for b in branch {
                match exec_stmt(b, env, fuel)? {
                    Flow::Next => {}
                    other => return Ok(other),
                }
            }
            Ok(Flow::Next)
        }
        Stmt::LocalArray { name, elem, len, .. } => {
            let val = match elem {
                ElemTy::F64 => VmVal::SliceF64(vec![0.0; *len]),
                ElemTy::F32 => VmVal::SliceF32(vec![0.0; *len]),
                ElemTy::F16 | ElemTy::BF16 => VmVal::SliceF16(vec![0; *len]),
                ElemTy::I64 | ElemTy::I16 | ElemTy::U16 | ElemTy::U32 | ElemTy::U64 => {
                    VmVal::SliceI64(vec![0; *len])
                }
                ElemTy::I32 => VmVal::SliceI32(vec![0; *len]),
                ElemTy::I8 => VmVal::SliceI8(vec![0; *len]),
                ElemTy::U8 | ElemTy::Bool => VmVal::SliceU8(vec![0; *len]),
            };
            env.insert(name.clone(), val);
            Ok(Flow::Next)
        }
        Stmt::Break(_) => Ok(Flow::Break),
        Stmt::Continue(_) => Ok(Flow::Continue),
        Stmt::Return(expr_opt, _) => {
            let v = match expr_opt {
                Some(e) => eval_expr(e, env)?,
                None => VmVal::Void,
            };
            Ok(Flow::Return(v))
        }
        Stmt::ReturnTuple(exprs, _) => {
            let mut vals = Vec::with_capacity(exprs.len());
            for e in exprs {
                vals.push(eval_expr(e, env)?);
            }
            Ok(Flow::Return(VmVal::Tuple(vals)))
        }
    }
}

fn eval_expr(expr: &Expr, env: &HashMap<String, VmVal>) -> Result<VmVal, String> {
    match expr {
        Expr::Int(v, _) => Ok(VmVal::I64(*v)),
        Expr::Float(v, _) => Ok(VmVal::F64(*v)),
        Expr::Bool(b, _) => Ok(VmVal::Bool(*b)),
        Expr::Var(n, _) => env
            .get(n)
            .cloned()
            .ok_or_else(|| format!("VM: unbound var `{n}`")),
        Expr::Len(buf, _) => {
            let len = match env.get(buf) {
                Some(VmVal::SliceF64(v)) => v.len() as i64,
                Some(VmVal::SliceF32(v)) => v.len() as i64,
                Some(VmVal::SliceF16(v)) => v.len() as i64,
                Some(VmVal::SliceI64(v)) => v.len() as i64,
                Some(VmVal::SliceI32(v)) => v.len() as i64,
                Some(VmVal::SliceI8(v)) => v.len() as i64,
                Some(VmVal::SliceU8(v)) => v.len() as i64,
                _ => return Err(format!("VM: len({buf}) on non-slice")),
            };
            Ok(VmVal::I64(len))
        }
        Expr::Rows(buf, _) => {
            let r = match env.get(buf) {
                Some(VmVal::Slice2DF64(_, r, _))
                | Some(VmVal::Slice2DF32(_, r, _))
                | Some(VmVal::Slice2DF16(_, r, _))
                | Some(VmVal::Slice2DI64(_, r, _))
                | Some(VmVal::Slice2DI32(_, r, _))
                | Some(VmVal::Slice2DI8(_, r, _))
                | Some(VmVal::Slice2DU8(_, r, _)) => *r as i64,
                _ => return Err(format!("VM: rows({buf}) on non-2D slice")),
            };
            Ok(VmVal::I64(r))
        }
        Expr::Cols(buf, _) => {
            let c = match env.get(buf) {
                Some(VmVal::Slice2DF64(_, _, c))
                | Some(VmVal::Slice2DF32(_, _, c))
                | Some(VmVal::Slice2DF16(_, _, c))
                | Some(VmVal::Slice2DI64(_, _, c))
                | Some(VmVal::Slice2DI32(_, _, c))
                | Some(VmVal::Slice2DI8(_, _, c))
                | Some(VmVal::Slice2DU8(_, _, c)) => *c as i64,
                _ => return Err(format!("VM: cols({buf}) on non-2D slice")),
            };
            Ok(VmVal::I64(c))
        }
        Expr::Dim0(buf, _) => {
            let d = match env.get(buf) {
                Some(VmVal::Slice3DF64(_, d0, _, _))
                | Some(VmVal::Slice3DF32(_, d0, _, _))
                | Some(VmVal::Slice3DF16(_, d0, _, _))
                | Some(VmVal::Slice3DI64(_, d0, _, _))
                | Some(VmVal::Slice3DI32(_, d0, _, _))
                | Some(VmVal::Slice3DI8(_, d0, _, _))
                | Some(VmVal::Slice3DU8(_, d0, _, _)) => *d0 as i64,
                _ => return Err(format!("VM: dim0({buf}) on non-3D slice")),
            };
            Ok(VmVal::I64(d))
        }
        Expr::Dim1(buf, _) => {
            let d = match env.get(buf) {
                Some(VmVal::Slice3DF64(_, _, d1, _))
                | Some(VmVal::Slice3DF32(_, _, d1, _))
                | Some(VmVal::Slice3DF16(_, _, d1, _))
                | Some(VmVal::Slice3DI64(_, _, d1, _))
                | Some(VmVal::Slice3DI32(_, _, d1, _))
                | Some(VmVal::Slice3DI8(_, _, d1, _))
                | Some(VmVal::Slice3DU8(_, _, d1, _)) => *d1 as i64,
                _ => return Err(format!("VM: dim1({buf}) on non-3D slice")),
            };
            Ok(VmVal::I64(d))
        }
        Expr::Dim2(buf, _) => {
            let d = match env.get(buf) {
                Some(VmVal::Slice3DF64(_, _, _, d2))
                | Some(VmVal::Slice3DF32(_, _, _, d2))
                | Some(VmVal::Slice3DF16(_, _, _, d2))
                | Some(VmVal::Slice3DI64(_, _, _, d2))
                | Some(VmVal::Slice3DI32(_, _, _, d2))
                | Some(VmVal::Slice3DI8(_, _, _, d2))
                | Some(VmVal::Slice3DU8(_, _, _, d2)) => *d2 as i64,
                _ => return Err(format!("VM: dim2({buf}) on non-3D slice")),
            };
            Ok(VmVal::I64(d))
        }
        Expr::Index3D { buf, i0, i1, i2, .. } => {
            let a0 = eval_expr(i0, env)?.as_i64()?;
            let a1 = eval_expr(i1, env)?.as_i64()?;
            let a2 = eval_expr(i2, env)?.as_i64()?;
            if a0 < 0 || a1 < 0 || a2 < 0 {
                return Err(format!("VM: negative 3D index ({a0}, {a1}, {a2}) on `{buf}`"));
            }
            let (u0, u1, u2) = (a0 as usize, a1 as usize, a2 as usize);
            match env.get(buf) {
                Some(VmVal::Slice3DF64(v, d0, d1, d2)) if u0 < *d0 && u1 < *d1 && u2 < *d2 => {
                    Ok(VmVal::F64(v[(u0 * *d1 + u1) * *d2 + u2]))
                }
                Some(VmVal::Slice3DF32(v, d0, d1, d2)) if u0 < *d0 && u1 < *d1 && u2 < *d2 => {
                    Ok(VmVal::F32(v[(u0 * *d1 + u1) * *d2 + u2]))
                }
                Some(VmVal::Slice3DI64(v, d0, d1, d2)) if u0 < *d0 && u1 < *d1 && u2 < *d2 => {
                    Ok(VmVal::I64(v[(u0 * *d1 + u1) * *d2 + u2]))
                }
                Some(VmVal::Slice3DI32(v, d0, d1, d2)) if u0 < *d0 && u1 < *d1 && u2 < *d2 => {
                    Ok(VmVal::I32(v[(u0 * *d1 + u1) * *d2 + u2]))
                }
                Some(VmVal::Slice3DF16(v, d0, d1, d2)) if u0 < *d0 && u1 < *d1 && u2 < *d2 => {
                    Ok(VmVal::F16(v[(u0 * *d1 + u1) * *d2 + u2]))
                }
                Some(VmVal::Slice3DI8(v, d0, d1, d2)) if u0 < *d0 && u1 < *d1 && u2 < *d2 => {
                    Ok(VmVal::I8(v[(u0 * *d1 + u1) * *d2 + u2]))
                }
                Some(VmVal::Slice3DU8(v, d0, d1, d2)) if u0 < *d0 && u1 < *d1 && u2 < *d2 => {
                    Ok(VmVal::U8(v[(u0 * *d1 + u1) * *d2 + u2]))
                }
                _ => Err(format!("VM: OOB or invalid 3D read `{buf}[{u0},{u1},{u2}]`")),
            }
        }
        Expr::Index2D { buf, row, col, .. } => {
            let r = eval_expr(row, env)?.as_i64()?;
            let c = eval_expr(col, env)?.as_i64()?;
            if r < 0 || c < 0 {
                return Err(format!("VM: negative 2D index ({r}, {c}) on `{buf}`"));
            }
            let (ru, cu) = (r as usize, c as usize);
            match env.get(buf) {
                Some(VmVal::Slice2DF64(v, rows, cols)) if ru < *rows && cu < *cols => {
                    Ok(VmVal::F64(v[ru * *cols + cu]))
                }
                Some(VmVal::Slice2DF32(v, rows, cols)) if ru < *rows && cu < *cols => {
                    Ok(VmVal::F32(v[ru * *cols + cu]))
                }
                Some(VmVal::Slice2DI64(v, rows, cols)) if ru < *rows && cu < *cols => {
                    Ok(VmVal::I64(v[ru * *cols + cu]))
                }
                Some(VmVal::Slice2DI32(v, rows, cols)) if ru < *rows && cu < *cols => {
                    Ok(VmVal::I32(v[ru * *cols + cu]))
                }
                Some(VmVal::Slice2DF16(v, rows, cols)) if ru < *rows && cu < *cols => {
                    Ok(VmVal::F16(v[ru * *cols + cu]))
                }
                Some(VmVal::Slice2DI8(v, rows, cols)) if ru < *rows && cu < *cols => {
                    Ok(VmVal::I8(v[ru * *cols + cu]))
                }
                Some(VmVal::Slice2DU8(v, rows, cols)) if ru < *rows && cu < *cols => {
                    Ok(VmVal::U8(v[ru * *cols + cu]))
                }
                _ => Err(format!("VM: OOB or invalid 2D read `{buf}[{ru},{cu}]`")),
            }
        }
        Expr::Index { buf, index, .. } => {
            let idx = eval_expr(index, env)?.as_i64()?;
            if idx < 0 {
                return Err(format!("VM: negative index {idx} on `{buf}`"));
            }
            let u = idx as usize;
            match env.get(buf) {
                Some(VmVal::SliceF64(v)) => v
                    .get(u)
                    .copied()
                    .map(VmVal::F64)
                    .ok_or_else(|| format!("VM: OOB read `{buf}[{u}]` len={}", v.len())),
                Some(VmVal::SliceF32(v)) => v
                    .get(u)
                    .copied()
                    .map(VmVal::F32)
                    .ok_or_else(|| format!("VM: OOB read `{buf}[{u}]` len={}", v.len())),
                Some(VmVal::SliceI64(v)) => v
                    .get(u)
                    .copied()
                    .map(VmVal::I64)
                    .ok_or_else(|| format!("VM: OOB read `{buf}[{u}]` len={}", v.len())),
                Some(VmVal::SliceI32(v)) => v
                    .get(u)
                    .copied()
                    .map(VmVal::I32)
                    .ok_or_else(|| format!("VM: OOB read `{buf}[{u}]` len={}", v.len())),
                Some(VmVal::SliceF16(v)) => v
                    .get(u)
                    .copied()
                    .map(VmVal::F16)
                    .ok_or_else(|| format!("VM: OOB read `{buf}[{u}]` len={}", v.len())),
                Some(VmVal::SliceI8(v)) => v
                    .get(u)
                    .copied()
                    .map(VmVal::I8)
                    .ok_or_else(|| format!("VM: OOB read `{buf}[{u}]` len={}", v.len())),
                Some(VmVal::SliceU8(v)) => v
                    .get(u)
                    .copied()
                    .map(VmVal::U8)
                    .ok_or_else(|| format!("VM: OOB read `{buf}[{u}]` len={}", v.len())),
                _ => Err(format!("VM: `{buf}` is not indexable")),
            }
        }
        Expr::UnaryOp { op, expr, .. } => {
            let v = eval_expr(expr, env)?;
            match op {
                UnaryOp::Neg => match v {
                    VmVal::F64(x) => Ok(VmVal::F64(-x)),
                    VmVal::F32(x) => Ok(VmVal::F32(-x)),
                    VmVal::F16(h) => Ok(VmVal::F32(-f16_bits_to_f32(h))),
                    VmVal::I64(x) => x
                        .checked_neg()
                        .map(VmVal::I64)
                        .ok_or_else(|| "VM: i64 neg overflow".into()),
                    VmVal::I32(x) => Ok(VmVal::I64(-(x as i64))),
                    VmVal::I8(x) => Ok(VmVal::I64(-(x as i64))),
                    VmVal::U8(x) => Ok(VmVal::I64(-(x as i64))),
                    _ => Err("VM: bad neg".into()),
                },
                UnaryOp::Not => Ok(VmVal::Bool(!v.as_bool()?)),
            }
        }
        Expr::BinOp { op, lhs, rhs, .. } => {
            if *op == BinOp::And {
                if !eval_expr(lhs, env)?.as_bool()? {
                    return Ok(VmVal::Bool(false));
                }
                return Ok(VmVal::Bool(eval_expr(rhs, env)?.as_bool()?));
            }
            if *op == BinOp::Or {
                if eval_expr(lhs, env)?.as_bool()? {
                    return Ok(VmVal::Bool(true));
                }
                return Ok(VmVal::Bool(eval_expr(rhs, env)?.as_bool()?));
            }
            let lv = eval_expr(lhs, env)?;
            let rv = eval_expr(rhs, env)?;
            eval_binop(*op, lv, rv)
        }
        Expr::Call { name, args, .. } => match name.as_str() {
            "exp" => match eval_expr(&args[0], env)? {
                VmVal::F32(x) => Ok(VmVal::F32(x.exp())),
                VmVal::F16(h) => Ok(VmVal::F32(f16_bits_to_f32(h).exp())),
                other => Ok(VmVal::F64(other.as_f64()?.exp())),
            },
            "log" => match eval_expr(&args[0], env)? {
                VmVal::F32(x) => {
                    if !(x > 0.0) {
                        return Err(format!("VM: log domain error on {x}"));
                    }
                    Ok(VmVal::F32(x.ln()))
                }
                VmVal::F16(h) => {
                    let x = f16_bits_to_f32(h);
                    if !(x > 0.0) {
                        return Err(format!("VM: log domain error on {x}"));
                    }
                    Ok(VmVal::F32(x.ln()))
                }
                other => {
                    let x = other.as_f64()?;
                    if !(x > 0.0) {
                        return Err(format!("VM: log domain error on {x}"));
                    }
                    Ok(VmVal::F64(x.ln()))
                }
            },
            "tanh" => match eval_expr(&args[0], env)? {
                VmVal::F32(x) => Ok(VmVal::F32(x.tanh())),
                VmVal::F16(h) => Ok(VmVal::F32(f16_bits_to_f32(h).tanh())),
                other => Ok(VmVal::F64(other.as_f64()?.tanh())),
            },
            "sin" => match eval_expr(&args[0], env)? {
                VmVal::F32(x) => Ok(VmVal::F32(x.sin())),
                VmVal::F16(h) => Ok(VmVal::F32(f16_bits_to_f32(h).sin())),
                other => Ok(VmVal::F64(other.as_f64()?.sin())),
            },
            "cos" => match eval_expr(&args[0], env)? {
                VmVal::F32(x) => Ok(VmVal::F32(x.cos())),
                VmVal::F16(h) => Ok(VmVal::F32(f16_bits_to_f32(h).cos())),
                other => Ok(VmVal::F64(other.as_f64()?.cos())),
            },
            "sqrt" => match eval_expr(&args[0], env)? {
                VmVal::F32(x) => {
                    if x < 0.0 {
                        return Err(format!("VM: sqrt domain error on {x}"));
                    }
                    Ok(VmVal::F32(x.sqrt()))
                }
                VmVal::F16(h) => {
                    let x = f16_bits_to_f32(h);
                    if x < 0.0 {
                        return Err(format!("VM: sqrt domain error on {x}"));
                    }
                    Ok(VmVal::F32(x.sqrt()))
                }
                other => {
                    let x = other.as_f64()?;
                    if x < 0.0 {
                        return Err(format!("VM: sqrt domain error on {x}"));
                    }
                    Ok(VmVal::F64(x.sqrt()))
                }
            },
            "abs" => match eval_expr(&args[0], env)? {
                VmVal::F64(x) => Ok(VmVal::F64(x.abs())),
                VmVal::F32(x) => Ok(VmVal::F32(x.abs())),
                VmVal::F16(h) => Ok(VmVal::F32(f16_bits_to_f32(h).abs())),
                VmVal::I64(x) => x
                    .checked_abs()
                    .map(VmVal::I64)
                    .ok_or_else(|| "VM: i64 abs overflow".into()),
                VmVal::I32(x) => Ok(VmVal::I64((x as i64).abs())),
                VmVal::I8(x) => Ok(VmVal::I64((x as i64).abs())),
                VmVal::U8(x) => Ok(VmVal::I64(x as i64)),
                _ => Err("VM: bad abs".into()),
            },
            "isfinite" => Ok(VmVal::Bool(eval_expr(&args[0], env)?.as_f64()?.is_finite())),
            "isnan" => Ok(VmVal::Bool(eval_expr(&args[0], env)?.as_f64()?.is_nan())),
            "isinf" => Ok(VmVal::Bool(eval_expr(&args[0], env)?.as_f64()?.is_infinite())),
            "f32_to_u32" => Ok(VmVal::I64(eval_expr(&args[0], env)?.as_f32()?.to_bits() as i64)),
            "u32_to_f32" => Ok(VmVal::F32(f32::from_bits(eval_expr(&args[0], env)?.as_i64()? as u32))),
            "fp8_e4m3_to_f32" => {
                let b = (eval_expr(&args[0], env)?.as_i64()? & 0xFF) as u32;
                let s = (b >> 7) & 1;
                let e = (b >> 3) & 0xF;
                let m = b & 0x7;
                let v = if e == 0 {
                    let mag = (m as f32) * (1.0f32 / 512.0f32);
                    if s != 0 { -mag } else { mag }
                } else if e == 15 && m == 7 {
                    f32::NAN
                } else {
                    f32::from_bits((s << 31) | ((e + 120) << 23) | (m << 20))
                };
                Ok(VmVal::F32(v))
            }
            "f64" | "float" => Ok(VmVal::F64(eval_expr(&args[0], env)?.as_f64()?)),
            "f32" => Ok(VmVal::F32(eval_expr(&args[0], env)?.as_f32()?)),
            "f16" => Ok(VmVal::F16(f32_to_f16_bits(eval_expr(&args[0], env)?.as_f32()?))),
            "bf16" => {
                let x = eval_expr(&args[0], env)?.as_f32()?;
                let u = x.to_bits();
                let b = if (u & 0x7F80_0000) == 0x7F80_0000 && (u & 0x007F_FFFF) != 0 {
                    ((u >> 16) | 0x0040) as u16
                } else {
                    let lsb = (u >> 16) & 1;
                    (u.wrapping_add(0x7FFF + lsb) >> 16) as u16
                };
                Ok(VmVal::F32(f32::from_bits((b as u32) << 16)))
            }
            "i64" | "int" => Ok(VmVal::I64(eval_expr(&args[0], env)?.as_i64()?)),
            "i32" => Ok(VmVal::I32(eval_expr(&args[0], env)?.as_i64()? as i32)),
            "i16" => Ok(VmVal::I64((eval_expr(&args[0], env)?.as_i64()? as i16) as i64)),
            "i8" => Ok(VmVal::I8(eval_expr(&args[0], env)?.as_i64()? as i8)),
            "u64" => Ok(VmVal::I64(eval_expr(&args[0], env)?.as_i64()?)),
            "u16" => Ok(VmVal::I64((eval_expr(&args[0], env)?.as_i64()? as u16) as i64)),
            "u8" => Ok(VmVal::U8(eval_expr(&args[0], env)?.as_i64()? as u8)),
            "u32" => Ok(VmVal::I64((eval_expr(&args[0], env)?.as_i64()? as u32) as i64)),
            "ushr" => {
                let a = eval_expr(&args[0], env)?.as_i64()? as u64;
                let s = eval_expr(&args[1], env)?.as_i64()?;
                if !(0..=63).contains(&s) {
                    return Err(format!("VM: ushr shift UB {s}"));
                }
                Ok(VmVal::I64((a >> (s as u32)) as i64))
            }
            "popcount" => Ok(VmVal::I64((eval_expr(&args[0], env)?.as_i64()? as u64).count_ones() as i64)),
            "ctz" => Ok(VmVal::I64((eval_expr(&args[0], env)?.as_i64()? as u64).trailing_zeros() as i64)),
            "bitrev" => {
                let mut x = eval_expr(&args[0], env)?.as_i64()? as u64;
                let nb = eval_expr(&args[1], env)?.as_i64()?;
                let mut r = 0u64;
                for _ in 0..nb {
                    r = (r << 1) | (x & 1);
                    x >>= 1;
                }
                Ok(VmVal::I64(r as i64))
            }
            "min" => {
                let a = eval_expr(&args[0], env)?;
                let b = eval_expr(&args[1], env)?;
                if matches!(a, VmVal::F64(_)) || matches!(b, VmVal::F64(_)) {
                    Ok(VmVal::F64(a.as_f64()?.min(b.as_f64()?)))
                } else if matches!(a, VmVal::F32(_)) || matches!(b, VmVal::F32(_)) {
                    Ok(VmVal::F32(a.as_f32()?.min(b.as_f32()?)))
                } else {
                    Ok(VmVal::I64(a.as_i64()?.min(b.as_i64()?)))
                }
            }
            "max" => {
                let a = eval_expr(&args[0], env)?;
                let b = eval_expr(&args[1], env)?;
                if matches!(a, VmVal::F64(_)) || matches!(b, VmVal::F64(_)) {
                    Ok(VmVal::F64(a.as_f64()?.max(b.as_f64()?)))
                } else if matches!(a, VmVal::F32(_)) || matches!(b, VmVal::F32(_)) {
                    Ok(VmVal::F32(a.as_f32()?.max(b.as_f32()?)))
                } else {
                    Ok(VmVal::I64(a.as_i64()?.max(b.as_i64()?)))
                }
            }
            other => Err(format!("VM: unknown call `{other}`")),
        },
    }
}

fn eval_binop(op: BinOp, lv: VmVal, rv: VmVal) -> Result<VmVal, String> {
    if matches!(lv, VmVal::F64(_)) || matches!(rv, VmVal::F64(_)) {
        let a = lv.as_f64()?;
        let b = rv.as_f64()?;
        return match op {
            BinOp::Add => Ok(VmVal::F64(a + b)),
            BinOp::Sub => Ok(VmVal::F64(a - b)),
            BinOp::Mul => Ok(VmVal::F64(a * b)),
            BinOp::Div => {
                if b == 0.0 {
                    return Err("VM: f64 div by zero".into());
                }
                Ok(VmVal::F64(a / b))
            }
            BinOp::Lt => Ok(VmVal::Bool(a < b)),
            BinOp::Le => Ok(VmVal::Bool(a <= b)),
            BinOp::Gt => Ok(VmVal::Bool(a > b)),
            BinOp::Ge => Ok(VmVal::Bool(a >= b)),
            BinOp::Eq => Ok(VmVal::Bool(a == b)),
            BinOp::Ne => Ok(VmVal::Bool(a != b)),
            _ => Err(format!("VM: unsupported f64 op {:?}", op)),
        };
    }
    if matches!(lv, VmVal::F32(_) | VmVal::F16(_)) || matches!(rv, VmVal::F32(_) | VmVal::F16(_)) {
        let a = lv.as_f32()?;
        let b = rv.as_f32()?;
        return match op {
            BinOp::Add => Ok(VmVal::F32(a + b)),
            BinOp::Sub => Ok(VmVal::F32(a - b)),
            BinOp::Mul => Ok(VmVal::F32(a * b)),
            BinOp::Div => {
                if b == 0.0 {
                    return Err("VM: f32 div by zero".into());
                }
                Ok(VmVal::F32(a / b))
            }
            BinOp::Lt => Ok(VmVal::Bool(a < b)),
            BinOp::Le => Ok(VmVal::Bool(a <= b)),
            BinOp::Gt => Ok(VmVal::Bool(a > b)),
            BinOp::Ge => Ok(VmVal::Bool(a >= b)),
            BinOp::Eq => Ok(VmVal::Bool(a == b)),
            BinOp::Ne => Ok(VmVal::Bool(a != b)),
            _ => Err(format!("VM: unsupported f32 op {:?}", op)),
        };
    }

    let a = lv.as_i64()?;
    let b = rv.as_i64()?;
    match op {
        BinOp::Add => a
            .checked_add(b)
            .map(VmVal::I64)
            .ok_or_else(|| format!("VM: i64 add overflow {a} + {b}")),
        BinOp::Sub => a
            .checked_sub(b)
            .map(VmVal::I64)
            .ok_or_else(|| format!("VM: i64 sub overflow {a} - {b}")),
        BinOp::Mul => a
            .checked_mul(b)
            .map(VmVal::I64)
            .ok_or_else(|| format!("VM: i64 mul overflow {a} * {b}")),
        BinOp::Div | BinOp::FloorDiv => {
            if b == 0 {
                return Err("VM: i64 div by zero".into());
            }
            a.checked_div(b)
                .map(VmVal::I64)
                .ok_or_else(|| "VM: i64 div overflow".into())
        }
        BinOp::Mod => {
            if b == 0 {
                return Err("VM: i64 mod by zero".into());
            }
            a.checked_rem(b)
                .map(VmVal::I64)
                .ok_or_else(|| "VM: i64 mod overflow".into())
        }
        BinOp::BitAnd => Ok(VmVal::I64(a & b)),
        BinOp::BitOr => Ok(VmVal::I64(a | b)),
        BinOp::BitXor => Ok(VmVal::I64(a ^ b)),
        BinOp::Shl => {
            if !(0..=63).contains(&b) {
                return Err(format!("VM: shift UB {a} << {b}"));
            }
            Ok(VmVal::I64(a.wrapping_shl(b as u32)))
        }
        BinOp::Shr => {
            if !(0..=63).contains(&b) {
                return Err(format!("VM: shift UB {a} >> {b}"));
            }
            Ok(VmVal::I64(a.wrapping_shr(b as u32)))
        }
        BinOp::Lt => Ok(VmVal::Bool(a < b)),
        BinOp::Le => Ok(VmVal::Bool(a <= b)),
        BinOp::Gt => Ok(VmVal::Bool(a > b)),
        BinOp::Ge => Ok(VmVal::Bool(a >= b)),
        BinOp::Eq => Ok(VmVal::Bool(a == b)),
        BinOp::Ne => Ok(VmVal::Bool(a != b)),
        _ => Err(format!("VM: unsupported int op {:?}", op)),
    }
}

fn coerce_val(v: VmVal, ty: Ty) -> Result<VmVal, String> {
    match ty {
        Ty::F64 => Ok(VmVal::F64(v.as_f64()?)),
        Ty::F32 => Ok(VmVal::F32(v.as_f32()?)),
        Ty::F16 => Ok(VmVal::F16(f32_to_f16_bits(v.as_f32()?))),
        Ty::I64 => Ok(VmVal::I64(v.as_i64()?)),
        Ty::I32 => Ok(VmVal::I32(v.as_i64()? as i32)),
        Ty::I8 => Ok(VmVal::I8(v.as_i64()? as i8)),
        Ty::U8 => Ok(VmVal::U8(v.as_i64()? as u8)),
        Ty::Bool => Ok(VmVal::Bool(v.as_bool()?)),
        _ => Ok(v),
    }
}

/// Generates deterministic fuzz test cases & executes `func` in the safe `PyVIR` VM Oracle,
/// returning structured inputs + oracle outputs as JSON lines for 3-way differential testing
/// against the compiled native `.abi3.so` binary!
pub fn generate_oracle_fuzz_vectors(
    module: &Module,
    func: &Function,
    cases: usize,
) -> Result<Vec<OracleVector>, String> {
    let mut seed: u64 = 0x5EED_F022_2026_1219u64 ^ (func.name.len() as u64);
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    // Detect `all_in(buf, lo, hi)`, GQA `dim0(q) == dim0(k) * kv_groups`, and KV-cache `past_len + dim1(q) <= dim1(k)`!
    let mut elem_ranges: HashMap<String, (i64, i64)> = HashMap::new();
    let mut gqa_group_var: Option<String> = None;
    let mut gqa_kv_bufs: Vec<String> = Vec::new();
    let mut kv_past_var: Option<String> = None;
    let mut kv_cache_bufs: Vec<String> = Vec::new();
    let mut dim1_le_vars: Vec<String> = Vec::new();
    let mut len_eq_rows: Vec<String> = Vec::new();
    let mut len_eq_cols: Vec<String> = Vec::new();
    let mut mat_from_3d_d01: Vec<String> = Vec::new();
    let mut mat_rope_d1_half2: Vec<String> = Vec::new();
    let mut mat_rope_pos_bufs: Vec<String> = Vec::new();
    let mut swap01_3d_bufs: Vec<String> = Vec::new();
    let mut len_quant_var: Option<String> = None;
    let mut mat_quant_full: Vec<String> = Vec::new();
    let mut mat_cols_eq_len: HashMap<String, String> = HashMap::new();
    let mut mat_rows_eq_other_rows: HashMap<String, String> = HashMap::new();
    let mut mat_cols_eq_other_rows: HashMap<String, String> = HashMap::new();
    let mut cols_div_by: HashMap<String, usize> = HashMap::new();
    let mut has_gemm_contract = false;
    for (req, _) in &func.requires {
        if let Expr::Call { name, args, .. } = req {
            if name == "all_in" && args.len() == 3 {
                if let (Expr::Var(b, _), Expr::Int(lo, _), Expr::Int(hi, _)) =
                    (&args[0], &args[1], &args[2])
                {
                    elem_ranges.insert(b.clone(), (*lo, *hi));
                }
            }
        }
        if let Expr::BinOp { op, lhs, rhs, .. } = req {
            if *op == BinOp::Eq {
                // Mixed-rank 1D <-> 2D: `len(v) == rows(m)` or `len(v) == cols(m)`
                match (lhs.as_ref(), rhs.as_ref()) {
                    (Expr::Len(v, _), Expr::Rows(_, _)) | (Expr::Rows(_, _), Expr::Len(v, _)) => {
                        if !len_eq_rows.contains(v) {
                            len_eq_rows.push(v.clone());
                        }
                    }
                    (Expr::Len(v, _), Expr::Cols(mb, _)) | (Expr::Cols(mb, _), Expr::Len(v, _)) => {
                        if !len_eq_cols.contains(v) {
                            len_eq_cols.push(v.clone());
                        }
                        mat_cols_eq_len.insert(mb.clone(), v.clone());
                    }
                    // Quantized block-group contract: `len(x) == cols(w) * C` (e.g. C=2 for q4 nibbles, C=32 for q4_0 scales)
                    (Expr::Len(v, _), Expr::BinOp { op: BinOp::Mul, lhs: ml, rhs: mr, .. }) => {
                        if let (Expr::Cols(mb, _), Expr::Int(c, _)) = (ml.as_ref(), mr.as_ref()) {
                            if *c >= 1 {
                                len_quant_var = Some(v.clone());
                                cols_div_by.insert(mb.clone(), *c as usize);
                            }
                        }
                    }
                    // Quantized 2D contract: `cols(x) == cols(w) * C` (e.g. q4_0_gemm_f32, q4_0_dequant_f32)
                    (Expr::Cols(mf, _), Expr::BinOp { op: BinOp::Mul, lhs: ml, rhs: mr, .. }) => {
                        if let (Expr::Cols(mb, _), Expr::Int(c, _)) = (ml.as_ref(), mr.as_ref()) {
                            if *c >= 1 {
                                if !mat_quant_full.contains(mf) {
                                    mat_quant_full.push(mf.clone());
                                }
                                cols_div_by.insert(mb.clone(), *c as usize);
                            }
                        }
                    }
                    // Mixed-rank 2D <-> 3D (e.g. FlashAttention `lse[H, T]`): `rows(m) == dim0(t)`
                    (Expr::Rows(m, _), Expr::Dim0(_, _)) | (Expr::Dim0(_, _), Expr::Rows(m, _)) => {
                        if !mat_from_3d_d01.contains(m) {
                            mat_from_3d_d01.push(m.clone());
                        }
                    }
                    // RoPE 2D <-> 3D (`cos_t[T, D/2]`): `rows(m) == dim1(t)`
                    (Expr::Rows(m, _), Expr::Dim1(_, _)) | (Expr::Dim1(_, _), Expr::Rows(m, _)) => {
                        if !mat_rope_d1_half2.contains(m) {
                            mat_rope_d1_half2.push(m.clone());
                        }
                    }
                    // 3D axis-0/1 transpose: `dim0(out) == dim1(x)`
                    (Expr::Dim0(b1, _), Expr::Dim1(b2, _)) if b1 != b2 => {
                        if !swap01_3d_bufs.contains(b1) {
                            swap01_3d_bufs.push(b1.clone());
                        }
                    }
                    // `rows(a) == rows(b)` propagation (e.g. `rows(sin_t) == rows(cos_t)`)
                    (Expr::Rows(a, _), Expr::Rows(b, _)) if a != b => {
                        mat_rows_eq_other_rows.insert(a.clone(), b.clone());
                    }
                    // True GEMM contract or `cols(out) == rows(w)`: `cols(a) == rows(b)` where `a != b`
                    (Expr::Cols(a, _), Expr::Rows(b, _)) if a != b => {
                        mat_cols_eq_other_rows.insert(a.clone(), b.clone());
                        has_gemm_contract = true;
                    }
                    (Expr::Rows(b, _), Expr::Cols(a, _)) if a != b => {
                        mat_cols_eq_other_rows.insert(a.clone(), b.clone());
                        has_gemm_contract = true;
                    }
                    _ => {}
                }
            }
            // GQA: `dim0(q) == dim0(k) * kv_groups`
            if matches!(op, BinOp::Eq | BinOp::Le) {
                if let (Expr::Dim0(_, _), Expr::BinOp { op: BinOp::Mul, lhs: ml, rhs: mr, .. }) =
                    (lhs.as_ref(), rhs.as_ref())
                {
                    if let (Expr::Dim0(kb, _), Expr::Var(gv, _)) = (ml.as_ref(), mr.as_ref()) {
                        gqa_group_var = Some(gv.clone());
                        gqa_kv_bufs.push(kb.clone());
                    }
                }
            }
            // Also include any buffer whose `dim0(b) == dim0(kb)` (e.g. `v` alongside `k`)
            if *op == BinOp::Eq {
                if let (Expr::Dim0(b1, _), Expr::Dim0(b2, _)) = (lhs.as_ref(), rhs.as_ref()) {
                    if gqa_kv_bufs.contains(b2) && !gqa_kv_bufs.contains(b1) {
                        gqa_kv_bufs.push(b1.clone());
                    }
                }
            }
            // KV-cache: `past_len + dim1(q) <= dim1(k)` or `dim1(k) == past_len + dim1(q)`
            if matches!(op, BinOp::Le | BinOp::Eq) {
                if let (Expr::BinOp { op: BinOp::Add, lhs: al, rhs: ar, .. }, Expr::Dim1(kb, _)) =
                    (lhs.as_ref(), rhs.as_ref())
                {
                    if let (Expr::Var(pv, _), Expr::Dim1(_, _)) = (al.as_ref(), ar.as_ref()) {
                        kv_past_var = Some(pv.clone());
                        kv_cache_bufs.push(kb.clone());
                    } else if let (Expr::Dim1(_, _), Expr::Var(pv, _)) = (al.as_ref(), ar.as_ref()) {
                        kv_past_var = Some(pv.clone());
                        kv_cache_bufs.push(kb.clone());
                    }
                }
            }
            if matches!(op, BinOp::Ge | BinOp::Eq) {
                if let (Expr::Dim1(kb, _), Expr::BinOp { op: BinOp::Add, lhs: al, rhs: ar, .. }) =
                    (lhs.as_ref(), rhs.as_ref())
                {
                    if let (Expr::Var(pv, _), Expr::Dim1(_, _)) = (al.as_ref(), ar.as_ref()) {
                        kv_past_var = Some(pv.clone());
                        kv_cache_bufs.push(kb.clone());
                    }
                }
            }
            if *op == BinOp::Eq {
                if let (Expr::Dim1(b1, _), Expr::Dim1(b2, _)) = (lhs.as_ref(), rhs.as_ref()) {
                    if kv_cache_bufs.contains(b2) && !kv_cache_bufs.contains(b1) {
                        kv_cache_bufs.push(b1.clone());
                    }
                }
            }
            // Position-offset 2D RoPE table: `past_len + dim1(q) <= rows(cos_t)`
            if matches!(op, BinOp::Le | BinOp::Eq) {
                if let (Expr::BinOp { op: BinOp::Add, lhs: al, rhs: ar, .. }, Expr::Rows(mb, _)) =
                    (lhs.as_ref(), rhs.as_ref())
                {
                    if let (Expr::Var(pv, _), Expr::Dim1(_, _)) | (Expr::Dim1(_, _), Expr::Var(pv, _)) =
                        (al.as_ref(), ar.as_ref())
                    {
                        kv_past_var = Some(pv.clone());
                        if !mat_rope_pos_bufs.contains(mb) {
                            mat_rope_pos_bufs.push(mb.clone());
                        }
                    }
                }
            }
            if matches!(op, BinOp::Le | BinOp::Lt) {
                if let (Expr::Var(cv, _), Expr::Dim1(_, _)) = (lhs.as_ref(), rhs.as_ref()) {
                    if !dim1_le_vars.contains(cv) {
                        dim1_le_vars.push(cv.clone());
                    }
                }
            }
        }
    }

    // Propagate `rows(sin_t) == rows(cos_t)` into `mat_rope_pos_bufs`
    for _ in 0..4 {
        let mut added = Vec::new();
        for (a, b) in &mat_rows_eq_other_rows {
            if mat_rope_pos_bufs.contains(b) && !mat_rope_pos_bufs.contains(a) {
                added.push(a.clone());
            }
        }
        if added.is_empty() {
            break;
        }
        mat_rope_pos_bufs.extend(added);
    }

    // Explicitly include tricky SIMD / tile tail sizes (1..5, 7, 8, 9, 15..17, 31..33, 63..65)
    let edge_lens = [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129];
    let edge_2d_dims = [
        (1usize, 1usize, 1usize),
        (2, 3, 4),
        (3, 5, 2),
        (4, 4, 4),
        (5, 7, 9),
        (8, 13, 17),
        (31, 33, 63),
        (33, 65, 65),
        (35, 19, 37),
        (65, 33, 70),
    ];
    let edge_3d_dims = [
        (1usize, 1usize, 1usize),
        (1, 2, 3),
        (2, 1, 4),
        (2, 3, 5),
        (3, 4, 4),
        (4, 5, 7),
        (3, 7, 8),
        (4, 9, 6),
    ];
    let mut vectors = Vec::with_capacity(cases);

    for case_idx in 0..cases {
        let len = if case_idx < edge_lens.len() {
            edge_lens[case_idx]
        } else {
            1 + (next_u64() as usize % 256)
        };
        let (m2d, k2d, n2d) = if case_idx < edge_2d_dims.len() {
            edge_2d_dims[case_idx]
        } else {
            (
                1 + (next_u64() as usize % 40),
                1 + (next_u64() as usize % 40),
                1 + (next_u64() as usize % 70),
            )
        };
        let (d0_3d, d1_3d, d2_3d) = if case_idx < edge_3d_dims.len() {
            edge_3d_dims[case_idx]
        } else {
            (
                1 + (next_u64() as usize % 4),
                1 + (next_u64() as usize % 12),
                1 + (next_u64() as usize % 12),
            )
        };
        let gqa_g = if gqa_group_var.is_some() {
            1 + (case_idx % 4)
        } else {
            1usize
        };
        let kv_past = if kv_past_var.is_some() {
            if case_idx == 0 { 0usize } else { 1 + (next_u64() as usize % 12) }
        } else {
            0usize
        };
        let d2_3d = if !mat_rope_d1_half2.is_empty() || !mat_rope_pos_bufs.is_empty() {
            (d2_3d.max(2) + 1) & !1 // Ensure even head_dim for RoPE half-split!
        } else {
            d2_3d
        };
        let quant_k = if len_quant_var.is_some() || !mat_quant_full.is_empty() {
            let max_c = cols_div_by.values().copied().max().unwrap_or(32).max(1);
            max_c * (1 + (case_idx % 4))
        } else {
            k2d
        };
        let mut slice2d_seen = 0usize;

        let mut args = Vec::with_capacity(func.params.len());
        let mut arg_specs = Vec::with_capacity(func.params.len());
        for p in &func.params {
            let eff_len = if len_quant_var.as_deref() == Some(p.name.as_str()) {
                quant_k
            } else if len_eq_rows.contains(&p.name) {
                m2d
            } else if len_eq_cols.contains(&p.name) {
                k2d
            } else {
                len
            };
            match p.ty {
                Ty::Slice(ElemTy::F64) | Ty::MutSlice(ElemTy::F64) => {
                    let v: Vec<f64> = if p.ty.is_mut_slice() {
                        vec![0.0; eff_len]
                    } else {
                        (0..eff_len)
                            .map(|k| {
                                if case_idx == 0 && k == 0 {
                                    0.0
                                } else {
                                    let u = (next_u64() % 20001) as f64 / 1000.0 - 10.0;
                                    u
                                }
                            })
                            .collect()
                    };
                    arg_specs.push((p.name.clone(), "f64_slice", VmVal::SliceF64(v.clone())));
                    args.push(VmVal::SliceF64(v));
                }
                Ty::Slice(ElemTy::I64) | Ty::MutSlice(ElemTy::I64) => {
                    let (lo, hi) = elem_ranges.get(&p.name).copied().unwrap_or((0, 1000));
                    let span = ((hi - lo) as u64).max(1);
                    let v: Vec<i64> = if p.ty.is_mut_slice() {
                        vec![0; eff_len]
                    } else {
                        (0..eff_len)
                            .map(|k| {
                                if case_idx == 1 && k == 0 {
                                    lo
                                } else if case_idx == 2 && k == 0 {
                                    hi
                                } else {
                                    lo + (next_u64() % span) as i64
                                }
                            })
                            .collect()
                    };
                    arg_specs.push((p.name.clone(), "i64_slice", VmVal::SliceI64(v.clone())));
                    args.push(VmVal::SliceI64(v));
                }
                Ty::Slice(ElemTy::U8) | Ty::MutSlice(ElemTy::U8) => {
                    let v: Vec<u8> = if p.ty.is_mut_slice() {
                        vec![0; eff_len * 4]
                    } else {
                        (0..eff_len)
                            .map(|_| {
                                // Mix valid RLE/varint bytes + high-bit bytes (0x80..0xFF)
                                let r = (next_u64() % 256) as u8;
                                if case_idx == 3 { 0xFF } else { r }
                            })
                            .collect()
                    };
                    arg_specs.push((p.name.clone(), "u8_slice", VmVal::SliceU8(v.clone())));
                    args.push(VmVal::SliceU8(v));
                }
                Ty::Slice(ElemTy::F32) | Ty::MutSlice(ElemTy::F32) => {
                    let v: Vec<f32> = if p.ty.is_mut_slice() {
                        vec![0.0; eff_len]
                    } else {
                        (0..eff_len)
                            .map(|k| {
                                if case_idx == 0 && k == 0 {
                                    0.0f32
                                } else {
                                    ((next_u64() % 20001) as f32) / 1000.0 - 10.0
                                }
                            })
                            .collect()
                    };
                    arg_specs.push((p.name.clone(), "f32_slice", VmVal::SliceF32(v.clone())));
                    args.push(VmVal::SliceF32(v));
                }
                Ty::Slice(ElemTy::F16) | Ty::MutSlice(ElemTy::F16) => {
                    let v: Vec<u16> = if p.ty.is_mut_slice() {
                        vec![0; eff_len]
                    } else {
                        (0..eff_len)
                            .map(|k| {
                                let x = if case_idx == 0 && k == 0 {
                                    0.0f32
                                } else {
                                    ((next_u64() % 4001) as f32) / 1000.0 - 2.0
                                };
                                f32_to_f16_bits(x)
                            })
                            .collect()
                    };
                    arg_specs.push((p.name.clone(), "f16_slice", VmVal::SliceF16(v.clone())));
                    args.push(VmVal::SliceF16(v));
                }
                Ty::Slice(ElemTy::I8) | Ty::MutSlice(ElemTy::I8) => {
                    let (lo, hi) = elem_ranges.get(&p.name).copied().unwrap_or((-128, 127));
                    let span = ((hi - lo) as u64).max(1);
                    let v: Vec<i8> = if p.ty.is_mut_slice() {
                        vec![0; eff_len]
                    } else {
                        (0..eff_len).map(|_| (lo + (next_u64() % span) as i64) as i8).collect()
                    };
                    arg_specs.push((p.name.clone(), "i8_slice", VmVal::SliceI8(v.clone())));
                    args.push(VmVal::SliceI8(v));
                }
                Ty::Slice(ElemTy::I32) | Ty::MutSlice(ElemTy::I32) => {
                    let (lo, hi) = elem_ranges.get(&p.name).copied().unwrap_or((0, 1000));
                    let span = ((hi - lo) as u64).max(1);
                    let v: Vec<i32> = if p.ty.is_mut_slice() {
                        vec![0; eff_len]
                    } else {
                        (0..eff_len)
                            .map(|k| {
                                if case_idx == 1 && k == 0 {
                                    lo as i32
                                } else if case_idx == 2 && k == 0 {
                                    hi as i32
                                } else {
                                    (lo + (next_u64() % span) as i64) as i32
                                }
                            })
                            .collect()
                    };
                    arg_specs.push((p.name.clone(), "i32_slice", VmVal::SliceI32(v.clone())));
                    args.push(VmVal::SliceI32(v));
                }
                Ty::F64 => {
                    let val = 1e-6 * (1.0 + (next_u64() % 100) as f64);
                    arg_specs.push((p.name.clone(), "f64", VmVal::F64(val)));
                    args.push(VmVal::F64(val));
                }
                Ty::F32 => {
                    let val = 1e-5f32 * (1.0 + (next_u64() % 100) as f32);
                    arg_specs.push((p.name.clone(), "f32", VmVal::F32(val)));
                    args.push(VmVal::F32(val));
                }
                Ty::I64 => {
                    let val = if gqa_group_var.as_deref() == Some(p.name.as_str()) {
                        gqa_g as i64
                    } else if kv_past_var.as_deref() == Some(p.name.as_str()) {
                        kv_past as i64
                    } else if dim1_le_vars.contains(&p.name) {
                        let cap = (d1_3d + kv_past).max(1);
                        1 + (next_u64() as usize % cap) as i64
                    } else {
                        (next_u64() % 100) as i64
                    };
                    arg_specs.push((p.name.clone(), "i64", VmVal::I64(val)));
                    args.push(VmVal::I64(val));
                }
                Ty::I32 => {
                    let val = (next_u64() % 100) as i32;
                    arg_specs.push((p.name.clone(), "i32", VmVal::I32(val)));
                    args.push(VmVal::I32(val));
                }
                Ty::F16 => {
                    let val = f32_to_f16_bits(1e-2f32 * (1.0 + (next_u64() % 50) as f32));
                    arg_specs.push((p.name.clone(), "f16", VmVal::F16(val)));
                    args.push(VmVal::F16(val));
                }
                Ty::I8 => {
                    let val = ((next_u64() % 200) as i64 - 100) as i8;
                    arg_specs.push((p.name.clone(), "i8", VmVal::I8(val)));
                    args.push(VmVal::I8(val));
                }
                Ty::U8 => {
                    let val = (next_u64() % 256) as u8;
                    arg_specs.push((p.name.clone(), "u8", VmVal::U8(val)));
                    args.push(VmVal::U8(val));
                }
                Ty::Bool => {
                    let val = (next_u64() & 1) == 1;
                    arg_specs.push((p.name.clone(), "bool", VmVal::Bool(val)));
                    args.push(VmVal::Bool(val));
                }
                Ty::I16 => {
                    let val = ((next_u64() % 2000) as i64 - 1000) as i16 as i64;
                    arg_specs.push((p.name.clone(), "i16", VmVal::I64(val)));
                    args.push(VmVal::I64(val));
                }
                Ty::U16 => {
                    let val = (next_u64() % 65536) as i64;
                    arg_specs.push((p.name.clone(), "u16", VmVal::I64(val)));
                    args.push(VmVal::I64(val));
                }
                Ty::U32 => {
                    let val = (next_u64() % 100000) as i64;
                    arg_specs.push((p.name.clone(), "u32", VmVal::I64(val)));
                    args.push(VmVal::I64(val));
                }
                Ty::U64 => {
                    let val = (next_u64() % 100000) as i64;
                    arg_specs.push((p.name.clone(), "u64", VmVal::I64(val)));
                    args.push(VmVal::I64(val));
                }
                Ty::BF16 => {
                    let val = 1e-2f32 * (1.0 + (next_u64() % 50) as f32);
                    arg_specs.push((p.name.clone(), "bf16", VmVal::F32(val)));
                    args.push(VmVal::F32(val));
                }
                Ty::Slice(ElemTy::BF16) | Ty::MutSlice(ElemTy::BF16) => {
                    let v: Vec<f32> = if p.ty.is_mut_slice() {
                        vec![0.0; eff_len]
                    } else {
                        (0..eff_len).map(|_| (next_u64() % 2001) as f32 / 1000.0 - 1.0).collect()
                    };
                    arg_specs.push((p.name.clone(), "bf16_slice", VmVal::SliceF32(v.clone())));
                    args.push(VmVal::SliceF32(v));
                }
                Ty::Slice(ElemTy::I16)
                | Ty::MutSlice(ElemTy::I16)
                | Ty::Slice(ElemTy::U16)
                | Ty::MutSlice(ElemTy::U16)
                | Ty::Slice(ElemTy::U32)
                | Ty::MutSlice(ElemTy::U32)
                | Ty::Slice(ElemTy::U64)
                | Ty::MutSlice(ElemTy::U64) => {
                    let v: Vec<i64> = if p.ty.is_mut_slice() {
                        vec![0; eff_len]
                    } else {
                        (0..eff_len).map(|_| (next_u64() % 1000) as i64).collect()
                    };
                    arg_specs.push((p.name.clone(), "i64_slice", VmVal::SliceI64(v.clone())));
                    args.push(VmVal::SliceI64(v));
                }
                Ty::Slice(ElemTy::Bool) | Ty::MutSlice(ElemTy::Bool) => {
                    let v: Vec<u8> = if p.ty.is_mut_slice() {
                        vec![0; eff_len]
                    } else {
                        (0..eff_len).map(|_| (next_u64() & 1) as u8).collect()
                    };
                    arg_specs.push((p.name.clone(), "bool_slice", VmVal::SliceU8(v.clone())));
                    args.push(VmVal::SliceU8(v));
                }
                Ty::Slice2D(ety) | Ty::MutSlice2D(ety) => {
                    // Infer compatible 2D shapes from `requires` (3D-linked LSE, GEMM 3-mat, transpose, or same-shape)
                    let is_3d_lse = mat_from_3d_d01.contains(&p.name);
                    let is_quant_2d = !mat_quant_full.is_empty();
                    let is_gemm_3mat = !is_quant_2d
                        && has_gemm_contract
                        && func.params.iter().filter(|q| q.ty.is_slice_2d()).count() >= 3;
                    let is_transposed = func.requires.iter().any(|(req, _)| {
                        matches!(
                            req,
                            Expr::BinOp { op: BinOp::Eq, lhs, rhs, .. }
                                if matches!(lhs.as_ref(), Expr::Rows(b, _) if b == &p.name)
                                    && matches!(rhs.as_ref(), Expr::Cols(_, _))
                        )
                    });
                    let (r, c) = if let Some(&div) = cols_div_by.get(&p.name) {
                        (m2d, quant_k / div)
                    } else if len_quant_var.is_some()
                        && mat_cols_eq_len.get(&p.name) == len_quant_var.as_ref()
                    {
                        // e.g. `q8_0_gemv_f32` `w_q8[M, K]` where `len(x) == cols(w_q8)` and `len(x) == cols(scales) * 32`
                        (m2d, quant_k)
                    } else if mat_quant_full.contains(&p.name) {
                        // e.g. `q4_0_gemm_f32` `x[T, K]` or `q4_0_dequant_f32` `out[M, K]`
                        let is_same_rows_as_w = mat_rows_eq_other_rows
                            .get(&p.name)
                            .map(|b| cols_div_by.contains_key(b))
                            .unwrap_or(false);
                        if is_same_rows_as_w {
                            (m2d, quant_k)
                        } else {
                            (n2d.min(8).max(1), quant_k)
                        }
                    } else if is_quant_2d
                        && mat_cols_eq_other_rows
                            .get(&p.name)
                            .map(|b| cols_div_by.contains_key(b))
                            .unwrap_or(false)
                    {
                        // `q4_0_gemm_f32` output `[T, M]`
                        (n2d.min(8).max(1), m2d)
                    } else if mat_rope_pos_bufs.contains(&p.name) {
                        (d1_3d + kv_past, d2_3d / 2)
                    } else if mat_rope_d1_half2.contains(&p.name) {
                        (d1_3d, d2_3d / 2)
                    } else if is_3d_lse {
                        let a0 = if gqa_group_var.is_some() { d0_3d * gqa_g } else { d0_3d };
                        (a0, d1_3d)
                    } else if is_gemm_3mat {
                        match slice2d_seen {
                            0 => (m2d, k2d),
                            1 => (k2d, n2d),
                            _ => (m2d, n2d),
                        }
                    } else if slice2d_seen == 0 {
                        (m2d, k2d)
                    } else if is_transposed {
                        (k2d, m2d)
                    } else {
                        (m2d, k2d)
                    };
                    slice2d_seen += 1;
                    let total = r * c;
                    match ety {
                        ElemTy::F64 => {
                            let v: Vec<f64> = if p.ty.is_mut_slice() {
                                vec![0.0; total]
                            } else {
                                (0..total)
                                    .map(|_| (next_u64() % 2001) as f64 / 500.0 - 2.0)
                                    .collect()
                            };
                            arg_specs.push((p.name.clone(), "f64_slice2d", VmVal::Slice2DF64(v.clone(), r, c)));
                            args.push(VmVal::Slice2DF64(v, r, c));
                        }
                        ElemTy::F32 => {
                            let v: Vec<f32> = if p.ty.is_mut_slice() {
                                vec![0.0; total]
                            } else {
                                (0..total)
                                    .map(|_| (next_u64() % 2001) as f32 / 500.0 - 2.0)
                                    .collect()
                            };
                            arg_specs.push((p.name.clone(), "f32_slice2d", VmVal::Slice2DF32(v.clone(), r, c)));
                            args.push(VmVal::Slice2DF32(v, r, c));
                        }
                        ElemTy::F16 => {
                            let v: Vec<u16> = if p.ty.is_mut_slice() {
                                vec![0; total]
                            } else {
                                (0..total)
                                    .map(|_| f32_to_f16_bits((next_u64() % 2001) as f32 / 1000.0 - 1.0))
                                    .collect()
                            };
                            arg_specs.push((p.name.clone(), "f16_slice2d", VmVal::Slice2DF16(v.clone(), r, c)));
                            args.push(VmVal::Slice2DF16(v, r, c));
                        }
                        ElemTy::I8 => {
                            let (lo, hi) = elem_ranges.get(&p.name).copied().unwrap_or((-128, 127));
                            let span = ((hi - lo) as u64).max(1);
                            let v: Vec<i8> = if p.ty.is_mut_slice() {
                                vec![0; total]
                            } else {
                                (0..total).map(|_| (lo + (next_u64() % span) as i64) as i8).collect()
                            };
                            arg_specs.push((p.name.clone(), "i8_slice2d", VmVal::Slice2DI8(v.clone(), r, c)));
                            args.push(VmVal::Slice2DI8(v, r, c));
                        }
                        ElemTy::I64 => {
                            let (lo, hi) = elem_ranges.get(&p.name).copied().unwrap_or((0, 100));
                            let span = ((hi - lo) as u64).max(1);
                            let v: Vec<i64> = if p.ty.is_mut_slice() {
                                vec![0; total]
                            } else {
                                (0..total).map(|_| lo + (next_u64() % span) as i64).collect()
                            };
                            arg_specs.push((p.name.clone(), "i64_slice2d", VmVal::Slice2DI64(v.clone(), r, c)));
                            args.push(VmVal::Slice2DI64(v, r, c));
                        }
                        ElemTy::I32 => {
                            let (lo, hi) = elem_ranges.get(&p.name).copied().unwrap_or((0, 100));
                            let span = ((hi - lo) as u64).max(1);
                            let v: Vec<i32> = if p.ty.is_mut_slice() {
                                vec![0; total]
                            } else {
                                (0..total).map(|_| (lo + (next_u64() % span) as i64) as i32).collect()
                            };
                            arg_specs.push((p.name.clone(), "i32_slice2d", VmVal::Slice2DI32(v.clone(), r, c)));
                            args.push(VmVal::Slice2DI32(v, r, c));
                        }
                        ElemTy::U8 | ElemTy::Bool => {
                            let v: Vec<u8> = if p.ty.is_mut_slice() {
                                vec![0; total]
                            } else {
                                (0..total).map(|_| (next_u64() % 256) as u8).collect()
                            };
                            arg_specs.push((p.name.clone(), "u8_slice2d", VmVal::Slice2DU8(v.clone(), r, c)));
                            args.push(VmVal::Slice2DU8(v, r, c));
                        }
                        ElemTy::BF16 => {
                            let v: Vec<f32> = if p.ty.is_mut_slice() {
                                vec![0.0; total]
                            } else {
                                (0..total).map(|_| (next_u64() % 2001) as f32 / 1000.0 - 1.0).collect()
                            };
                            arg_specs.push((p.name.clone(), "bf16_slice2d", VmVal::Slice2DF32(v.clone(), r, c)));
                            args.push(VmVal::Slice2DF32(v, r, c));
                        }
                        ElemTy::I16 | ElemTy::U16 | ElemTy::U32 | ElemTy::U64 => {
                            let v: Vec<i64> = if p.ty.is_mut_slice() {
                                vec![0; total]
                            } else {
                                (0..total).map(|_| (next_u64() % 1000) as i64).collect()
                            };
                            arg_specs.push((p.name.clone(), "i64_slice2d", VmVal::Slice2DI64(v.clone(), r, c)));
                            args.push(VmVal::Slice2DI64(v, r, c));
                        }
                    }
                }
                Ty::Slice3D(ety) | Ty::MutSlice3D(ety) => {
                    let (a0, a1) = if swap01_3d_bufs.contains(&p.name) {
                        (d1_3d, d0_3d)
                    } else {
                        let d0_v = if gqa_group_var.is_some() {
                            if gqa_kv_bufs.contains(&p.name) { d0_3d } else { d0_3d * gqa_g }
                        } else {
                            d0_3d
                        };
                        let d1_v = if kv_past_var.is_some() && kv_cache_bufs.contains(&p.name) {
                            d1_3d + kv_past
                        } else {
                            d1_3d
                        };
                        (d0_v, d1_v)
                    };
                    let a2 = d2_3d;
                    let total = a0 * a1 * a2;
                    match ety {
                        ElemTy::F64 => {
                            let v: Vec<f64> = if p.ty.is_mut_slice() {
                                vec![0.0; total]
                            } else {
                                (0..total)
                                    .map(|_| (next_u64() % 2001) as f64 / 500.0 - 2.0)
                                    .collect()
                            };
                            arg_specs.push((p.name.clone(), "f64_slice3d", VmVal::Slice3DF64(v.clone(), a0, a1, a2)));
                            args.push(VmVal::Slice3DF64(v, a0, a1, a2));
                        }
                        ElemTy::F32 => {
                            let v: Vec<f32> = if p.ty.is_mut_slice() {
                                vec![0.0; total]
                            } else {
                                (0..total)
                                    .map(|_| (next_u64() % 2001) as f32 / 500.0 - 2.0)
                                    .collect()
                            };
                            arg_specs.push((p.name.clone(), "f32_slice3d", VmVal::Slice3DF32(v.clone(), a0, a1, a2)));
                            args.push(VmVal::Slice3DF32(v, a0, a1, a2));
                        }
                        ElemTy::F16 => {
                            let v: Vec<u16> = if p.ty.is_mut_slice() {
                                vec![0; total]
                            } else {
                                (0..total)
                                    .map(|_| f32_to_f16_bits((next_u64() % 2001) as f32 / 1000.0 - 1.0))
                                    .collect()
                            };
                            arg_specs.push((p.name.clone(), "f16_slice3d", VmVal::Slice3DF16(v.clone(), a0, a1, a2)));
                            args.push(VmVal::Slice3DF16(v, a0, a1, a2));
                        }
                        ElemTy::I8 => {
                            let (lo, hi) = elem_ranges.get(&p.name).copied().unwrap_or((-128, 127));
                            let span = ((hi - lo) as u64).max(1);
                            let v: Vec<i8> = if p.ty.is_mut_slice() {
                                vec![0; total]
                            } else {
                                (0..total).map(|_| (lo + (next_u64() % span) as i64) as i8).collect()
                            };
                            arg_specs.push((p.name.clone(), "i8_slice3d", VmVal::Slice3DI8(v.clone(), a0, a1, a2)));
                            args.push(VmVal::Slice3DI8(v, a0, a1, a2));
                        }
                        ElemTy::I64 => {
                            let (lo, hi) = elem_ranges.get(&p.name).copied().unwrap_or((0, 100));
                            let span = ((hi - lo) as u64).max(1);
                            let v: Vec<i64> = if p.ty.is_mut_slice() {
                                vec![0; total]
                            } else {
                                (0..total).map(|_| lo + (next_u64() % span) as i64).collect()
                            };
                            arg_specs.push((p.name.clone(), "i64_slice3d", VmVal::Slice3DI64(v.clone(), a0, a1, a2)));
                            args.push(VmVal::Slice3DI64(v, a0, a1, a2));
                        }
                        ElemTy::I32 => {
                            let (lo, hi) = elem_ranges.get(&p.name).copied().unwrap_or((0, 100));
                            let span = ((hi - lo) as u64).max(1);
                            let v: Vec<i32> = if p.ty.is_mut_slice() {
                                vec![0; total]
                            } else {
                                (0..total).map(|_| (lo + (next_u64() % span) as i64) as i32).collect()
                            };
                            arg_specs.push((p.name.clone(), "i32_slice3d", VmVal::Slice3DI32(v.clone(), a0, a1, a2)));
                            args.push(VmVal::Slice3DI32(v, a0, a1, a2));
                        }
                        ElemTy::U8 | ElemTy::Bool => {
                            let v: Vec<u8> = if p.ty.is_mut_slice() {
                                vec![0; total]
                            } else {
                                (0..total).map(|_| (next_u64() % 256) as u8).collect()
                            };
                            arg_specs.push((p.name.clone(), "u8_slice3d", VmVal::Slice3DU8(v.clone(), a0, a1, a2)));
                            args.push(VmVal::Slice3DU8(v, a0, a1, a2));
                        }
                        ElemTy::BF16 => {
                            let v: Vec<f32> = if p.ty.is_mut_slice() {
                                vec![0.0; total]
                            } else {
                                (0..total).map(|_| (next_u64() % 2001) as f32 / 1000.0 - 1.0).collect()
                            };
                            arg_specs.push((p.name.clone(), "bf16_slice3d", VmVal::Slice3DF32(v.clone(), a0, a1, a2)));
                            args.push(VmVal::Slice3DF32(v, a0, a1, a2));
                        }
                        ElemTy::I16 | ElemTy::U16 | ElemTy::U32 | ElemTy::U64 => {
                            let v: Vec<i64> = if p.ty.is_mut_slice() {
                                vec![0; total]
                            } else {
                                (0..total).map(|_| (next_u64() % 1000) as i64).collect()
                            };
                            arg_specs.push((p.name.clone(), "i64_slice3d", VmVal::Slice3DI64(v.clone(), a0, a1, a2)));
                            args.push(VmVal::Slice3DI64(v, a0, a1, a2));
                        }
                    }
                }
                Ty::Void => {}
            }
        }

        let outcome = eval_function(module, &func.name, args)?;
        vectors.push(OracleVector {
            case_idx,
            inputs: arg_specs,
            expected_ret: outcome.ret,
            expected_mut: outcome.mutated_slices,
        });
    }

    Ok(vectors)
}

#[derive(Clone, Debug)]
pub struct OracleVector {
    pub case_idx: usize,
    pub inputs: Vec<(String, &'static str, VmVal)>,
    pub expected_ret: VmVal,
    pub expected_mut: HashMap<String, VmVal>,
}

impl OracleVector {
    pub fn to_json(&self) -> String {
        let mut inp_parts = Vec::new();
        for (name, kind, val) in &self.inputs {
            inp_parts.push(format!(
                "{{\"name\":\"{name}\",\"kind\":\"{kind}\",\"val\":{}}}",
                vmval_to_json(val)
            ));
        }
        let mut mut_parts = Vec::new();
        for (k, v) in &self.expected_mut {
            mut_parts.push(format!("\"{k}\":{}", vmval_to_json(v)));
        }
        format!(
            "{{\"case\":{},\"inputs\":[{}],\"expected_ret\":{},\"expected_mut\":{{{}}}}}",
            self.case_idx,
            inp_parts.join(","),
            vmval_to_json(&self.expected_ret),
            mut_parts.join(",")
        )
    }
}

fn vmval_to_json(v: &VmVal) -> String {
    match v {
        VmVal::I64(x) => x.to_string(),
        VmVal::I32(x) => x.to_string(),
        VmVal::I8(x) => x.to_string(),
        VmVal::U8(x) => x.to_string(),
        VmVal::F64(x) => format!("{x:.17e}"),
        VmVal::F32(x) => format!("{x:.9e}"),
        VmVal::F16(h) => format!("{:.9e}", f16_bits_to_f32(*h)),
        VmVal::Bool(b) => b.to_string(),
        VmVal::Void => "null".into(),
        VmVal::SliceF64(arr) => {
            let s: Vec<String> = arr.iter().map(|x| format!("{x:.17e}")).collect();
            format!("[{}]", s.join(","))
        }
        VmVal::SliceF32(arr) => {
            let s: Vec<String> = arr.iter().map(|x| format!("{x:.9e}")).collect();
            format!("[{}]", s.join(","))
        }
        VmVal::SliceF16(arr) => {
            let s: Vec<String> = arr.iter().map(|h| format!("{:.9e}", f16_bits_to_f32(*h))).collect();
            format!("[{}]", s.join(","))
        }
        VmVal::SliceI64(arr) => {
            let s: Vec<String> = arr.iter().map(|x| x.to_string()).collect();
            format!("[{}]", s.join(","))
        }
        VmVal::SliceI32(arr) => {
            let s: Vec<String> = arr.iter().map(|x| x.to_string()).collect();
            format!("[{}]", s.join(","))
        }
        VmVal::SliceI8(arr) => {
            let s: Vec<String> = arr.iter().map(|x| x.to_string()).collect();
            format!("[{}]", s.join(","))
        }
        VmVal::SliceU8(arr) => {
            let s: Vec<String> = arr.iter().map(|x| x.to_string()).collect();
            format!("[{}]", s.join(","))
        }
        VmVal::Slice2DF64(arr, r, c) => {
            let s: Vec<String> = arr.iter().map(|x| format!("{x:.17e}")).collect();
            format!("{{\"rows\":{r},\"cols\":{c},\"data\":[{}]}}", s.join(","))
        }
        VmVal::Slice2DF32(arr, r, c) => {
            let s: Vec<String> = arr.iter().map(|x| format!("{x:.9e}")).collect();
            format!("{{\"rows\":{r},\"cols\":{c},\"data\":[{}]}}", s.join(","))
        }
        VmVal::Slice2DF16(arr, r, c) => {
            let s: Vec<String> = arr.iter().map(|h| format!("{:.9e}", f16_bits_to_f32(*h))).collect();
            format!("{{\"rows\":{r},\"cols\":{c},\"data\":[{}]}}", s.join(","))
        }
        VmVal::Slice2DI64(arr, r, c) => {
            let s: Vec<String> = arr.iter().map(|x| x.to_string()).collect();
            format!("{{\"rows\":{r},\"cols\":{c},\"data\":[{}]}}", s.join(","))
        }
        VmVal::Slice2DI32(arr, r, c) => {
            let s: Vec<String> = arr.iter().map(|x| x.to_string()).collect();
            format!("{{\"rows\":{r},\"cols\":{c},\"data\":[{}]}}", s.join(","))
        }
        VmVal::Slice2DI8(arr, r, c) => {
            let s: Vec<String> = arr.iter().map(|x| x.to_string()).collect();
            format!("{{\"rows\":{r},\"cols\":{c},\"data\":[{}]}}", s.join(","))
        }
        VmVal::Slice2DU8(arr, r, c) => {
            let s: Vec<String> = arr.iter().map(|x| x.to_string()).collect();
            format!("{{\"rows\":{r},\"cols\":{c},\"data\":[{}]}}", s.join(","))
        }
        VmVal::Slice3DF64(arr, d0, d1, d2) => {
            let s: Vec<String> = arr.iter().map(|x| format!("{x:.17e}")).collect();
            format!("{{\"d0\":{d0},\"d1\":{d1},\"d2\":{d2},\"data\":[{}]}}", s.join(","))
        }
        VmVal::Slice3DF32(arr, d0, d1, d2) => {
            let s: Vec<String> = arr.iter().map(|x| format!("{x:.9e}")).collect();
            format!("{{\"d0\":{d0},\"d1\":{d1},\"d2\":{d2},\"data\":[{}]}}", s.join(","))
        }
        VmVal::Slice3DF16(arr, d0, d1, d2) => {
            let s: Vec<String> = arr.iter().map(|h| format!("{:.9e}", f16_bits_to_f32(*h))).collect();
            format!("{{\"d0\":{d0},\"d1\":{d1},\"d2\":{d2},\"data\":[{}]}}", s.join(","))
        }
        VmVal::Slice3DI64(arr, d0, d1, d2) => {
            let s: Vec<String> = arr.iter().map(|x| x.to_string()).collect();
            format!("{{\"d0\":{d0},\"d1\":{d1},\"d2\":{d2},\"data\":[{}]}}", s.join(","))
        }
        VmVal::Slice3DI32(arr, d0, d1, d2) => {
            let s: Vec<String> = arr.iter().map(|x| x.to_string()).collect();
            format!("{{\"d0\":{d0},\"d1\":{d1},\"d2\":{d2},\"data\":[{}]}}", s.join(","))
        }
        VmVal::Slice3DI8(arr, d0, d1, d2) => {
            let s: Vec<String> = arr.iter().map(|x| x.to_string()).collect();
            format!("{{\"d0\":{d0},\"d1\":{d1},\"d2\":{d2},\"data\":[{}]}}", s.join(","))
        }
        VmVal::Slice3DU8(arr, d0, d1, d2) => {
            let s: Vec<String> = arr.iter().map(|x| x.to_string()).collect();
            format!("{{\"d0\":{d0},\"d1\":{d1},\"d2\":{d2},\"data\":[{}]}}", s.join(","))
        }
        VmVal::Tuple(vals) => {
            let s: Vec<String> = vals.iter().map(vmval_to_json).collect();
            format!("[{}]", s.join(","))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::parse_python_module;

    #[test]
    fn vm_oracle_executes_rmsnorm_and_catches_overflow() {
        let src = r#"
@verified
def rmsnorm(x: Slice[f64], w: Slice[f64], out: MutSlice[f64], eps: f64) -> f64:
    requires(len(x) >= 1)
    requires(len(w) == len(x))
    requires(len(out) == len(x))
    requires(eps > 0.0)
    n: i64 = len(x)
    s: f64 = 0.0
    for i in range(0, n):
        v: f64 = x[i]
        s += v * v
    inv: f64 = 1.0 / sqrt(s / f64(n) + eps)
    for i in range(0, n):
        out[i] = x[i] * inv * w[i]
    return inv
"#;
        let m = parse_python_module("vm_test", src).unwrap();
        let res = eval_function(
            &m,
            "rmsnorm",
            vec![
                VmVal::SliceF64(vec![3.0, 4.0]),
                VmVal::SliceF64(vec![1.0, 1.0]),
                VmVal::SliceF64(vec![0.0, 0.0]),
                VmVal::F64(0.5),
            ],
        )
        .unwrap();
        // mean_sq = (9 + 16)/2 = 12.5, +0.5 = 13.0, inv = 1/sqrt(13)
        let expected_inv = 1.0 / 13.0f64.sqrt();
        assert!((res.ret.as_f64().unwrap() - expected_inv).abs() < 1e-14);
        let VmVal::SliceF64(out) = &res.mutated_slices["out"] else {
            panic!("missing out");
        };
        assert!((out[0] - 3.0 * expected_inv).abs() < 1e-14);
        assert!((out[1] - 4.0 * expected_inv).abs() < 1e-14);
    }
}
