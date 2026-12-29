//! Tensor operators: broadcasting arithmetic, casts, assignment into views, matmul
//! (f32 / f64 / i8→i32 accumulation like the native GEMM) and the tensor builtins.

use super::num;
use super::value::{broadcast_shape, Scalar, Tensor, Value};
use super::{fail, Interp, R};
use crate::ast::{BinOp, Expr};
use crate::types::Type;

fn elem_of(t: Type) -> Type {
    t.as_tensor().map(|x| x.0).unwrap_or(t)
}

fn map(x: &Tensor, f: impl Fn(Scalar) -> Scalar) -> Tensor {
    Tensor::from_vec(x.dims.clone(), x.to_vec().into_iter().map(f).collect())
}

impl<'p> Interp<'p> {
    /// A tensor operand, or a scalar operand as a rank-0 tensor (broadcasts anywhere).
    fn operand(&mut self, e: &'p Expr) -> R<Tensor> {
        if e.ty().is_tensor() {
            self.tensor_of(e)
        } else {
            Ok(Tensor::from_vec(Vec::new(), vec![self.eval_scalar(e)?]))
        }
    }

    pub(super) fn tensor_binary(&mut self, op: BinOp, l: &'p Expr, r: &'p Expr, t: Type) -> R<Tensor> {
        let (a, b) = (self.operand(l)?, self.operand(r)?);
        if op == BinOp::MatMul {
            return matmul(&a, &b, elem_of(l.ty()), elem_of(t));
        }
        let elem = elem_of(t);
        let out = broadcast_shape(&a.dims, &b.dims)?;
        let (av, bv) = (a.broadcast_to(&out)?.to_vec(), b.broadcast_to(&out)?.to_vec());
        let data = av.into_iter().zip(bv).map(|(x, y)| num::binop(op, elem, x, y)).collect::<R<Vec<_>>>()?;
        Ok(Tensor::from_vec(out, data))
    }

    pub(super) fn tensor_cast(&mut self, inner: &'p Expr, t: Type) -> R<Tensor> {
        let x = self.tensor_of(inner)?;
        let (from, to) = (elem_of(inner.ty()), elem_of(t));
        Ok(map(&x, |s| num::cast(from, to, s)))
    }

    /// `target = value` / `target op= value` elementwise into the target's storage.
    pub(super) fn tensor_assign(&mut self, target: &'p Expr, op: Option<BinOp>, value: &'p Expr) -> R<()> {
        let dst = self.tensor_of(target)?;
        let elem = elem_of(target.ty());
        let src = self.operand(value)?;
        if src.dims.len() > dst.dims.len() {
            return fail("shape mismatch: cannot assign a tensor of higher rank");
        }
        let vals = src.broadcast_to(&dst.dims)?.to_vec();
        let offsets = dst.offsets();
        let mut b = dst.buf.borrow_mut();
        for (pos, v) in offsets.into_iter().zip(vals) {
            b[pos] = match op {
                Some(op) => num::binop(op, elem, b[pos], v)?,
                None => num::norm(elem, v),
            };
        }
        Ok(())
    }

    /// Tensor and SIMD builtins (`None`: not one of them, or a scalar math call).
    pub(super) fn tensor_builtin(&mut self, name: &str, args: &'p [Expr], e: &'p Expr) -> R<Option<Value>> {
        let t = e.ty();
        if crate::sema::UNARY_MATH.contains(&name) {
            if !t.is_tensor() {
                return Ok(None);
            }
            let x = self.tensor_of(&args[0])?;
            let elem = elem_of(t);
            return Ok(Some(Value::T(map(&x, |s| Scalar::F(num::math(name, elem, s.f()))))));
        }
        Ok(Some(match name {
            "zeros" | "full" => {
                let skip = usize::from(name == "full");
                let elem = elem_of(t);
                let fill = if skip == 1 { num::norm(elem, self.eval_scalar(&args[0])?) } else { Scalar::zero(elem) };
                let mut dims = Vec::new();
                for a in &args[skip..] {
                    let n = self.eval_scalar(a)?.i();
                    if n < 0 {
                        return fail(format!("negative tensor dimension ({n})"));
                    }
                    dims.push(n as usize);
                }
                Value::T(Tensor::filled(dims, fill))
            }
            "shape" => {
                let x = self.tensor_of(&args[0])?;
                let axis = self.eval_scalar(&args[1])?.i() as usize;
                Value::S(Scalar::I(x.dims[axis] as i64))
            }
            "transpose" => {
                let mut x = self.tensor_of(&args[0])?;
                x.dims.swap(0, 1);
                x.strides.swap(0, 1);
                Value::T(x)
            }
            "softmax" => Value::T(softmax(&self.tensor_of(&args[0])?, elem_of(t))),
            "log_softmax" => Value::T(log_softmax(&self.tensor_of(&args[0])?, elem_of(t))),
            "layernorm" => {
                let x = self.tensor_of(&args[0])?;
                let (g, b) = (self.tensor_of(&args[1])?, self.tensor_of(&args[2])?);
                let eps = match args.get(3) {
                    Some(a) => self.eval_scalar(a)?.f() as f32,
                    None => 1e-5,
                };
                Value::T(super::nn::layernorm(&x, &g, &b, eps, elem_of(t))?)
            }
            "sum" => {
                let x = self.tensor_of(&args[0])?;
                let from = elem_of(args[0].ty());
                match args.get(1) {
                    None => Value::S(super::nn::sum_all(&x, from, t)?),
                    Some(a) => {
                        let axis = self.eval_scalar(a)?.i() as usize;
                        Value::T(super::nn::sum_axis(&x, axis, from, elem_of(t))?)
                    }
                }
            }
            "save" | "load" if args[1].ty().as_struct().is_some() => {
                let Value::Str(path) = self.eval(&args[0])? else { return fail("expected a path") };
                let ok = if name == "save" { self.save_struct(&path, &args[1])? } else { self.load_struct(&path, &args[1])? };
                Value::S(Scalar::B(ok))
            }
            "save" | "load" => {
                let Value::Str(path) = self.eval(&args[0])? else { return fail("expected a path") };
                let x = self.tensor_of(&args[1])?;
                let path = self.map_path(&path);
                let elem = elem_of(args[1].ty());
                let ok = if name == "save" { super::nn::save(&path, &x, elem) } else { super::nn::load(&path, &x, elem) };
                Value::S(Scalar::B(ok))
            }
            "vload" | "vstore" => {
                let x = self.tensor_of(&args[0])?;
                let i = self.eval_scalar(&args[1])?.i();
                let lanes = if name == "vload" { t.as_vec().unwrap().1 as i64 } else { args[2].ty().as_vec().unwrap().1 as i64 };
                if i < 0 || i + lanes > x.numel() as i64 {
                    return fail(format!("{name} of {lanes} lanes at {i} is out of bounds for size {}", x.numel()));
                }
                let start = x.off + i as usize;
                if name == "vload" {
                    Value::Vector(x.buf.borrow()[start..start + lanes as usize].to_vec())
                } else {
                    let Value::Vector(v) = self.eval(&args[2])? else { return fail("expected a vector") };
                    x.buf.borrow_mut()[start..start + v.len()].copy_from_slice(&v);
                    Value::Void
                }
            }
            "splat" => {
                let (elem, lanes) = t.as_vec().unwrap();
                Value::Vector(vec![num::norm(elem, self.eval_scalar(&args[0])?); lanes as usize])
            }
            "hsum" => {
                let Value::Vector(v) = self.eval(&args[0])? else { return fail("expected a vector") };
                let mut s = Scalar::zero(t);
                for x in v {
                    s = num::binop(BinOp::Add, t, s, x)?;
                }
                Value::S(s)
            }
            _ => return Ok(None),
        }))
    }

    pub(super) fn map_path(&self, path: &str) -> std::path::PathBuf {
        match path.strip_prefix("/tmp/") {
            Some(rest) => self.opts.tmp_dir.clone().unwrap_or_else(std::env::temp_dir).join(rest),
            None => path.into(),
        }
    }
}

/// `a @ b` with the native GEMM's accumulator: f64, i32 (for i8) or f32.
fn matmul(a: &Tensor, b: &Tensor, elem: Type, out_elem: Type) -> R<Tensor> {
    if a.dims.len() != 2 || b.dims.len() != 2 {
        return fail("`@` multiplies 2-D tensors");
    }
    let (m, k, k2, n) = (a.dims[0], a.dims[1], b.dims[0], b.dims[1]);
    if k != k2 {
        return fail(format!("matmul shape mismatch ({k} vs {k2})"));
    }
    let (av, bv) = (a.to_vec(), b.to_vec());
    let mut out = Vec::with_capacity(m * n);
    if elem == Type::F64 {
        let (av, bv): (Vec<f64>, Vec<f64>) = (av.iter().map(|s| s.f()).collect(), bv.iter().map(|s| s.f()).collect());
        for i in 0..m {
            for j in 0..n {
                let s = (0..k).fold(0.0f64, |s, p| av[i * k + p].mul_add(bv[p * n + j], s));
                out.push(Scalar::F(s));
            }
        }
    } else if elem.is_int() {
        for i in 0..m {
            for j in 0..n {
                let s = (0..k).fold(0i32, |s, p| s.wrapping_add((av[i * k + p].i() as i32).wrapping_mul(bv[p * n + j].i() as i32)));
                out.push(Scalar::I(s as i64));
            }
        }
    } else {
        let (av, bv): (Vec<f32>, Vec<f32>) =
            (av.iter().map(|s| s.f() as f32).collect(), bv.iter().map(|s| s.f() as f32).collect());
        for i in 0..m {
            for j in 0..n {
                let s = (0..k).fold(0.0f32, |s, p| av[i * k + p].mul_add(bv[p * n + j], s));
                out.push(Scalar::F(num::round_f(out_elem, s as f64)));
            }
        }
    }
    Ok(Tensor::from_vec(vec![m, n], out))
}

/// Row-wise softmax over the last axis (f32 rows use `fast_exp`, like the runtime).
/// Mirrors `c2rt::log_softmax`: `x - max - log(sum(exp(x - max)))` per last-axis row.
fn log_softmax(x: &Tensor, elem: Type) -> Tensor {
    let data = x.to_vec();
    let len = *x.dims.last().unwrap_or(&1);
    let mut out = Vec::with_capacity(data.len());
    for row in data.chunks(len.max(1)) {
        if elem == Type::F64 {
            let mx = row.iter().map(|s| s.f()).fold(f64::NEG_INFINITY, f64::max);
            let shift = mx + row.iter().map(|s| (s.f() - mx).exp()).sum::<f64>().ln();
            out.extend(row.iter().map(|s| Scalar::F(s.f() - shift)));
        } else {
            let mx = row.iter().map(|s| s.f() as f32).fold(f32::NEG_INFINITY, f32::max);
            let mut total = 0.0f32;
            for s in row {
                total += num::fast_exp(s.f() as f32 - mx);
            }
            let shift = mx + total.ln();
            out.extend(row.iter().map(|s| Scalar::F(num::round_f(elem, (s.f() as f32 - shift) as f64))));
        }
    }
    Tensor::from_vec(x.dims.clone(), out)
}

fn softmax(x: &Tensor, elem: Type) -> Tensor {
    let data = x.to_vec();
    let len = *x.dims.last().unwrap_or(&1);
    let mut out = Vec::with_capacity(data.len());
    for row in data.chunks(len.max(1)) {
        if elem == Type::F64 {
            let mx = row.iter().map(|s| s.f()).fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = row.iter().map(|s| (s.f() - mx).exp()).collect();
            let inv = 1.0 / e.iter().sum::<f64>();
            out.extend(e.iter().map(|v| Scalar::F(v * inv)));
        } else {
            let mx = row.iter().map(|s| s.f() as f32).fold(f32::NEG_INFINITY, f32::max);
            let mut total = 0.0f32;
            let mut stored = Vec::with_capacity(row.len());
            for s in row {
                let e = num::fast_exp(s.f() as f32 - mx);
                stored.push(num::round_f(elem, e as f64) as f32);
                total += e;
            }
            let inv = 1.0 / total;
            out.extend(stored.into_iter().map(|v| Scalar::F(num::round_f(elem, (v * inv) as f64))));
        }
    }
    Tensor::from_vec(x.dims.clone(), out)
}
