//! Model-building builtins in the interpreter: `einsum`, `take`, `scatter_add`, `unfold`
//! and `fold`. They follow the compiled runtime (`src/runtime/model.rs`) step for step:
//! the same pairwise plan, packing order, summation order and rounding.

use super::num::{self, round_f};
use super::value::{Scalar, Tensor, Value};
use super::{fail, Interp, R};
use crate::ast::{Expr, ExprKind};
use crate::sema::einsum::{Spec, Step};
use crate::types::Type;

/// Accumulator arithmetic: `f32` for f16 / bf16 / f32 tensors, `f64` for f64.
trait Acc: Copy {
    fn of(x: f64) -> Self;
    fn add(self, o: Self) -> Self;
    fn fma(a: Self, b: Self, c: Self) -> Self;
    fn get(self) -> f64;
}
impl Acc for f32 {
    fn of(x: f64) -> Self {
        x as f32
    }
    fn add(self, o: Self) -> Self {
        self + o
    }
    fn fma(a: Self, b: Self, c: Self) -> Self {
        a.mul_add(b, c)
    }
    fn get(self) -> f64 {
        self as f64
    }
}
impl Acc for f64 {
    fn of(x: f64) -> Self {
        x
    }
    fn add(self, o: Self) -> Self {
        self + o
    }
    fn fma(a: Self, b: Self, c: Self) -> Self {
        a.mul_add(b, c)
    }
    fn get(self) -> f64 {
        self
    }
}

/// Values of `t` (axes labelled `labels`) with the axes in `order`, row-major.
fn gather(t: &Tensor, labels: &str, order: &str) -> Vec<f64> {
    let axes: Vec<usize> = order.chars().map(|c| labels.find(c).unwrap()).collect();
    let dims: Vec<usize> = axes.iter().map(|&a| t.dims[a]).collect();
    let total: usize = dims.iter().product();
    let buf = t.buf.borrow();
    let mut out = Vec::with_capacity(total);
    let mut idx = vec![0usize; dims.len()];
    for _ in 0..total {
        let off = t.off + idx.iter().zip(&axes).map(|(i, &a)| i * t.strides[a]).sum::<usize>();
        out.push(buf[off].f());
        for k in (0..dims.len()).rev() {
            idx[k] += 1;
            if idx[k] < dims[k] {
                break;
            }
            idx[k] = 0;
        }
    }
    out
}

fn reduce<A: Acc>(p: &mut [A], lead: usize, rest: usize) {
    for v in p.iter_mut().take(rest) {
        *v = A::of(0.0).add(*v);
    }
    for b in 1..lead {
        for i in 0..rest {
            p[i] = p[i].add(p[b * rest + i]);
        }
    }
}

fn step<A: Acc>(a: &Tensor, b: Option<&Tensor>, st: &Step, elem: Type) -> R<Tensor> {
    let mut size = std::collections::HashMap::new();
    for (t, lab) in std::iter::once((a, &st.a)).chain(b.map(|b| (b, &st.b))) {
        for (c, &n) in lab.chars().zip(&t.dims) {
            if let Some(&old) = size.get(&c) {
                if old != n {
                    return fail(format!("einsum axis sizes differ ({old} vs {n})"));
                }
            }
            size.insert(c, n);
        }
    }
    let [bt, m, n, k, sa, sb] = st.classes();
    let prod = |s: &str| s.chars().map(|c| size[&c]).product::<usize>();
    let (nb, nm, nn, nk) = (prod(&bt), prod(&m), prod(&n), prod(&k));
    let mut pa: Vec<A> = gather(a, &st.a, &format!("{sa}{bt}{m}{k}")).into_iter().map(A::of).collect();
    reduce(&mut pa, prod(&sa), nb * nm * nk);
    let c: Vec<A> = match b {
        None => pa,
        Some(bv) => {
            let mut pb: Vec<A> = gather(bv, &st.b, &format!("{sb}{bt}{k}{n}")).into_iter().map(A::of).collect();
            reduce(&mut pb, prod(&sb), nb * nk * nn);
            let mut c = vec![A::of(0.0); nb * nm * nn];
            for bi in 0..nb {
                for i in 0..nm {
                    for j in 0..nn {
                        let mut s = A::of(0.0);
                        for p in 0..nk {
                            s = A::fma(pa[bi * nm * nk + i * nk + p], pb[bi * nk * nn + p * nn + j], s);
                        }
                        c[bi * nm * nn + i * nn + j] = s;
                    }
                }
            }
            c
        }
    };
    // `c` holds axes (batch, m, n): reorder into the step's output labels.
    let oc = format!("{bt}{m}{n}");
    let dims: Vec<usize> = oc.chars().map(|ch| size[&ch]).collect();
    let tmp = Tensor::from_vec(dims, c.into_iter().map(|v| Scalar::F(round_f(elem, v.get()))).collect());
    let out_dims: Vec<usize> = st.out.chars().map(|ch| size[&ch]).collect();
    let vals = gather(&tmp, &oc, &st.out);
    Ok(Tensor::from_vec(out_dims, vals.into_iter().map(Scalar::F).collect()))
}

/// Geometry of `unfold` / `fold` over a channels-last batch with dims `x`.
struct Patches {
    o: Vec<usize>,
    rows: usize,
    kk: usize,
    c: usize,
}

impl Patches {
    fn new(x: &[usize], k: i64, st: i64, pad: i64) -> R<Patches> {
        if k < 1 || st < 1 || pad < 0 {
            return fail(format!("unfold needs k >= 1, stride >= 1, padding >= 0 ({k} vs {st})"));
        }
        let (mut o, mut rows, mut kk) = (Vec::new(), x[0], 1);
        for &s in &x[1..x.len() - 1] {
            let span = s as i64 + 2 * pad;
            if span < k {
                return fail(format!("unfold window is larger than the padded input ({k} vs {span})"));
            }
            let od = ((span - k) / st + 1) as usize;
            o.push(od);
            rows *= od;
            kk *= k as usize;
        }
        Ok(Patches { o, rows, kk, c: x[x.len() - 1] })
    }

    /// f(row, column of channel 0, input index of channel 0) per in-bounds window offset.
    fn each(&self, x: &[usize], k: i64, st: i64, pad: i64, mut f: impl FnMut(usize, usize, &[usize])) {
        let d = self.o.len();
        for p in 0..self.rows {
            let mut rem = p;
            let mut op = vec![0; d];
            for a in (0..d).rev() {
                op[a] = rem % self.o[a];
                rem /= self.o[a];
            }
            for q in 0..self.kk {
                let mut qr = q;
                let mut idx = vec![rem; d + 2];
                let mut inside = true;
                for a in (0..d).rev() {
                    let kd = (qr as i64) % k;
                    qr /= k as usize;
                    let i = op[a] as i64 * st - pad + kd;
                    if i < 0 || i >= x[1 + a] as i64 {
                        inside = false;
                    }
                    idx[1 + a] = i.max(0) as usize;
                }
                idx[d + 1] = 0;
                if inside {
                    f(p, q * self.c, &idx);
                }
            }
        }
    }
}

fn index_list(t: &Tensor) -> Vec<i64> {
    t.to_vec().into_iter().map(|s| s.i()).collect()
}

fn add(elem: Type, a: Scalar, b: Scalar) -> Scalar {
    if elem.is_float() {
        Scalar::F(round_f(elem, a.f() + b.f()))
    } else {
        num::norm(elem, Scalar::I(a.i().wrapping_add(b.i())))
    }
}

impl<'p> Interp<'p> {
    pub(super) fn model_builtin(&mut self, name: &str, args: &'p [Expr], e: &'p Expr) -> R<Option<Value>> {
        if !crate::sema::MODEL_BUILTINS.contains(&name) {
            return Ok(None);
        }
        let elem = e.ty().as_tensor().unwrap().0;
        let out = match name {
            "einsum" => {
                let ExprKind::Str(text) = &args[0].kind else { unreachable!("checked by sema") };
                let ops = args[1..].iter().map(|a| self.tensor_of(a)).collect::<R<Vec<_>>>()?;
                let ranks: Vec<usize> = ops.iter().map(|t| t.dims.len()).collect();
                let spec = Spec::parse(text, &ranks).expect("checked by sema");
                let mut cur = ops[0].clone();
                for (i, st) in spec.steps().iter().enumerate() {
                    let b = if st.b.is_empty() { None } else { Some(&ops[i + 1]) };
                    cur = if elem == Type::F64 { step::<f64>(&cur, b, st, elem)? } else { step::<f32>(&cur, b, st, elem)? };
                }
                cur
            }
            "take" => {
                let t = self.tensor_of(&args[0])?;
                let ids = index_list(&self.tensor_of(&args[1])?);
                let mut vals = Vec::new();
                for &id in &ids {
                    if id < 0 || id as usize >= t.dims[0] {
                        return fail(format!("take index out of range ({id} vs {})", t.dims[0]));
                    }
                    vals.extend(row(&t, id as usize));
                }
                let mut dims = vec![ids.len()];
                dims.extend_from_slice(&t.dims[1..]);
                Tensor::from_vec(dims, vals)
            }
            "scatter_add" => {
                let src = self.tensor_of(&args[0])?;
                let ids = index_list(&self.tensor_of(&args[1])?);
                let n = self.eval_scalar(&args[2])?.i();
                if src.dims[0] != ids.len() {
                    return fail(format!("scatter_add rows and indices differ ({} vs {})", src.dims[0], ids.len()));
                }
                if n < 0 {
                    return fail(format!("scatter_add row count is negative ({n} vs 0)"));
                }
                let width: usize = src.dims[1..].iter().product();
                let mut vals = vec![Scalar::zero(elem); n as usize * width];
                for (i, &id) in ids.iter().enumerate() {
                    if id < 0 || id >= n {
                        return fail(format!("scatter_add index out of range ({id} vs {n})"));
                    }
                    for (j, v) in row(&src, i).into_iter().enumerate() {
                        let o = &mut vals[id as usize * width + j];
                        *o = add(elem, *o, v);
                    }
                }
                let mut dims = vec![n as usize];
                dims.extend_from_slice(&src.dims[1..]);
                Tensor::from_vec(dims, vals)
            }
            "unfold" => {
                let x = self.tensor_of(&args[0])?;
                let [k, st, pad] = self.window(&args[1..4])?;
                let g = Patches::new(&x.dims, k, st, pad)?;
                let cols = g.kk * g.c;
                let mut vals = vec![Scalar::zero(elem); g.rows * cols];
                let buf = x.buf.borrow();
                g.each(&x.dims, k, st, pad, |p, col, idx| {
                    for ch in 0..g.c {
                        let off = x.off + idx.iter().zip(&x.strides).map(|(i, s)| i * s).sum::<usize>() + ch * x.strides[idx.len() - 1];
                        vals[p * cols + col + ch] = buf[off];
                    }
                });
                drop(buf);
                Tensor::from_vec(vec![g.rows, cols], vals)
            }
            _ => {
                let c = self.tensor_of(&args[0])?;
                let like = self.tensor_of(&args[1])?;
                let [k, st, pad] = self.window(&args[2..5])?;
                let g = Patches::new(&like.dims, k, st, pad)?;
                if c.dims[0] != g.rows || c.dims[1] != g.kk * g.c {
                    return fail(format!("fold patch matrix does not match unfold of this shape ({} vs {})", c.dims[0], g.rows));
                }
                let strides = super::value::contiguous_strides(&like.dims);
                let mut vals = vec![Scalar::zero(elem); like.numel()];
                let cv = c.to_vec();
                let width = c.dims[1];
                g.each(&like.dims, k, st, pad, |p, col, idx| {
                    let base: usize = idx.iter().zip(&strides).map(|(i, s)| i * s).sum();
                    for ch in 0..g.c {
                        let o = &mut vals[base + ch];
                        *o = add(elem, *o, cv[p * width + col + ch]);
                    }
                });
                Tensor::from_vec(like.dims.clone(), vals)
            }
        };
        Ok(Some(Value::T(out)))
    }

    fn window(&mut self, args: &'p [Expr]) -> R<[i64; 3]> {
        Ok([self.eval_scalar(&args[0])?.i(), self.eval_scalar(&args[1])?.i(), self.eval_scalar(&args[2])?.i()])
    }
}

/// Elements of row `i` (axis 0) of `t`, row-major.
fn row(t: &Tensor, i: usize) -> Vec<Scalar> {
    let sub = Tensor { buf: t.buf.clone(), off: t.off + i * t.strides[0], dims: t.dims[1..].to_vec(), strides: t.strides[1..].to_vec() };
    sub.to_vec()
}
