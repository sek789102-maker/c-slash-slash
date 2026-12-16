//! Places and tensor windows: where a variable, field, element or pointer target
//! lives (`Loc`), and tensor expressions as strided views without copies.

use super::expr::is_place;
use super::value::{cell, Loc, Tensor, Value};
use super::{fail, Interp, R};
use crate::ast::{Expr, ExprKind, IndexArg, UnOp};
use crate::types::Class;

impl<'p> Interp<'p> {
    /// The storage location of a place expression (temporaries get a fresh cell).
    pub(super) fn place(&mut self, e: &'p Expr) -> R<Loc> {
        match &e.kind {
            ExprKind::Var(name) => {
                if let Some(loc) = self.lookup(name) {
                    return Ok(loc.clone());
                }
                Ok(cell(self.constant(name)?))
            }
            ExprKind::Field(base, f) if is_place(base) => {
                let i = self.field_index(base.ty(), f)?;
                self.place(base)?.field(i)
            }
            ExprKind::Unary(UnOp::Deref, inner) => match self.eval(inner)? {
                Value::Ptr(p) => p.target(0),
                _ => fail("cannot dereference this value"),
            },
            ExprKind::Index(base, args) => {
                let bt = base.ty();
                let class = bt.class();
                let idx = |s: &mut Self, k: usize| -> R<i64> {
                    match &args[k] {
                        IndexArg::At(x) => Ok(s.eval_scalar(x)?.i()),
                        _ => fail("internal error: range in element access"),
                    }
                };
                if class == Class::Ptr {
                    let i = idx(self, 0)?;
                    return match self.eval(base)? {
                        Value::Ptr(p) => p.target(i),
                        _ => fail("internal error: expected a pointer"),
                    };
                }
                if class == Class::Device {
                    let i = idx(self, 0)?;
                    let Value::Dev(b) = self.eval(base)? else { return fail("internal error: expected a device buffer") };
                    let n = b.borrow().len();
                    if i < 0 || i as usize >= n {
                        return fail(format!("device index {i} is out of bounds for size {n}"));
                    }
                    return Ok(Loc::Elem(b, i as usize));
                }
                if class == Class::Vec {
                    let lanes = bt.as_vec().unwrap().1;
                    let i = idx(self, 0)?;
                    if i < 0 || i >= lanes as i64 {
                        return fail(format!("lane {i} is out of bounds for {lanes} lanes"));
                    }
                    let loc = if is_place(base) { self.place(base)? } else { cell(self.eval(base)?) };
                    return loc.field(i as usize);
                }
                let mut ix = [0i64; 8];
                let ix = if args.len() <= 8 {
                    for (k, slot) in ix.iter_mut().enumerate().take(args.len()) {
                        *slot = idx(self, k)?;
                    }
                    &ix[..args.len()]
                } else {
                    return fail("tensors have at most 8 dimensions");
                };
                // Variables are read in place: no clone of the tensor's shape.
                if let ExprKind::Var(name) = &base.kind {
                    if let Some(Loc::Cell(c, path)) = self.lookup(name) {
                        if path.is_empty() {
                            if let Value::T(t) = &*c.borrow() {
                                return Ok(Loc::Elem(t.buf.clone(), t.offset_of(ix)?));
                            }
                        }
                    }
                }
                let t = self.tensor_of(base)?;
                Ok(Loc::Elem(t.buf.clone(), t.offset_of(ix)?))
            }
            _ => Ok(cell(self.eval(e)?)),
        }
    }

    fn constant(&mut self, name: &str) -> R<Value> {
        if let Some(v) = self.const_vals.get(name) {
            return Ok(v.clone());
        }
        let Some(&c) = self.consts.get(name) else { return fail(format!("unknown variable `{name}`")) };
        let saved = self.base;
        self.base = self.env.len();
        let v = self.eval(&c.value);
        self.base = saved;
        let v = v?;
        self.const_vals.insert(c.name.as_str(), v.clone());
        Ok(v)
    }

    /// A tensor expression as a (possibly shared) strided window; never copies places.
    pub(super) fn tensor_of(&mut self, e: &'p Expr) -> R<Tensor> {
        match &e.kind {
            ExprKind::Var(_) | ExprKind::Field(..) | ExprKind::Unary(UnOp::Deref, _) if is_place(e) => {
                self.place(e)?.read()?.tensor()
            }
            ExprKind::Index(base, args) => {
                let t = self.tensor_of(base)?;
                let mut out = Tensor { buf: t.buf.clone(), off: t.off, dims: Vec::new(), strides: Vec::new() };
                for (k, a) in args.iter().enumerate() {
                    let (n, s) = (t.dims[k], t.strides[k]);
                    let (lo, hi) = match a {
                        IndexArg::At(x) => {
                            let i = self.eval_scalar(x)?.i();
                            if i < 0 || i as usize >= n {
                                return fail(format!("index {i} is out of bounds for size {n}"));
                            }
                            out.off += i as usize * s;
                            continue;
                        }
                        IndexArg::Full => (0, n as i64),
                        IndexArg::Range(lo, hi) => {
                            let lo = match lo {
                                Some(x) => self.eval_scalar(x)?.i(),
                                None => 0,
                            };
                            let hi = match hi {
                                Some(x) => self.eval_scalar(x)?.i(),
                                None => n as i64,
                            };
                            (lo, hi)
                        }
                    };
                    if lo < 0 || hi > n as i64 || lo >= hi {
                        return fail(format!("slice {lo}..{hi} is out of range for size {n}"));
                    }
                    out.off += lo as usize * s;
                    out.dims.push((hi - lo) as usize);
                    out.strides.push(s);
                }
                Ok(out)
            }
            _ => self.eval(e)?.tensor(),
        }
    }
}
