//! Expression evaluation: values, places (`Loc`), tensors without copies, value
//! initialization (copy vs move) and assignment.

use super::num;
use super::value::{Loc, Ptr, Scalar, Tensor, Value};
use super::{fail, Interp, R};
use crate::ast::{BinOp, Expr, ExprKind, IndexArg, UnOp};
use crate::types::{Class, Storage, Type};
use std::rc::Rc;

/// True for expressions that name storage (variables, fields, elements, pointer targets).
pub fn is_place(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Var(_) | ExprKind::Unary(UnOp::Deref, _) => true,
        ExprKind::Field(b, _) | ExprKind::Index(b, _) => is_place(b),
        _ => false,
    }
}

/// Does initializing from `e` copy (inline tensors, views, fields) or move (heap
/// variables, temporaries)?
fn needs_copy(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Var(_) => !matches!(e.ty().as_tensor(), Some((_, _, Storage::Heap))),
        ExprKind::Field(..) | ExprKind::Index(..) | ExprKind::Unary(UnOp::Deref, _) => true,
        ExprKind::Call(..) => matches!(e.ty().as_tensor(), Some((_, _, Storage::View))),
        _ => false,
    }
}

impl<'p> Interp<'p> {
    pub(super) fn eval(&mut self, e: &'p Expr) -> R<Value> {
        self.eval_inner(e).map_err(|s| s.at(e.span))
    }

    /// Evaluates a scalar expression; variables, literals and scalar operators take a
    /// fast path that builds no intermediate `Value`.
    pub(super) fn eval_scalar(&mut self, e: &'p Expr) -> R<Scalar> {
        match &e.kind {
            ExprKind::Int(v) => {
                let t = e.ty();
                return Ok(if t.is_float() { Scalar::F(num::round_f(t, *v as f64)) } else { Scalar::I(num::wrap(t, *v as i64)) });
            }
            ExprKind::Float(v) => return Ok(Scalar::F(num::round_f(e.ty(), *v))),
            ExprKind::Var(name) => {
                if let Some(Loc::Cell(c, path)) = self.lookup(name) {
                    if path.is_empty() {
                        if let Value::S(s) = &*c.borrow() {
                            return Ok(*s);
                        }
                    }
                }
            }
            ExprKind::Index(base, args)
                if args.len() <= 8 && e.ty().is_primitive() && matches!(base.kind, ExprKind::Var(_)) && base.ty().is_tensor() =>
            {
                // `t[i, j]` on a tensor variable: read the element without cloning the tensor.
                let mut ix = [0i64; 8];
                for (slot, a) in ix.iter_mut().zip(args) {
                    let IndexArg::At(x) = a else { unreachable!("element access uses plain indices") };
                    *slot = self.eval_scalar(x)?.i();
                }
                let ExprKind::Var(name) = &base.kind else { unreachable!() };
                if let Some(Loc::Cell(c, path)) = self.lookup(name) {
                    if let (true, Value::T(t)) = (path.is_empty(), &*c.borrow()) {
                        let pos = t.offset_of(&ix[..args.len()]).map_err(|s| s.at(e.span))?;
                        return Ok(t.buf.borrow()[pos]);
                    }
                }
            }
            ExprKind::Binary(op, l, r) if !matches!(op, BinOp::And | BinOp::Or) => {
                let lt = l.ty();
                if lt.is_primitive() && e.ty().is_primitive() {
                    let (a, b) = (self.eval_scalar(l)?, self.eval_scalar(r)?);
                    return num::binop(*op, lt, a, b).map_err(|s| s.at(e.span));
                }
            }
            _ => {}
        }
        self.eval(e)?.scalar()
    }

    fn eval_inner(&mut self, e: &'p Expr) -> R<Value> {
        let t = e.ty();
        Ok(match &e.kind {
            ExprKind::Int(v) if t.is_float() => Value::S(Scalar::F(num::round_f(t, *v as f64))),
            ExprKind::Int(v) => Value::S(Scalar::I(num::wrap(t, *v as i64))),
            ExprKind::Float(v) => Value::S(Scalar::F(num::round_f(t, *v))),
            ExprKind::Bool(b) => Value::S(Scalar::B(*b)),
            ExprKind::Str(s) => Value::Str(Rc::from(s.as_str())),
            _ if t.is_tensor() && !matches!(e.kind, ExprKind::Call(..) | ExprKind::Binary(..) | ExprKind::Unary(..) | ExprKind::Cast(..)) => {
                Value::T(self.tensor_of(e)?)
            }
            ExprKind::Var(_) | ExprKind::Unary(UnOp::Deref, _) => self.place(e)?.read()?,
            ExprKind::Field(base, _) | ExprKind::Index(base, _) if is_place(base) || base.ty().class() == Class::Ptr => {
                self.place(e)?.read()?
            }
            ExprKind::Field(base, f) => {
                let i = self.field_index(base.ty(), f)?;
                match self.eval(base)? {
                    Value::Struct(mut fields) => fields.swap_remove(i),
                    _ => return fail("internal error: field of a non-struct"),
                }
            }
            ExprKind::Index(..) => self.place(e)?.read()?,
            ExprKind::Call(name, args) => self.call(name, args, e)?,
            ExprKind::StructLit(name, fields) => {
                let info = self.structs[name.as_str()].clone();
                let mut out = Vec::with_capacity(info.len());
                for (fname, ft) in info {
                    out.push(match fields.iter().find(|(n, _)| n == fname) {
                        Some((_, v)) => self.init_value(ft, v)?,
                        None => self.zero(ft),
                    });
                }
                Value::Struct(out)
            }
            ExprKind::ArrayLit(_) => return fail("array literals only initialize tensors"),
            ExprKind::Unary(op, inner) => self.unary(*op, inner, t)?,
            ExprKind::Binary(op, l, r) => self.binary(*op, l, r, t)?,
            ExprKind::Cast(inner, _) => {
                let from = inner.ty();
                if from.is_tensor() {
                    return Ok(Value::T(self.tensor_cast(inner, t)?));
                }
                match self.eval(inner)? {
                    Value::Ptr(p) if t.as_ptr().is_some() => Value::Ptr(p),
                    Value::Ptr(p) => Value::S(Scalar::I(num::wrap(t, p.address() as i64))),
                    Value::S(s) if t.as_ptr().is_some() => Value::Ptr(Ptr::Addr(s.i() as u64)),
                    Value::S(s) => Value::S(num::cast(from, t, s)),
                    _ => return fail("unsupported cast"),
                }
            }
        })
    }

    fn unary(&mut self, op: UnOp, inner: &'p Expr, t: Type) -> R<Value> {
        Ok(match op {
            UnOp::Addr => Value::Ptr(Ptr::At(self.place(inner)?, 0)),
            UnOp::Not => Value::S(Scalar::B(!self.eval_scalar(inner)?.b())),
            UnOp::BitNot => Value::S(Scalar::I(num::wrap(t, !self.eval_scalar(inner)?.i()))),
            _ => match self.eval(inner)? {
                Value::S(s) => Value::S(num::neg(t, s)),
                Value::T(x) => {
                    let elem = t.as_tensor().unwrap().0;
                    Value::T(Tensor::from_vec(x.dims.clone(), x.to_vec().into_iter().map(|s| num::neg(elem, s)).collect()))
                }
                Value::Vector(l) => {
                    let elem = t.as_vec().unwrap().0;
                    Value::Vector(l.into_iter().map(|s| num::neg(elem, s)).collect())
                }
                _ => return fail("cannot negate this value"),
            },
        })
    }

    fn binary(&mut self, op: BinOp, l: &'p Expr, r: &'p Expr, t: Type) -> R<Value> {
        if matches!(op, BinOp::And | BinOp::Or) {
            let a = self.eval_scalar(l)?.b();
            let b = if (op == BinOp::And) == a { self.eval_scalar(r)?.b() } else { a };
            return Ok(Value::S(Scalar::B(b)));
        }
        let lt = l.ty();
        if lt.is_primitive() && t.is_primitive() {
            let (a, b) = (self.eval_scalar(l)?, self.eval_scalar(r)?);
            return Ok(Value::S(num::binop(op, lt, a, b)?));
        }
        if t.is_tensor() {
            return Ok(Value::T(self.tensor_binary(op, l, r, t)?));
        }
        if let Some((pointee, _)) = lt.as_ptr() {
            let (a, b) = (self.eval(l)?, self.eval(r)?);
            return Ok(match (a, b) {
                (Value::Ptr(p), Value::S(n)) => {
                    let n = if op == BinOp::Sub { -n.i() } else { n.i() };
                    Value::Ptr(match p {
                        Ptr::At(loc, d) => Ptr::At(loc, d + n),
                        Ptr::Addr(a) => Ptr::Addr(a.wrapping_add((n * pointee.scalar_size().unwrap_or(1) as i64) as u64)),
                    })
                }
                (Value::Ptr(p), Value::Ptr(q)) => Value::S(Scalar::B((p.address() == q.address()) == (op == BinOp::Eq))),
                _ => return fail("unsupported pointer operation"),
            });
        }
        if lt.class() == Class::Vec {
            let elem = lt.as_vec().unwrap().0;
            let (a, b) = (self.eval(l)?, self.eval(r)?);
            let Value::Vector(a) = a else { return fail("internal error: expected a vector") };
            return Ok(Value::Vector(vec_op(op, elem, a, b)?));
        }
        let (a, b) = (self.eval_scalar(l)?, self.eval_scalar(r)?);
        Ok(Value::S(num::binop(op, lt, a, b)?))
    }

    pub(super) fn field_index(&self, struct_ty: Type, field: &str) -> R<usize> {
        let name = struct_ty.as_struct().unwrap_or_default();
        match self.structs.get(name.as_str()).and_then(|f| f.iter().position(|(n, _)| *n == field)) {
            Some(i) => Ok(i),
            None => fail(format!("internal error: no field `{field}`")),
        }
    }

    /// The value stored by a declaration, by-value argument, return or struct field of
    /// type `t`: copies inline data, moves heap data, checks declared tensor shapes.
    pub(super) fn init_value(&mut self, t: Type, e: &'p Expr) -> R<Value> {
        let tensor = if t.is_tensor() { t.as_tensor() } else { None };
        let Some((elem, dims, storage)) = tensor else {
            let v = self.eval(e)?;
            return Ok(if is_place(e) { self.deep_copy(v, t) } else { v });
        };
        if let ExprKind::ArrayLit(items) = &e.kind {
            let mut data = Vec::with_capacity(items.len());
            for i in items {
                data.push(num::norm(elem, self.eval_scalar(i)?));
            }
            return Ok(Value::T(Tensor::from_vec(dims.iter().map(super::value::dim_size).collect(), data)));
        }
        let x = self.tensor_of(e).map_err(|s| s.at(e.span))?;
        if storage == Storage::View {
            return Ok(Value::T(x));
        }
        for (k, d) in dims.iter().enumerate() {
            if let crate::types::Dim::Fixed(n) = d {
                if x.dims.get(k) != Some(&(*n as usize)) {
                    let got = x.dims.get(k).copied().unwrap_or(0);
                    return fail(format!("tensor shape does not match the declared type ({got} vs {n})"));
                }
            }
        }
        Ok(Value::T(if needs_copy(e) { x.copy() } else { x }))
    }

    /// Copies the inline parts of a value (inline tensors, also inside structs).
    pub(super) fn deep_copy(&self, v: Value, t: Type) -> Value {
        match v {
            Value::T(x) if matches!(t.as_tensor(), Some((_, _, Storage::Inline))) => Value::T(x.copy()),
            Value::Struct(fields) => {
                let name = t.as_struct().unwrap_or_default();
                let types: Vec<Type> = self.structs[name.as_str()].iter().map(|f| f.1).collect();
                Value::Struct(fields.into_iter().zip(types).map(|(f, ft)| self.deep_copy(f, ft)).collect())
            }
            other => other,
        }
    }

    /// The zero value of a type (declarations without initializer, missing fields).
    pub(super) fn zero(&self, t: Type) -> Value {
        use crate::types::Kind;
        match t.kind() {
            Kind::Str => Value::Str(Rc::from("")),
            Kind::Ptr { .. } => Value::Ptr(Ptr::Addr(0)),
            Kind::Tensor { elem, dims, .. } => {
                Value::T(Tensor::filled(dims.iter().map(super::value::dim_size).collect(), Scalar::zero(elem)))
            }
            Kind::Vec { elem, lanes } => Value::Vector(vec![Scalar::zero(elem); lanes as usize]),
            Kind::Atomic(inner) => self.zero(inner),
            Kind::Device(_) => Value::Dev(super::value::buf(Vec::new())),
            Kind::Struct(name) => {
                Value::Struct(self.structs[name.as_str()].iter().map(|(_, ft)| self.zero(*ft)).collect())
            }
            _ => Value::S(Scalar::zero(t)),
        }
    }

    pub(super) fn assign(&mut self, target: &'p Expr, op: Option<BinOp>, value: &'p Expr) -> R<()> {
        let tt = target.ty();
        if tt.is_tensor() {
            return self.tensor_assign(target, op, value);
        }
        if tt.is_primitive() && tt != Type::STR {
            // Scalars: compute, then update the variable or element in place.
            let v = self.eval_scalar(value)?;
            let loc = self.place(target)?;
            let new = match op {
                None => v,
                Some(op) => num::binop(op, tt, loc.read()?.scalar()?, v)?,
            };
            return loc.write(Value::S(new));
        }
        let Some(op) = op else {
            let v = self.init_value(tt, value)?;
            return self.place(target)?.write(v);
        };
        let v = self.eval(value)?;
        let loc = self.place(target)?;
        let new = match (loc.read()?, v) {
            (Value::Vector(a), b) => Value::Vector(vec_op(op, tt.as_vec().unwrap().0, a, b)?),
            (Value::S(a), Value::S(b)) => Value::S(num::binop(op, tt, a, b)?),
            _ => return fail("unsupported compound assignment"),
        };
        loc.write(new)
    }
}

/// Lane-wise `a op b` where `b` is a vector or a scalar.
pub fn vec_op(op: BinOp, elem: Type, a: Vec<Scalar>, b: Value) -> R<Vec<Scalar>> {
    let lanes: Vec<Scalar> = match b {
        Value::Vector(l) => l,
        Value::S(s) => vec![s; a.len()],
        _ => return fail("internal error: bad vector operand"),
    };
    a.into_iter().zip(lanes).map(|(x, y)| num::binop(op, elem, x, y)).collect()
}
