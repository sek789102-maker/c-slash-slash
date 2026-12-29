//! v0.6 builtins in the interpreter: value utilities (`zeros_like`, `clone`, `reshape`,
//! `flatten`, ...), struct checkpoints, bytes and files, and the autodiff tape. Struct
//! values are walked with their static types; files match the compiled runtime byte for
//! byte.

use super::nn::{decode, encode, f16_bits, f16_value};
use super::num;
use super::value::{contiguous_strides, Loc, Scalar, Tensor, Value};
use super::{fail, Interp, R};
use crate::ast::Expr;
use crate::types::{Storage, Type};

fn elem_of(t: Type) -> Type {
    t.as_tensor().map(|x| x.0).unwrap_or(t)
}

impl<'p> Interp<'p> {
    fn fields_of(&self, t: Type) -> Vec<Type> {
        let n = t.as_struct().unwrap();
        self.structs[n.as_str()].iter().map(|(_, f)| *f).collect()
    }

    fn zeros_of(&self, t: Type, v: &Value) -> Value {
        match v {
            Value::T(x) => Value::T(Tensor::filled(x.dims.clone(), Scalar::zero(elem_of(t)))),
            Value::Struct(fs) => Value::Struct(self.fields_of(t).into_iter().zip(fs).map(|(ft, f)| self.zeros_of(ft, f)).collect()),
            _ => Value::S(Scalar::zero(t)),
        }
    }

    fn clone_of(&self, t: Type, v: &Value) -> Value {
        match v {
            Value::T(x) => Value::T(x.copy()),
            Value::Struct(fs) => Value::Struct(self.fields_of(t).into_iter().zip(fs).map(|(ft, f)| self.clone_of(ft, f)).collect()),
            other => other.clone(),
        }
    }

    /// Float leaves (struct order) as tensors; scalar leaves are 1-element tensors that
    /// alias their location when `loc` is given (for writing back).
    fn float_leaves(&self, t: Type, v: &Value, loc: Option<Loc>, out: &mut Vec<(Type, Tensor, Option<Loc>)>) -> R<()> {
        match v {
            Value::T(x) if elem_of(t).is_float() => out.push((elem_of(t), x.clone(), None)),
            Value::Struct(fs) => {
                for (i, (ft, f)) in self.fields_of(t).into_iter().zip(fs).enumerate() {
                    let l = match &loc {
                        Some(l) => Some(l.field(i)?),
                        None => None,
                    };
                    self.float_leaves(ft, f, l, out)?;
                }
            }
            Value::S(s) if t.is_float() => out.push((t, Tensor::from_vec(vec![1], vec![*s]), loc)),
            _ => {}
        }
        Ok(())
    }

    fn save_rec(&self, t: Type, v: &Value, out: &mut Vec<u8>) {
        match v {
            Value::Struct(fs) => {
                for (ft, f) in self.fields_of(t).into_iter().zip(fs) {
                    self.save_rec(ft, f, out);
                }
            }
            Value::T(x) => {
                let elem = elem_of(t);
                for w in [0x3154_3243, elem.scalar_size().unwrap_or(1) as i32, x.dims.len() as i32] {
                    out.extend(w.to_le_bytes());
                }
                for d in &x.dims {
                    out.extend((*d as i64).to_le_bytes());
                }
                for s in x.to_vec() {
                    encode(elem, s, out);
                }
            }
            Value::S(s) if t == Type::BOOL => out.push(u8::from(s.b())),
            Value::S(s) => encode(t, *s, out),
            _ => {}
        }
    }

    fn load_rec(&self, t: Type, loc: &Loc, bytes: &[u8], pos: &mut usize) -> R<bool> {
        let take = |pos: &mut usize, n: usize| -> Option<&[u8]> {
            let s = bytes.get(*pos..*pos + n)?;
            *pos += n;
            Some(s)
        };
        if t.as_struct().is_some() {
            for (i, ft) in self.fields_of(t).into_iter().enumerate() {
                if !self.load_rec(ft, &loc.field(i)?, bytes, pos)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        if let Some((elem, _, storage)) = t.as_tensor() {
            let size = elem.scalar_size().unwrap_or(1) as usize;
            let Value::T(x) = loc.read()? else { return fail("internal error: expected a tensor") };
            let Some(hdr) = take(pos, 12) else { return Ok(false) };
            let word = |i: usize| i32::from_le_bytes(hdr[i * 4..i * 4 + 4].try_into().unwrap());
            if word(0) != 0x3154_3243 || word(1) != size as i32 || word(2) != x.dims.len() as i32 {
                return Ok(false);
            }
            let mut dims = Vec::new();
            for _ in 0..x.dims.len() {
                let Some(b) = take(pos, 8) else { return Ok(false) };
                dims.push(i64::from_le_bytes(b.try_into().unwrap()) as usize);
            }
            let x = if dims != x.dims && storage == Storage::Heap {
                let fresh = Tensor::filled(dims.clone(), Scalar::zero(elem));
                loc.write(Value::T(fresh.clone()))?;
                fresh
            } else {
                x
            };
            if dims != x.dims {
                return Ok(false);
            }
            let Some(data) = take(pos, x.numel() * size) else { return Ok(false) };
            let mut b = x.buf.borrow_mut();
            for (k, p) in x.offsets().into_iter().enumerate() {
                b[p] = decode(elem, &data[k * size..(k + 1) * size]);
            }
            return Ok(true);
        }
        let size = if t == Type::BOOL { 1 } else { t.scalar_size().unwrap_or(1) as usize };
        let Some(b) = take(pos, size) else { return Ok(false) };
        loc.write(Value::S(decode(t, b)))?;
        Ok(true)
    }

    pub(super) fn save_struct(&mut self, path: &str, arg: &'p Expr) -> R<bool> {
        let v = self.eval(arg)?;
        let mut out = 0x3153_3243_i32.to_le_bytes().to_vec();
        self.save_rec(arg.ty(), &v, &mut out);
        Ok(std::fs::write(self.map_path(path), out).is_ok())
    }

    pub(super) fn load_struct(&mut self, path: &str, arg: &'p Expr) -> R<bool> {
        let loc = self.place(arg)?;
        let Ok(bytes) = std::fs::read(self.map_path(path)) else { return Ok(false) };
        if bytes.get(..4) != Some(&0x3153_3243_i32.to_le_bytes()[..]) {
            return Ok(false);
        }
        self.load_rec(arg.ty(), &loc, &bytes, &mut 4)
    }

    fn dims_of(&mut self, args: &'p [Expr]) -> R<Vec<i64>> {
        args.iter().map(|a| Ok(self.eval_scalar(a)?.i())).collect()
    }

    pub(super) fn ext_builtin(&mut self, name: &str, args: &'p [Expr], e: &'p Expr) -> R<Option<Value>> {
        if !crate::sema::EXT_BUILTINS.contains(&name) {
            return Ok(None);
        }
        let t = e.ty();
        let str_arg = |it: &mut Self, a: &'p Expr| -> R<String> {
            match it.eval(a)? {
                Value::Str(s) => Ok(s.to_string()),
                _ => fail("expected a string"),
            }
        };
        let bytes_tensor = |b: &[u8]| Value::T(Tensor::from_vec(vec![b.len()], b.iter().map(|x| Scalar::I(*x as i64)).collect()));
        Ok(Some(match name {
            "zeros_like" => {
                let v = self.eval(&args[0])?;
                self.zeros_of(args[0].ty(), &v)
            }
            "clone" | "detach" => {
                let v = self.eval(&args[0])?;
                self.clone_of(args[0].ty(), &v)
            }
            "full_like" => {
                let x = self.tensor_of(&args[0])?;
                let v = num::norm(elem_of(t), self.eval_scalar(&args[1])?);
                Value::T(Tensor::filled(x.dims.clone(), v))
            }
            "reshape" => {
                let x = self.tensor_of(&args[0])?;
                let view = t.as_tensor().unwrap().2 == Storage::View;
                if view && !x.is_contiguous() {
                    return fail("reshape needs a contiguous tensor (use clone first) (0 vs 0)");
                }
                let x = if x.is_contiguous() { x } else { x.copy() };
                let req = self.dims_of(&args[1..])?;
                let total = x.numel() as i64;
                let mut known = 1i64;
                let mut infer = None;
                for (k, &d) in req.iter().enumerate() {
                    if d == -1 && infer.is_none() {
                        infer = Some(k);
                    } else if d <= 0 {
                        return fail(format!("reshape dimensions must be > 0 (or one -1) ({d} vs 0)"));
                    } else {
                        known *= d;
                    }
                }
                let mut dims: Vec<usize> = req.iter().map(|d| *d as usize).collect();
                if let Some(k) = infer {
                    if known == 0 || total % known != 0 {
                        return fail(format!("reshape cannot infer a dimension ({total} vs {known})"));
                    }
                    dims[k] = (total / known) as usize;
                    known *= total / known;
                }
                if known != total {
                    return fail(format!("reshape changes the number of elements ({known} vs {total})"));
                }
                let strides = contiguous_strides(&dims);
                Value::T(Tensor { buf: x.buf, off: x.off, dims, strides })
            }
            "numel" => {
                let v = self.eval(&args[0])?;
                let n = match &v {
                    Value::T(x) => x.numel(),
                    _ => {
                        let mut leaves = Vec::new();
                        self.float_leaves(args[0].ty(), &v, None, &mut leaves)?;
                        leaves.iter().map(|l| l.1.numel()).sum()
                    }
                };
                Value::S(Scalar::I(n as i64))
            }
            "flatten" => {
                let v = self.eval(&args[0])?;
                let mut leaves = Vec::new();
                match &v {
                    Value::T(x) => leaves.push((elem_of(args[0].ty()), x.clone(), None)),
                    _ => self.float_leaves(args[0].ty(), &v, None, &mut leaves)?,
                }
                let data: Vec<Scalar> = leaves.iter().flat_map(|l| l.1.to_vec()).map(|s| Scalar::F(s.f() as f32 as f64)).collect();
                Value::T(Tensor::from_vec(vec![data.len()], data))
            }
            "unflatten" => {
                let loc = self.place(&args[0])?;
                let flat = self.tensor_of(&args[1])?.to_vec();
                let v = loc.read()?;
                let mut leaves = Vec::new();
                match &v {
                    Value::T(x) => leaves.push((elem_of(args[0].ty()), x.clone(), None)),
                    _ => self.float_leaves(args[0].ty(), &v, Some(loc), &mut leaves)?,
                }
                let need: usize = leaves.iter().map(|l| l.1.numel()).sum();
                if flat.len() != need {
                    return fail(format!("unflatten size mismatch ({} vs {need})", flat.len()));
                }
                let mut pos = 0;
                for (lt, x, l) in leaves {
                    match l {
                        Some(l) => l.write(Value::S(Scalar::F(num::round_f(lt, flat[pos].f()))))?,
                        None => {
                            let mut b = x.buf.borrow_mut();
                            for (k, p) in x.offsets().into_iter().enumerate() {
                                b[p] = Scalar::F(num::round_f(lt, flat[pos + k].f()));
                            }
                        }
                    }
                    pos += x.numel();
                }
                Value::Void
            }
            "resize" => {
                let loc = self.place(&args[0])?;
                let old = self.tensor_of(&args[0])?.to_vec();
                let dims: Vec<usize> = self.dims_of(&args[1..])?.into_iter().map(|d| d.max(0) as usize).collect();
                let elem = elem_of(args[0].ty());
                let mut fresh = Tensor::filled(dims, Scalar::zero(elem));
                let n = fresh.numel().min(old.len());
                fresh.buf.borrow_mut()[..n].copy_from_slice(&old[..n]);
                fresh.off = 0;
                loc.write(Value::T(fresh))?;
                Value::Void
            }
            "bytes" => bytes_tensor(str_arg(self, &args[0])?.as_bytes()),
            "read_file" => {
                let p = str_arg(self, &args[0])?;
                let p = self.map_path(&p);
                bytes_tensor(&std::fs::read(p).unwrap_or_default())
            }
            "write_file" => {
                let p = str_arg(self, &args[0])?;
                let p = self.map_path(&p);
                let x = self.tensor_of(&args[1])?;
                let elem = elem_of(args[1].ty());
                let mut out = Vec::new();
                for s in x.to_vec() {
                    if elem == Type::BOOL {
                        out.push(u8::from(s.b()));
                    } else {
                        encode(elem, s, &mut out);
                    }
                }
                Value::S(Scalar::B(std::fs::write(p, out).is_ok()))
            }
            "print_text" => {
                let b: Vec<u8> = self.tensor_of(&args[0])?.to_vec().iter().map(|s| s.i() as u8).collect();
                self.emit_bytes(&b)?;
                Value::Void
            }
            "to_bits" => {
                let at = args[0].ty();
                let s = self.eval_scalar(&args[0])?;
                let bits = match at {
                    Type::F64 => s.f().to_bits() as i64,
                    Type::F32 => (s.f() as f32).to_bits() as i64,
                    Type::F16 => f16_bits(s.f()) as i64,
                    Type::BF16 => ((s.f() as f32).to_bits() >> 16) as i64,
                    _ => s.i(),
                };
                Value::S(Scalar::I(num::wrap(t, bits)))
            }
            "from_bits" => {
                let raw = self.eval_scalar(&args[0])?.i();
                Value::S(match t {
                    Type::F64 => Scalar::F(f64::from_bits(raw as u64)),
                    Type::F32 => Scalar::F(f32::from_bits(raw as u32) as f64),
                    Type::F16 => Scalar::F(f16_value(raw as u16)),
                    Type::BF16 => Scalar::F(f32::from_bits((raw as u32) << 16) as f64),
                    _ => Scalar::I(num::wrap(t, raw)),
                })
            }
            "__tape_push" => {
                let v = self.init_value(args[0].ty(), &args[0])?;
                self.tape.push(v);
                Value::Void
            }
            "__tape_pop" => match self.tape.pop() {
                Some(v) => v,
                None => return fail("autodiff tape underflow (0 vs 0)"),
            },
            "__tape_len" => Value::S(Scalar::I(self.tape.len() as i64)),
            _ => {
                self.tape.clear();
                Value::Void
            }
        }))
    }
}
