//! Calls: user functions, kernel launches (run sequentially, block by block), scalar /
//! atomic / GPU builtins and the few `extern "C"` functions the interpreter provides.

use super::expr::{is_place, vec_op};
use super::num;
use super::value::{buf, cell, Loc, Ptr, Scalar, Value};
use super::{fail, Flow, Interp, KCtx, Stop, MAX_DEPTH, R};
use crate::ast::{BinOp, Expr, FnDecl};
use crate::types::Type;

impl<'p> Interp<'p> {
    pub(super) fn call(&mut self, name: &str, args: &'p [Expr], e: &'p Expr) -> R<Value> {
        if let Some(&f) = self.fns.get(name) {
            let mut locs = Vec::with_capacity(args.len());
            for (p, a) in f.params.iter().zip(args) {
                let pt = p.resolved.unwrap();
                locs.push(match pt.as_ref() {
                    Some((inner, _)) if inner.is_tensor() => cell(Value::T(self.tensor_of(a)?)),
                    Some(_) if is_place(a) => self.place(a)?,
                    Some(_) => cell(self.eval(a)?),
                    None => cell(self.init_value(pt, a)?),
                });
            }
            return self.invoke(f, locs);
        }
        if self.externs.contains_key(name) {
            let mut vals = Vec::with_capacity(args.len());
            for a in args {
                vals.push(self.eval(a)?);
            }
            return extern_call(name, &vals, e.ty());
        }
        if let Some(v) = self.tensor_builtin(name, args, e)? {
            return Ok(v);
        }
        if let Some(v) = self.ext_builtin(name, args, e)? {
            return Ok(v);
        }
        if let Some(v) = self.model_builtin(name, args, e)? {
            return Ok(v);
        }
        if let Some(v) = self.sys_builtin(name, args)? {
            return Ok(v);
        }
        let t = e.ty();
        let k = || self.kctx.ok_or_else(|| Stop::Error("only available inside kernels".into(), None));
        Ok(match name {
            "now" => Value::S(Scalar::F(self.start.elapsed().as_secs_f64())),
            "threads" => Value::S(Scalar::I(std::thread::available_parallelism().map_or(1, |n| n.get()) as i64)),
            "exit" => return Err(Stop::Exit(self.eval_scalar(&args[0])?.i() as i32)),
            "cstr" => {
                let Value::Str(s) = self.eval(&args[0])? else { return fail("cstr needs a string") };
                let mut bytes: Vec<Scalar> = s.bytes().map(|b| Scalar::I(b as i64)).collect();
                bytes.push(Scalar::I(0));
                Value::Ptr(Ptr::At(Loc::Elem(buf(bytes), 0), 0))
            }
            "mmio_sim" => {
                let n = self.eval_scalar(&args[0])?.i();
                if !(0..=4096).contains(&n) {
                    return fail(format!("mmio_sim supports up to 4096 registers ({n} vs 4096)"));
                }
                let regs = self.mmio.get_or_insert_with(|| buf(vec![Scalar::I(0); 4096])).clone();
                Value::Ptr(Ptr::At(Loc::Elem(regs, 0), 0))
            }
            "abs" => {
                let x = self.eval_scalar(&args[0])?;
                let neg = if t.is_float() { x.f().is_sign_negative() } else { num::binop(BinOp::Lt, t, x, Scalar::zero(t))?.b() };
                Value::S(if neg { num::neg(t, x) } else { x })
            }
            "min" | "max" => {
                let (a, b) = (self.eval_scalar(&args[0])?, self.eval_scalar(&args[1])?);
                let pick_b = if name == "min" { num::binop(BinOp::Lt, t, b, a)? } else { num::binop(BinOp::Lt, t, a, b)? };
                Value::S(if pick_b.b() { b } else { a })
            }
            "fma" => {
                let (a, b, c) = (self.eval(&args[0])?, self.eval(&args[1])?, self.eval(&args[2])?);
                match (a, b, c) {
                    (Value::S(a), Value::S(b), Value::S(c)) => Value::S(num::fma(t, a, b, c)),
                    (Value::Vector(a), b, c) => {
                        let elem = t.as_vec().unwrap().0;
                        let prod = vec_op(BinOp::Mul, elem, a, b)?;
                        Value::Vector(vec_op(BinOp::Add, elem, prod, c)?)
                    }
                    _ => return fail("unsupported fma operands"),
                }
            }
            "atomic_load" => self.place(&args[0])?.read()?,
            "atomic_store" | "atomic_add" | "atomic_sub" | "atomic_cas" => return self.atomic(name, args),
            "global_id" => {
                let k = k()?;
                Value::S(Scalar::I(k.block * k.bdim + k.thread))
            }
            "thread_id" => Value::S(Scalar::I(k()?.thread)),
            "block_id" => Value::S(Scalar::I(k()?.block)),
            "block_dim" => Value::S(Scalar::I(k()?.bdim)),
            "grid_dim" => Value::S(Scalar::I(k()?.gdim)),
            "device_alloc" => {
                let n = self.eval_scalar(&args[0])?.i();
                if n < 0 {
                    return fail("negative device buffer size");
                }
                Value::Dev(buf(vec![Scalar::zero(t.as_device().unwrap()); n as usize]))
            }
            "to_device" | "to_host" => {
                let (dev_i, host_i) = if name == "to_device" { (0, 1) } else { (1, 0) };
                let Value::Dev(d) = self.eval(&args[dev_i])? else { return fail("expected a device buffer") };
                let x = self.tensor_of(&args[host_i])?;
                let (n, len) = (x.numel(), d.borrow().len());
                if n > len {
                    return fail(format!("tensor is larger than the device buffer ({n} vs {len})"));
                }
                if name == "to_device" {
                    let vals = x.to_vec();
                    d.borrow_mut()[..n].copy_from_slice(&vals);
                } else {
                    let vals: Vec<Scalar> = d.borrow()[..n].to_vec();
                    let mut b = x.buf.borrow_mut();
                    for (pos, v) in x.offsets().into_iter().zip(vals) {
                        b[pos] = v;
                    }
                }
                Value::Void
            }
            _ if crate::sema::UNARY_MATH.contains(&name) => {
                let x = self.eval_scalar(&args[0])?.f();
                Value::S(Scalar::F(num::math(name, t, x)))
            }
            _ => return fail(format!("unknown function `{name}`")),
        })
    }

    fn atomic(&mut self, name: &str, args: &'p [Expr]) -> R<Value> {
        let inner = args[0].ty().as_atomic().unwrap();
        let loc = self.place(&args[0])?;
        let old = loc.read()?.scalar()?;
        let v = self.eval_scalar(&args[1])?;
        match name {
            "atomic_store" => {
                loc.write(Value::S(v))?;
                Ok(Value::Void)
            }
            "atomic_cas" => {
                let desired = self.eval_scalar(&args[2])?;
                let hit = num::binop(BinOp::Eq, inner, old, v)?.b();
                if hit {
                    loc.write(Value::S(desired))?;
                }
                Ok(Value::S(Scalar::B(hit)))
            }
            _ => {
                let op = if name == "atomic_add" { BinOp::Add } else { BinOp::Sub };
                loc.write(Value::S(num::binop(op, inner, old, v)?))?;
                Ok(Value::S(old))
            }
        }
    }

    /// Runs a function body with its parameters bound to `locs`.
    pub(super) fn invoke(&mut self, f: &'p FnDecl, locs: Vec<Loc>) -> R<Value> {
        if self.depth >= MAX_DEPTH {
            return fail(format!("stack overflow (more than {MAX_DEPTH} nested calls)"));
        }
        self.tick()?;
        // Named dimensions shared by parameters must agree (`[B, D]`, see sema/dims.rs).
        for &(d, (pi, pk), (qi, qk)) in &f.dim_checks {
            let (a, b) = (locs[pi].read()?.tensor()?.dims[pk], locs[qi].read()?.tensor()?.dims[qk]);
            if a != b {
                let (x, y) = (&f.params[pi].name, &f.params[qi].name);
                return Err(Stop::Error(format!("dimension `{d}` differs between `{x}` and `{y}` ({a} vs {b})"), Some(f.span)));
            }
        }
        let (saved_base, saved_fn, mark) = (self.base, self.current, self.env.len());
        self.base = mark;
        self.current = Some(f);
        self.depth += 1;
        for (p, loc) in f.params.iter().zip(locs) {
            self.env.push((p.name.as_str(), loc));
        }
        let timed = !f.kernel && self.prof.is_some();
        if timed {
            self.prof.as_mut().unwrap().enter();
        }
        let flow = self.block(&f.body);
        if timed {
            self.prof.as_mut().unwrap().leave(f);
        }
        self.depth -= 1;
        self.env.truncate(mark);
        self.base = saved_base;
        self.current = saved_fn;
        Ok(match flow? {
            Flow::Return(v) => v,
            _ => Value::Void,
        })
    }

    /// `launch k[grid, block](args)`: every block, every thread, in order.
    pub(super) fn launch(&mut self, kernel: &str, grid: &'p Expr, block: &'p Expr, args: &'p [Expr]) -> R<()> {
        let f = self.fns[kernel];
        let (g, b) = (self.eval_scalar(grid)?.i(), self.eval_scalar(block)?.i());
        if g <= 0 || b <= 0 {
            return fail(format!("launch needs a positive grid and block size ({g} vs {b})"));
        }
        let mut vals = Vec::with_capacity(args.len());
        for (p, a) in f.params.iter().zip(args) {
            let pt = p.resolved.unwrap();
            vals.push(if pt.as_device().is_some() { self.eval(a)? } else { self.init_value(pt, a)? });
        }
        for blk in 0..g {
            for th in 0..b {
                self.kctx = Some(KCtx { block: blk, thread: th, bdim: b, gdim: g });
                let r = self.invoke(f, vals.iter().cloned().map(cell).collect());
                if r.is_err() {
                    self.kctx = None;
                }
                r?;
            }
        }
        self.kctx = None;
        Ok(())
    }
}

/// The `extern "C"` functions available without a native toolchain.
fn extern_call(name: &str, args: &[Value], ret: Type) -> R<Value> {
    let f = |i: usize| args.get(i).and_then(|v| v.scalar().ok()).map_or(0.0, |s| s.f());
    let int = |i: usize| args.get(i).and_then(|v| v.scalar().ok()).map_or(0, |s| s.i());
    let x = match name {
        "strlen" => Scalar::I(match &args[0] {
            Value::Str(s) => s.find('\0').unwrap_or(s.len()) as i64,
            Value::Ptr(p) => {
                let mut n = 0;
                while p.target(n)?.read()?.scalar()?.i() != 0 {
                    n += 1;
                }
                n
            }
            _ => return fail("strlen needs a string"),
        }),
        "abs" | "labs" | "llabs" => Scalar::I(int(0).wrapping_abs()),
        "sqrt" | "sin" | "cos" | "tan" | "exp" | "log" | "log2" | "log10" | "fabs" | "floor" | "ceil" | "atan" | "cbrt" => {
            let v = f(0);
            Scalar::F(match name {
                "sqrt" => v.sqrt(),
                "sin" => v.sin(),
                "cos" => v.cos(),
                "tan" => v.tan(),
                "exp" => v.exp(),
                "log" => v.ln(),
                "log2" => v.log2(),
                "log10" => v.log10(),
                "fabs" => v.abs(),
                "floor" => v.floor(),
                "ceil" => v.ceil(),
                "atan" => v.atan(),
                _ => v.cbrt(),
            })
        }
        "pow" => Scalar::F(f(0).powf(f(1))),
        "atan2" => Scalar::F(f(0).atan2(f(1))),
        "fmod" => Scalar::F(f(0) % f(1)),
        _ => {
            return fail(format!(
                "extern \"C\" fn `{name}` is not available in the interpreter (built in: strlen, abs, labs, llabs and C math functions); compile with `c2c run` to call native code"
            ))
        }
    };
    Ok(if ret == Type::VOID { Value::Void } else { Value::S(num::norm(ret, x)) })
}
