//! Forward mode. `__jvp_f_M(params..., __t_p for each masked p) -> R` runs `f` with a
//! tangent `__t_x` beside every active value, returns the primal result and pushes the
//! result's tangent on the tape (the caller pops it right after the call). Tape traffic
//! of the code being differentiated carries tangents too: each pushed float value is
//! followed by its tangent, and each pop takes the tangent first. Applied to the
//! generated `grad` wrapper, this gives Hessian-vector products (forward-over-reverse).
//! Tangent rules of builtin calls are in `tangent.rs`.

use super::prep::{is_place, root};
use super::print::{self, deref, ty};
use super::rev::place_as;
use super::{mask_text, Ctx, Job};
use crate::ast::{BinOp, Expr, ExprKind, FnDecl, Stmt, UnOp};
use crate::diagnostics::{err, Result};
use crate::sema::owned;
use crate::types::{Storage, Type};
use std::collections::HashSet;
use std::rc::Rc;

pub struct Fw {
    pub tans: HashSet<String>,
    ret: Type,
}

fn is_view(t: Type) -> bool {
    matches!(t.as_tensor(), Some((_, _, Storage::View)))
}

fn is_call(e: &Expr, name: &str) -> bool {
    matches!(&e.kind, ExprKind::Call(n, _) if n == name)
}

fn is_ident(s: &str) -> bool {
    s.chars().all(|c| c.is_alphanumeric() || c == '_')
}

fn same_shape(a: Type, b: Type) -> bool {
    a.as_tensor().map(|(_, d, _)| d) == b.as_tensor().map(|(_, d, _)| d)
}

/// Sum of the non-zero tangent terms (`None`: all zero).
pub fn terms(ts: Vec<Option<String>>) -> Option<String> {
    let ts: Vec<String> = ts.into_iter().flatten().collect();
    match ts.len() {
        0 => None,
        1 => Some(ts[0].clone()),
        _ => Some(format!("({})", ts.join(" + "))),
    }
}

impl Ctx<'_> {
    fn prepare_fwd(&mut self, name: &str) -> Result<Rc<FnDecl>> {
        let key = format!("jvp {name}");
        if let Some(p) = self.prepared.get(&key) {
            return Ok(p.clone());
        }
        let f = self.func(name);
        if f.kernel {
            return err(format!("`{name}` is a kernel and cannot be differentiated"), f.span);
        }
        let mut g = f.clone();
        g.body = self.hoist(std::mem::take(&mut g.body));
        let rc = Rc::new(g);
        self.prepared.insert(key, rc.clone());
        Ok(rc)
    }

    fn pushes(&self, t: Type) -> bool {
        t != Type::VOID && self.is_data(t) && self.has_float_leaves(t)
    }

    pub(super) fn gen_jvp(&mut self, name: &str, mask: &[bool]) -> Result<()> {
        let f = self.prepare_fwd(name)?;
        let mut sig: Vec<String> = f.params.iter().map(|p| format!("{}: {}", p.name, ty(p.resolved.unwrap()))).collect();
        for (p, m) in f.params.iter().zip(mask) {
            if *m {
                let t = p.resolved.unwrap();
                let tt = match t.as_ref() {
                    Some((i, m)) => format!("&{}{}", if m { "mut " } else { "" }, ty(owned(i))),
                    None => ty(owned(t)),
                };
                sig.push(format!("__t_{}: {tt}", p.name));
            }
        }
        self.line(0, &format!("fn __jvp_{name}_{}({}){} {{", mask_text(mask), sig.join(", "), Self::ret_suffix(&f)));
        let mut w = Fw { tans: self.activity(&f, mask, true), ret: f.ret_resolved.unwrap_or(Type::VOID) };
        self.fw_body(&mut w, &f.body, 1)?;
        self.line(0, "}\n");
        Ok(())
    }

    pub(super) fn zero_of(&mut self, w: &mut Fw, e: &Expr, ind: usize) -> Result<String> {
        let t = e.ty();
        Ok(match &e.kind {
            ExprKind::StructLit(..) | ExprKind::ArrayLit(_) => self.tan_lit(w, e, ind, true)?.unwrap(),
            _ if t.is_tensor() || t.as_struct().is_some() => format!("zeros_like({})", print::expr(e)),
            _ => "0.0".into(),
        })
    }

    pub(super) fn tan_value(&mut self, w: &mut Fw, e: &Expr, ind: usize) -> Result<String> {
        match self.tan(w, e, ind)? {
            Some(t) => Ok(t),
            None => self.zero_of(w, e, ind),
        }
    }

    fn fw_stmt(&mut self, w: &mut Fw, s: &Stmt, ind: usize) -> Result<()> {
        self.origin = Some(s.span());
        match s {
            Stmt::Decl { name, mutable, resolved, init, .. } => {
                let t = resolved.unwrap();
                let kw = if *mutable { "var" } else { "let" };
                let annot = if is_view(t) { String::new() } else { format!(": {}", ty(t)) };
                let has_t = w.tans.contains(name) && self.has_float_leaves(t);
                match init {
                    Some(e) if is_call(e, "__tape_pop") => {
                        if self.has_float_leaves(t) {
                            self.line(ind, &format!("var __t_{name}: {} = __tape_pop();", ty(owned(t))));
                            w.tans.insert(name.clone());
                        }
                        self.line(ind, &format!("{kw} {name}{annot} = __tape_pop();"));
                    }
                    Some(e) if self.user_call(e).is_some() => {
                        let c = self.fw_call(w, e, ind)?;
                        self.line(ind, &format!("{kw} {name}{annot} = {c};"));
                        if self.pushes(e.ty()) {
                            self.line(ind, &format!("var __t_{name}: {} = __tape_pop();", ty(owned(e.ty()))));
                            w.tans.insert(name.clone());
                        }
                    }
                    Some(e) => {
                        if has_t {
                            let tv = self.tan_value(w, e, ind)?;
                            self.line(ind, &format!("{kw} __t_{name}{annot} = {tv};"));
                        }
                        self.line(ind, &format!("{kw} {name}{annot} = {};", print::expr(e)));
                    }
                    None => {
                        if has_t {
                            self.line(ind, &format!("{kw} __t_{name}{annot};"));
                        }
                        self.line(ind, &format!("{kw} {name}{annot};"));
                    }
                }
            }
            Stmt::Assign { target, op, value, .. } => {
                let tt = target.ty();
                let has_t = root(target).is_some_and(|r| w.tans.contains(r)) && self.has_float_leaves(tt);
                let tp = if has_t { place_as(target, "__t_") } else { String::new() };
                if op.is_none() && self.user_call(value).is_some() {
                    let c = self.fw_call(w, value, ind)?;
                    self.line(ind, &format!("{} = {c};", print::expr(target)));
                    if self.pushes(value.ty()) {
                        let q = self.fresh("tq");
                        self.line(ind, &format!("let {q}: {} = __tape_pop();", ty(owned(value.ty()))));
                        if has_t {
                            self.line(ind, &format!("{tp} = {q};"));
                        }
                    }
                    return Ok(());
                }
                if !has_t {
                    return self.copy_stmt(s, ind);
                }
                let additive = matches!(op, Some(BinOp::Add | BinOp::Sub));
                let (tv, qt) = if op.is_none() || additive {
                    (self.tan_value(w, value, ind)?, value.ty())
                } else {
                    let k = ExprKind::Binary(op.unwrap(), Box::new(target.clone()), Box::new(value.clone()));
                    let synth = Expr { kind: k, span: value.span, ty: Some(owned(tt)) };
                    (self.tan_value(w, &synth, ind)?, owned(tt))
                };
                let tv = if is_ident(&tv) && self.is_move_only(qt) { format!("clone({tv})") } else { tv };
                let q = self.fresh("tq");
                self.line(ind, &format!("let {q}: {} = {tv};", ty(owned(qt))));
                self.copy_stmt(s, ind)?;
                let o = if additive { op.unwrap().symbol() } else { "" };
                self.line(ind, &format!("{tp} {o}= {q};"));
            }
            Stmt::Expr(e) if self.user_call(e).is_some() => {
                let c = self.fw_call(w, e, ind)?;
                self.line(ind, &format!("{c};"));
                if self.pushes(e.ty()) {
                    let q = self.fresh("tq");
                    self.line(ind, &format!("let {q}: {} = __tape_pop();", ty(owned(e.ty()))));
                }
            }
            Stmt::Expr(e) if is_call(e, "__tape_push") => {
                let ExprKind::Call(_, args) = &e.kind else { unreachable!() };
                let v = &args[0];
                if !self.has_float_leaves(v.ty()) {
                    return self.copy_stmt(s, ind);
                }
                let q = self.fresh("tq");
                let tv = self.tan_value(w, v, ind)?;
                self.line(ind, &format!("let {q}: {} = {tv};", ty(owned(v.ty()))));
                self.copy_stmt(s, ind)?;
                self.line(ind, &format!("__tape_push({q});"));
            }
            Stmt::Expr(e) if is_call(e, "unflatten") => {
                let ExprKind::Call(_, args) = &e.kind else { unreachable!() };
                let tracked = root(&args[0]).is_some_and(|r| w.tans.contains(r));
                let tv = if tracked { Some(self.tan_value(w, &args[1], ind)?) } else { None };
                self.copy_stmt(s, ind)?;
                if let Some(tv) = tv {
                    self.line(ind, &format!("unflatten({}, {tv});", place_as(&args[0], "__t_")));
                }
            }
            Stmt::If { cond, then, els, .. } => {
                self.line(ind, &format!("if {} {{", print::expr(cond)));
                self.fw_body(w, then, ind + 1)?;
                if let Some(e) = els {
                    self.line(ind, "} else {");
                    self.fw_body(w, e, ind + 1)?;
                }
                self.line(ind, "}");
            }
            Stmt::While { cond, body, .. } => {
                self.line(ind, &format!("while {} {{", print::expr(cond)));
                self.fw_body(w, body, ind + 1)?;
                self.line(ind, "}");
            }
            Stmt::For(l) => {
                self.line(ind, &format!("for {} in {}..{} {{", l.var, print::expr(&l.start), print::expr(&l.end)));
                self.fw_body(w, &l.body, ind + 1)?;
                self.line(ind, "}");
            }
            Stmt::Block(b, _) => {
                self.line(ind, "{");
                self.fw_body(w, b, ind + 1)?;
                self.line(ind, "}");
            }
            Stmt::Return(Some(e), _) if self.pushes(w.ret) => {
                let q = self.fresh("tq");
                let tv = self.tan_value(w, e, ind)?;
                self.line(ind, &format!("let {q}: {} = {tv};", ty(owned(w.ret))));
                self.line(ind, &format!("__tape_push({q});"));
                self.line(ind, &format!("return {};", print::expr(e)));
            }
            Stmt::Launch { span, .. } => return err("`launch` cannot be differentiated", *span),
            _ => self.copy_stmt(s, ind)?,
        }
        Ok(())
    }

    fn fw_body(&mut self, w: &mut Fw, body: &[Stmt], ind: usize) -> Result<()> {
        body.iter().try_for_each(|s| self.fw_stmt(w, s, ind))
    }

    fn copy_stmt(&mut self, s: &Stmt, ind: usize) -> Result<()> {
        let mut out = String::new();
        print::stmt(s, ind, &mut out);
        self.raw(&out);
        Ok(())
    }

    /// `__jvp_g_M(args..., tangents...)` for a user call (every `&mut` float
    /// parameter carries a tangent: the callee may pop tangents into it).
    fn fw_call(&mut self, w: &mut Fw, e: &Expr, ind: usize) -> Result<String> {
        let (name, args) = self.user_call(e).unwrap();
        let g = self.func(name);
        let (mut mask, mut targs) = (Vec::new(), Vec::new());
        for (a, p) in args.iter().zip(&g.params) {
            let pt = p.resolved.unwrap();
            let float = self.has_float_leaves(deref(pt));
            let mutref = pt.as_ref().is_some_and(|(_, m)| m);
            let t = if float && !mutref { self.tan(w, a, ind)? } else { None };
            let on = float && (t.is_some() || mutref);
            mask.push(on);
            if !on {
                continue;
            }
            if !mutref {
                targs.push(t.unwrap());
            } else if root(a).is_some_and(|r| w.tans.contains(r)) {
                targs.push(place_as(a, "__t_"));
            } else {
                let z = self.fresh("tz");
                let zero = self.zero_of(w, a, ind)?;
                self.line(ind, &format!("var {z}: {} = {zero};", ty(owned(a.ty()))));
                targs.push(z);
            }
        }
        self.want(Job::Jvp(name.to_string(), mask.clone()));
        let mut all: Vec<String> = args.iter().map(print::expr).collect();
        all.extend(targs);
        Ok(format!("__jvp_{name}_{}({})", mask_text(&mask), all.join(", ")))
    }

    /// Tangent of `e` as source text, or `None` where it is zero.
    pub(super) fn tan(&mut self, w: &mut Fw, e: &Expr, ind: usize) -> Result<Option<String>> {
        let et = e.ty();
        if !self.has_float_leaves(et) {
            return Ok(None);
        }
        let p = print::expr;
        Ok(match &e.kind {
            ExprKind::Var(n) => w.tans.contains(n).then(|| format!("__t_{n}")),
            ExprKind::Field(..) | ExprKind::Index(..) if is_place(e) => {
                root(e).is_some_and(|r| w.tans.contains(r)).then(|| place_as(e, "__t_"))
            }
            ExprKind::Field(b, f) => self.tan(w, b, ind)?.map(|t| format!("{}.{f}", self.bind(b.ty(), t, ind))),
            ExprKind::Index(b, _) => match self.tan(w, b, ind)? {
                Some(t) => {
                    let n = self.bind(b.ty(), t, ind);
                    Some(format!("{n}{}", &p(e)[p(b).len()..]))
                }
                None => None,
            },
            ExprKind::Unary(UnOp::Neg, x) => self.tan(w, x, ind)?.map(|t| format!("(-{t})")),
            ExprKind::Cast(x, _) => {
                let to = et.as_tensor().map(|(el, _, _)| el).unwrap_or(et);
                self.tan(w, x, ind)?.map(|t| format!("({t} as {to})"))
            }
            ExprKind::Binary(op, a, b) => {
                let (ta, tb) = (self.tan(w, a, ind)?, self.tan(w, b, ind)?);
                let (pa, pb) = (p(a), p(b));
                match op {
                    BinOp::Add | BinOp::Sub => {
                        let s = op.symbol();
                        match (ta, tb) {
                            (None, None) => None,
                            (Some(x), Some(y)) => Some(format!("({x} {s} {y})")),
                            (Some(x), None) if same_shape(a.ty(), et) => Some(x),
                            (Some(x), None) => Some(format!("({x} + zeros_like({pb}))")),
                            (None, Some(y)) if same_shape(b.ty(), et) => {
                                Some(if *op == BinOp::Add { y } else { format!("(-{y})") })
                            }
                            (None, Some(y)) => Some(format!("(zeros_like({pa}) {s} {y})")),
                        }
                    }
                    BinOp::Mul => terms(vec![ta.map(|x| format!("({x} * {pb})")), tb.map(|y| format!("({pa} * {y})"))]),
                    BinOp::Div => terms(vec![
                        ta.map(|x| format!("({x} / {pb})")),
                        tb.map(|y| format!("(-(({pa} * {y}) / ({pb} * {pb})))")),
                    ]),
                    BinOp::MatMul => terms(vec![ta.map(|x| format!("({x} @ {pb})")), tb.map(|y| format!("({pa} @ {y})"))]),
                    _ => return err(format!("operator `{}` cannot be differentiated", op.symbol()), e.span),
                }
            }
            ExprKind::Call(name, args) => self.tan_call(w, e, name, args, ind)?,
            ExprKind::StructLit(..) | ExprKind::ArrayLit(_) => self.tan_lit(w, e, ind, false)?,
            _ => None,
        })
    }

    /// Tangent of a struct or array literal (`force`: also when every part is zero).
    fn tan_lit(&mut self, w: &mut Fw, e: &Expr, ind: usize, force: bool) -> Result<Option<String>> {
        let mut any = false;
        let text = match &e.kind {
            ExprKind::StructLit(n, fs) => {
                let mut parts = Vec::new();
                for (f, x) in fs {
                    let v = if self.has_float_leaves(x.ty()) {
                        let t = self.tan(w, x, ind)?;
                        any |= t.is_some();
                        match t {
                            Some(t) => t,
                            None => self.zero_of(w, x, ind)?,
                        }
                    } else if self.is_move_only(x.ty()) {
                        format!("clone({})", print::expr(x))
                    } else {
                        print::expr(x)
                    };
                    parts.push(format!("{f}: {v}"));
                }
                format!("{n} {{ {} }}", parts.join(", "))
            }
            ExprKind::ArrayLit(items) => {
                let mut parts = Vec::new();
                for x in items {
                    let t = self.tan(w, x, ind)?;
                    any |= t.is_some();
                    parts.push(t.unwrap_or_else(|| "0.0".into()));
                }
                let n = self.fresh("tl");
                self.line(ind, &format!("let {n}: {} = [{}];", ty(e.ty()), parts.join(", ")));
                n
            }
            _ => unreachable!(),
        };
        Ok((any || force).then_some(text))
    }
}
