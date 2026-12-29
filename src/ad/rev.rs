//! Reverse mode: the forward sweep `__fwd_f` (the function plus tape records) and the
//! reverse sweep `__rev_f_<mask>` (tape pops and adjoint accumulation).
//!
//! Tape protocol, mirrored exactly by both sweeps: an assignment pushes the old value of
//! its target; `if` pushes the branch taken; `while` its trip count; `for` its bounds;
//! every block pushes its locals (and the function its by-value parameters) at exit.

use super::print::{self, deref, ty};
use super::prep::{is_place, reads, root};
use super::{mask_text, Ctx, Job};
use crate::ast::{Expr, ExprKind, FnDecl, Stmt};
use crate::diagnostics::Result;
use crate::sema::owned;
use crate::types::{Storage, Type};
use std::collections::HashSet;

pub enum Exit {
    Locals(Vec<(String, Type)>),
    Flag(bool),
}

pub fn is_view(t: Type) -> bool {
    matches!(t.as_tensor(), Some((_, _, Storage::View)))
}

/// Locals declared directly in a block (in order).
pub fn block_locals(body: &[Stmt]) -> Vec<(String, Type)> {
    body.iter()
        .filter_map(|s| match s {
            Stmt::Decl { name, resolved, .. } => Some((name.clone(), resolved.unwrap())),
            _ => None,
        })
        .collect()
}

impl Ctx<'_> {
    /// By-value parameters that live on the tape (data); the others are passed again.
    pub fn taped_param(&self, t: Type) -> bool {
        t.as_ref().is_none() && self.is_data(t)
    }

    pub(super) fn fn_locals(&self, f: &FnDecl) -> Vec<(String, Type)> {
        let mut l: Vec<(String, Type)> =
            f.params.iter().filter(|p| self.taped_param(p.resolved.unwrap())).map(|p| (p.name.clone(), p.resolved.unwrap())).collect();
        l.extend(block_locals(&f.body));
        l
    }

    pub(super) fn signature(&self, f: &FnDecl) -> String {
        let ps: Vec<String> = f.params.iter().map(|p| format!("{}: {}", p.name, ty(p.resolved.unwrap()))).collect();
        format!("({})", ps.join(", "))
    }

    pub(super) fn ret_suffix(f: &FnDecl) -> String {
        match f.ret_resolved {
            Some(t) if t != Type::VOID => format!(" -> {}", ty(t)),
            _ => String::new(),
        }
    }

    // ---- reverse sweep ---------------------------------------------------------------

    pub(super) fn gen_rev(&mut self, name: &str, mask: &[bool], plain: bool) -> Result<()> {
        if !plain && self.special_rev(name, mask)? {
            return Ok(());
        }
        let f = self.prepare(name)?;
        let active = self.activity(&f, mask, false);
        let sig = self.rev_params(&f, mask);
        let out = if plain { "__crev" } else { "__rev" };
        self.line(0, &format!("fn {out}_{name}_{}({}) {{", mask_text(mask), sig.join(", ")));
        let params: HashSet<String> = f.params.iter().map(|p| p.name.clone()).collect();
        let locals = self.fn_locals(&f);
        let mut r = RevState { active, params };
        self.rev_block(&mut r, &f.body, &locals, 1)?;
        self.line(0, "}\n");
        Ok(())
    }

    /// Reverse-sweep parameters: references and untaped values, the result adjoint
    /// `__b_ret`, and an `&mut` adjoint for every active parameter.
    pub(super) fn rev_params(&self, f: &FnDecl, mask: &[bool]) -> Vec<String> {
        let mut sig: Vec<String> = f
            .params
            .iter()
            .filter(|p| !self.taped_param(p.resolved.unwrap()))
            .map(|p| format!("{}: {}", p.name, ty(p.resolved.unwrap())))
            .collect();
        if let Some(rt) = f.ret_resolved.filter(|_| takes_ret_adjoint(f, mask)) {
            let by_ref = rt.is_tensor() || rt.as_struct().is_some();
            sig.push(format!("__b_ret: {}{}", if by_ref { "&" } else { "" }, ty(rt)));
        }
        for (p, m) in f.params.iter().zip(mask) {
            if *m {
                sig.push(format!("__b_{}: &mut {}", p.name, ty(owned(deref(p.resolved.unwrap())))));
            }
        }
        sig
    }

    fn rev_block(&mut self, r: &mut RevState, body: &[Stmt], locals: &[(String, Type)], ind: usize) -> Result<()> {
        for (n, t) in locals.iter().rev() {
            if self.is_data(*t) {
                self.line(ind, &format!("var {n}: {} = __tape_pop();", ty(owned(*t))));
            }
        }
        for (n, t) in locals {
            if r.active.contains(n) && !r.params.contains(n) {
                self.line(ind, &format!("var __b_{n}: {} = zeros_like({n});", ty(owned(*t))));
            }
        }
        for s in body.iter().rev() {
            self.rev_stmt(r, s, ind)?;
        }
        Ok(())
    }

    pub(super) fn is_active(&self, r: &RevState, e: &Expr) -> bool {
        if !self.has_float_leaves(e.ty()) {
            return false;
        }
        let mut v = Vec::new();
        reads(e, &mut v);
        v.iter().any(|n| r.active.contains(n))
    }

    fn rev_stmt(&mut self, r: &mut RevState, s: &Stmt, ind: usize) -> Result<()> {
        self.origin = Some(s.span());
        match s {
            Stmt::Decl { name, init: Some(e), resolved, .. } => {
                let bar = format!("__b_{name}");
                if self.user_call(e).is_some() {
                    let g = if r.active.contains(name) { bar } else { zero_of(name, resolved.unwrap()) };
                    self.rev_call(r, e, Some(g), ind)?;
                } else if r.active.contains(name) {
                    self.adj(r, e, &bar, ind)?;
                }
            }
            Stmt::Assign { target, op, value, .. } => {
                let tt = target.ty();
                let active = root(target).is_some_and(|n| r.active.contains(n)) && self.has_float_leaves(tt);
                let g = self.fresh("g");
                if active {
                    let bar = self.bar(target);
                    let src = if tt.is_tensor() || tt.as_struct().is_some() { format!("clone({bar})") } else { bar.clone() };
                    self.line(ind, &format!("let {g}: {} = {src};", ty(owned(tt))));
                    let zero = if tt.as_struct().is_some() { format!("zeros_like({bar})") } else { "0.0".into() };
                    self.line(ind, &format!("{bar} = {zero};"));
                }
                let rs = self.fresh("r");
                self.line(ind, &format!("let {rs}: {} = __tape_pop();", ty(owned(tt))));
                self.line(ind, &format!("{} = {rs};", print::expr(target)));
                if op.is_none() && self.user_call(value).is_some() {
                    let gg = if active { g } else { zero_of(&print::expr(target), tt) };
                    self.rev_call(r, value, Some(gg), ind)?;
                } else if active {
                    match op {
                        None => self.adj(r, value, &g, ind)?,
                        Some(o) => {
                            let k = ExprKind::Binary(*o, Box::new(target.clone()), Box::new(value.clone()));
                            let synth = Expr { kind: k, span: value.span, ty: Some(owned(tt)) };
                            self.adj(r, &synth, &g, ind)?;
                        }
                    }
                }
            }
            Stmt::Expr(e) if self.user_call(e).is_some() => self.rev_call(r, e, None, ind)?,
            Stmt::If { then, els, .. } => {
                let b = self.fresh("br");
                self.line(ind, &format!("let {b}: bool = __tape_pop();"));
                self.line(ind, &format!("if {b} {{"));
                self.rev_block(r, then, &block_locals(then), ind + 1)?;
                self.line(ind, "} else {");
                let e = els.as_deref().unwrap_or(&[]);
                self.rev_block(r, e, &block_locals(e), ind + 1)?;
                self.line(ind, "}");
            }
            Stmt::While { body, .. } => {
                let (n, k) = (self.fresh("n"), self.fresh("k"));
                self.line(ind, &format!("let {n}: i64 = __tape_pop();"));
                self.line(ind, &format!("for {k} in 0..{n} {{"));
                self.rev_block(r, body, &block_locals(body), ind + 1)?;
                self.line(ind, "}");
            }
            Stmt::For(l) => {
                let vt = ty(l.var_ty.unwrap());
                let (lo, hi, k) = (self.fresh("lo"), self.fresh("hi"), self.fresh("k"));
                self.line(ind, &format!("let {hi}: {vt} = __tape_pop();"));
                self.line(ind, &format!("let {lo}: {vt} = __tape_pop();"));
                self.line(ind, &format!("for {k} in 0..({hi} - {lo}) {{"));
                self.line(ind + 1, &format!("let {}: {vt} = {hi} - 1 - {k};", l.var));
                self.rev_block(r, &l.body, &block_locals(&l.body), ind + 1)?;
                self.line(ind, "}");
            }
            Stmt::Block(b, _) => {
                self.line(ind, "{");
                self.rev_block(r, b, &block_locals(b), ind + 1)?;
                self.line(ind, "}");
            }
            Stmt::Return(Some(v), _) if self.is_active(r, v) => self.adj(r, v, "__b_ret", ind)?,
            _ => {}
        }
        Ok(())
    }

    /// The adjoint place of a place expression: `__b_x.w[i, :]` for `x.w[i, :]`.
    pub(super) fn bar(&self, e: &Expr) -> String {
        place_as(e, "__b_")
    }

    /// Reverse of a whole-statement call `g(args)` (`gret`: adjoint of its result).
    fn rev_call(&mut self, r: &mut RevState, e: &Expr, gret: Option<String>, ind: usize) -> Result<()> {
        let ExprKind::Call(name, args) = &e.kind else { unreachable!() };
        let g = self.func(name);
        let mask: Vec<bool> = args
            .iter()
            .zip(&g.params)
            .map(|(a, p)| self.is_active(r, a) && self.has_float_leaves(deref(p.resolved.unwrap())))
            .collect();
        let mask = self.grow_mask(g, mask);
        self.want(Job::Rev(name.clone(), mask.clone()));
        let mut call_args = Vec::new();
        for (a, p) in args.iter().zip(&g.params) {
            if !self.taped_param(p.resolved.unwrap()) {
                call_args.push(print::expr(a));
            }
        }
        if takes_ret_adjoint(g, &mask) {
            call_args.push(gret.unwrap_or_else(|| "0.0".into()));
        }
        let mut after = Vec::new();
        for (a, m) in args.iter().zip(&mask) {
            if !*m {
                continue;
            }
            if is_place(a) {
                call_args.push(self.bar(a));
            } else {
                let tmp = self.fresh("a");
                self.line(ind, &format!("var {tmp}: {} = zeros_like({});", ty(owned(a.ty())), print::expr(a)));
                call_args.push(tmp.clone());
                after.push((a, tmp));
            }
        }
        self.line(ind, &format!("__rev_{name}_{}({});", mask_text(&mask), call_args.join(", ")));
        for (a, tmp) in after {
            self.adj(r, a, &tmp, ind)?;
        }
        Ok(())
    }
}

/// Whether the reverse sweep of `f` for `mask` takes the result adjoint `__b_ret`: not
/// when no argument is differentiated (the sweep then only pops the tape, and the result
/// may not even be a float, e.g. an `i64` size helper).
pub(super) fn takes_ret_adjoint(f: &FnDecl, mask: &[bool]) -> bool {
    f.ret_resolved.is_some_and(|t| t != Type::VOID) && mask.iter().any(|m| *m)
}

/// The companion place of `e` (`{prefix}x.w[i, :]` for `x.w[i, :]`).
pub fn place_as(e: &Expr, prefix: &str) -> String {
    match &e.kind {
        ExprKind::Var(n) => format!("{prefix}{n}"),
        ExprKind::Field(b, f) => format!("{}.{f}", place_as(b, prefix)),
        ExprKind::Index(b, _) => {
            let full = print::expr(e);
            let base = print::expr(b);
            format!("{}{}", place_as(b, prefix), &full[base.len()..])
        }
        _ => unreachable!("companion of a non-place"),
    }
}

/// Zero adjoint for the result of an inactive call stored in `place`.
fn zero_of(place: &str, t: Type) -> String {
    if t.is_tensor() || t.as_struct().is_some() {
        format!("zeros_like({place})")
    } else {
        "0.0".into()
    }
}

pub struct RevState {
    pub active: HashSet<String>,
    pub params: HashSet<String>,
}
