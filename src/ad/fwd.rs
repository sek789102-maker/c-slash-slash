//! Forward sweep of reverse mode: `__fwd_f` runs `f` and records on the tape what the
//! reverse sweep (`rev.rs`) needs, following the protocol described there.

use super::print::{self, ty};
use super::prep::ends_with_return;
use super::rev::{block_locals, is_view, Exit};
use super::{Ctx, Job};
use crate::ast::{Expr, ExprKind, Stmt};
use crate::diagnostics::Result;
use crate::types::Type;

impl Ctx<'_> {

    pub(super) fn gen_fwd(&mut self, name: &str, plain: bool) -> Result<()> {
        if !plain && self.special_fwd(name)? {
            return Ok(());
        }
        let f = self.prepare(name)?;
        let out = if plain { format!("__cfwd_{name}") } else { format!("__fwd_{name}") };
        self.line(0, &format!("fn {out}{}{} {{", self.signature(&f), Self::ret_suffix(&f)));
        let mut exits = Vec::new();
        let locals = self.fn_locals(&f);
        self.fwd_block(&f.body, locals, &mut exits, 1, f.ret_resolved.unwrap_or(Type::VOID));
        self.line(0, "}\n");
        Ok(())
    }

    fn emit_exit(&mut self, exit: &Exit, ind: usize) {
        match exit {
            Exit::Locals(ls) => {
                for (n, t) in ls {
                    if self.is_data(*t) {
                        let v = if is_view(*t) { format!("clone({n})") } else { n.clone() };
                        self.line(ind, &format!("__tape_push({v});"));
                    }
                }
            }
            Exit::Flag(b) => self.line(ind, &format!("__tape_push({b});")),
        }
    }

    fn fwd_block(&mut self, body: &[Stmt], locals: Vec<(String, Type)>, exits: &mut Vec<Exit>, ind: usize, ret: Type) {
        exits.push(Exit::Locals(locals));
        for s in body {
            self.fwd_stmt(s, exits, ind, ret);
        }
        let exit = exits.pop().unwrap();
        if !ends_with_return(body) {
            self.emit_exit(&exit, ind);
        }
    }

    /// Prints `e` for the forward sweep: moves out of locals become copies (locals stay
    /// alive for the tape) when `consume` is set.
    pub(super) fn fwd_expr(&self, e: &Expr, consume: bool) -> String {
        match &e.kind {
            ExprKind::Var(n) if consume && self.is_move_only(e.ty()) => return format!("clone({n})"),
            ExprKind::Call(n, args) if self.fns.contains_key(n.as_str()) => {
                let f = self.func(n);
                let a: Vec<String> =
                    args.iter().zip(&f.params).map(|(a, p)| self.fwd_expr(a, p.resolved.unwrap().as_ref().is_none())).collect();
                return format!("{n}({})", a.join(", "));
            }
            ExprKind::StructLit(n, fs) => {
                let a: Vec<String> = fs.iter().map(|(f, x)| format!("{f}: {}", self.fwd_expr(x, true))).collect();
                return format!("{n} {{ {} }}", a.join(", "));
            }
            _ => {}
        }
        print::expr_with(e, &mut |sub| if std::ptr::eq(sub, e) { None } else { Some(self.fwd_expr(sub, false)) })
    }

    /// A whole-statement user call in the forward sweep: `__fwd_g(...)`.
    fn fwd_call(&mut self, e: &Expr) -> String {
        let ExprKind::Call(n, _) = &e.kind else { unreachable!() };
        self.want(Job::Fwd(n.clone()));
        format!("__fwd_{}", self.fwd_expr(e, false))
    }

    fn fwd_stmt(&mut self, s: &Stmt, exits: &mut Vec<Exit>, ind: usize, ret: Type) {
        self.origin = Some(s.span());
        match s {
            Stmt::Decl { name, mutable, resolved, init, .. } => {
                let t = resolved.unwrap();
                let kw = if *mutable { "var" } else { "let" };
                let annot = if is_view(t) { String::new() } else { format!(": {}", ty(t)) };
                match init {
                    Some(e) if self.user_call(e).is_some() => {
                        let c = self.fwd_call(e);
                        self.line(ind, &format!("{kw} {name}{annot} = {c};"));
                    }
                    Some(e) => self.line(ind, &format!("{kw} {name}{annot} = {};", self.fwd_expr(e, true))),
                    None => self.line(ind, &format!("{kw} {name}{annot};")),
                }
            }
            Stmt::Assign { target, op, value, .. } => {
                let t = print::expr(target);
                let save = if target.ty().is_tensor() || target.ty().as_struct().is_some() { format!("clone({t})") } else { t.clone() };
                self.line(ind, &format!("__tape_push({save});"));
                let o = op.map(|o| o.symbol()).unwrap_or("");
                let v = if op.is_none() && self.user_call(value).is_some() {
                    self.fwd_call(value)
                } else {
                    self.fwd_expr(value, op.is_none() && self.is_move_only(target.ty()))
                };
                self.line(ind, &format!("{t} {o}= {v};"));
            }
            Stmt::Expr(e) if self.user_call(e).is_some() => {
                let c = self.fwd_call(e);
                self.line(ind, &format!("{c};"));
            }
            Stmt::If { cond, then, els, .. } => {
                self.line(ind, &format!("if {} {{", print::expr(cond)));
                self.fwd_branch(then, true, exits, ind + 1, ret);
                self.line(ind, "} else {");
                self.fwd_branch(els.as_deref().unwrap_or(&[]), false, exits, ind + 1, ret);
                self.line(ind, "}");
            }
            Stmt::While { cond, body, .. } => {
                let n = self.fresh("n");
                self.line(ind, &format!("var {n}: i64 = 0;"));
                self.line(ind, &format!("while {} {{", print::expr(cond)));
                self.fwd_block(body, block_locals(body), exits, ind + 1, ret);
                self.line(ind + 1, &format!("{n} += 1;"));
                self.line(ind, "}");
                self.line(ind, &format!("__tape_push({n});"));
            }
            Stmt::For(l) => {
                let vt = ty(l.var_ty.unwrap());
                let (lo, hi) = (self.fresh("lo"), self.fresh("hi"));
                self.line(ind, &format!("let {lo}: {vt} = {};", print::expr(&l.start)));
                self.line(ind, &format!("let {hi}: {vt} = {};", print::expr(&l.end)));
                self.line(ind, &format!("for {} in {lo}..{hi} {{", l.var));
                self.fwd_block(&l.body, block_locals(&l.body), exits, ind + 1, ret);
                self.line(ind, "}");
                self.line(ind, &format!("__tape_push({lo});"));
                self.line(ind, &format!("__tape_push({hi});"));
            }
            Stmt::Block(b, _) => {
                self.line(ind, "{");
                self.fwd_block(b, block_locals(b), exits, ind + 1, ret);
                self.line(ind, "}");
            }
            Stmt::Return(v, _) => {
                let r = v.as_ref().map(|v| {
                    let n = self.fresh("ret");
                    self.line(ind, &format!("let {n}: {} = {};", ty(ret), self.fwd_expr(v, true)));
                    n
                });
                for exit in exits.iter().rev() {
                    self.emit_exit(exit, ind);
                }
                match r {
                    Some(n) => self.line(ind, &format!("return {n};")),
                    None => self.line(ind, "return;"),
                }
            }
            other => {
                let mut s = String::new();
                print::stmt(other, ind, &mut s);
                self.raw(&s);
            }
        }
    }

    fn fwd_branch(&mut self, body: &[Stmt], flag: bool, exits: &mut Vec<Exit>, ind: usize, ret: Type) {
        exits.push(Exit::Flag(flag));
        self.fwd_block(body, block_locals(body), exits, ind, ret);
        exits.pop();
        if !ends_with_return(body) {
            self.line(ind, &format!("__tape_push({flag});"));
        }
    }
}
