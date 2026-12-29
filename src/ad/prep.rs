//! Preparation of a typed function for differentiation: support checks, return lifting
//! (returns only in tail position), hoisting of user calls out of expressions into
//! temporaries, and activity analysis (which variables carry derivatives).

use super::Ctx;
use crate::ast::{Expr, ExprKind, FnDecl, IndexArg, Stmt, UnOp};
use crate::diagnostics::{err, Result};
use crate::token::Span;
use std::collections::HashSet;

/// Every variable read by `e` (including inside index arguments).
pub fn reads(e: &Expr, out: &mut Vec<String>) {
    match &e.kind {
        ExprKind::Var(n) => out.push(n.clone()),
        ExprKind::Field(b, _) | ExprKind::Unary(_, b) | ExprKind::Cast(b, _) => reads(b, out),
        ExprKind::Index(b, args) => {
            reads(b, out);
            for a in args {
                match a {
                    IndexArg::At(x) => reads(x, out),
                    IndexArg::Range(lo, hi) => lo.iter().chain(hi.iter()).for_each(|x| reads(x, out)),
                    IndexArg::Full => {}
                }
            }
        }
        ExprKind::Binary(_, l, r) => {
            reads(l, out);
            reads(r, out);
        }
        // `detach(x)` has no derivative: reading it does not make a value active.
        ExprKind::Call(n, _) if n == "detach" => {}
        ExprKind::Call(_, args) | ExprKind::ArrayLit(args) => args.iter().for_each(|a| reads(a, out)),
        ExprKind::StructLit(_, fs) => fs.iter().for_each(|(_, x)| reads(x, out)),
        _ => {}
    }
}

/// The variable at the root of a place (`x` in `x.w[i, :]`).
pub fn root(e: &Expr) -> Option<&str> {
    match &e.kind {
        ExprKind::Var(n) => Some(n),
        ExprKind::Field(b, _) | ExprKind::Index(b, _) => root(b),
        _ => None,
    }
}

pub fn is_place(e: &Expr) -> bool {
    matches!(e.kind, ExprKind::Var(_) | ExprKind::Field(..) | ExprKind::Index(..)) && root(e).is_some()
}

const MUTATING: &[&str] = &["resize", "unflatten", "load", "vstore", "to_host", "__tape_push", "__tape_pop"];

impl Ctx<'_> {
    /// Rejects constructs the transformation does not handle, pointing at user code.
    pub fn check_supported(&self, f: &FnDecl) -> Result<()> {
        if f.kernel {
            return err(format!("`{}` is a kernel and cannot be differentiated", f.name), f.span);
        }
        let mut views = HashSet::new();
        collect_views(&f.body, &mut views);
        self.check_stmts(&f.body, &f.name, 0, &views)
    }

    fn check_stmts(&self, body: &[Stmt], fname: &str, loops: usize, views: &HashSet<String>) -> Result<()> {
        let unsupported = |what: &str, span: Span| -> Result<()> {
            err(format!("{what} is not supported in differentiated functions (while differentiating `{fname}`)"), span)
        };
        for s in body {
            match s {
                Stmt::Break(sp) => return unsupported("`break`", *sp),
                Stmt::Continue(sp) => return unsupported("`continue`", *sp),
                Stmt::Return(_, sp) if loops > 0 => return unsupported("`return` inside a loop", *sp),
                Stmt::Launch { span, .. } => return unsupported("`launch`", *span),
                Stmt::If { then, els, .. } => {
                    self.check_stmts(then, fname, loops, views)?;
                    if let Some(e) = els {
                        self.check_stmts(e, fname, loops, views)?;
                    }
                }
                Stmt::While { body, .. } => self.check_stmts(body, fname, loops + 1, views)?,
                Stmt::For(l) => self.check_stmts(&l.body, fname, loops + 1, views)?,
                Stmt::Block(b, _) => self.check_stmts(b, fname, loops, views)?,
                Stmt::Assign { target, .. } => {
                    if let Some(r) = root(target) {
                        if views.contains(r) {
                            return unsupported("writing through a view variable", target.span);
                        }
                    } else {
                        return unsupported("writing through a pointer", target.span);
                    }
                }
                _ => {}
            }
            let mut bad = None;
            visit_exprs(s, &mut |e| {
                if bad.is_none() {
                    match &e.kind {
                        ExprKind::Call(n, _) if MUTATING.contains(&n.as_str()) || n.starts_with("atomic_") => bad = Some((n.clone(), e.span)),
                        ExprKind::Call(n, _) if crate::sema::AD_BUILTINS.contains(&n.as_str()) => bad = Some((n.clone(), e.span)),
                        ExprKind::Unary(UnOp::Deref | UnOp::Addr, _) => bad = Some(("pointers".to_string(), e.span)),
                        _ => {}
                    }
                }
            });
            if let Some((what, sp)) = bad {
                return unsupported(&format!("`{what}`"), sp);
            }
        }
        Ok(())
    }
}

fn collect_views(body: &[Stmt], out: &mut HashSet<String>) {
    for s in body {
        match s {
            Stmt::Decl { name, resolved: Some(t), .. } => {
                if matches!(t.as_tensor(), Some((_, _, crate::types::Storage::View))) {
                    out.insert(name.clone());
                }
            }
            Stmt::If { then, els, .. } => {
                collect_views(then, out);
                if let Some(e) = els {
                    collect_views(e, out);
                }
            }
            Stmt::While { body, .. } | Stmt::Block(body, _) => collect_views(body, out),
            Stmt::For(l) => collect_views(&l.body, out),
            _ => {}
        }
    }
}

/// Calls `f` on every expression node directly inside statement `s` (not nested blocks).
pub fn visit_exprs(s: &Stmt, f: &mut dyn FnMut(&Expr)) {
    fn walk(e: &Expr, f: &mut dyn FnMut(&Expr)) {
        f(e);
        match &e.kind {
            ExprKind::Field(b, _) | ExprKind::Unary(_, b) | ExprKind::Cast(b, _) => walk(b, f),
            ExprKind::Index(b, args) => {
                walk(b, f);
                for a in args {
                    match a {
                        IndexArg::At(x) => walk(x, f),
                        IndexArg::Range(lo, hi) => lo.iter().chain(hi.iter()).for_each(|x| walk(x, f)),
                        IndexArg::Full => {}
                    }
                }
            }
            ExprKind::Binary(_, l, r) => {
                walk(l, f);
                walk(r, f);
            }
            ExprKind::Call(_, args) | ExprKind::ArrayLit(args) => args.iter().for_each(|a| walk(a, f)),
            ExprKind::StructLit(_, fs) => fs.iter().for_each(|(_, x)| walk(x, f)),
            _ => {}
        }
    }
    match s {
        Stmt::Decl { init: Some(e), .. } | Stmt::Expr(e) | Stmt::Return(Some(e), _) => walk(e, f),
        Stmt::Assign { target, value, .. } => {
            walk(target, f);
            walk(value, f);
        }
        Stmt::Print { args, .. } => args.iter().for_each(|a| walk(a, f)),
        Stmt::If { cond, .. } | Stmt::While { cond, .. } => walk(cond, f),
        Stmt::For(l) => {
            walk(&l.start, f);
            walk(&l.end, f);
        }
        _ => {}
    }
}

/// Does `body` end in a `return` on every path?
pub fn ends_with_return(body: &[Stmt]) -> bool {
    match body.last() {
        Some(Stmt::Return(..)) => true,
        Some(Stmt::If { then, els: Some(e), .. }) => ends_with_return(then) && ends_with_return(e),
        Some(Stmt::Block(b, _)) => ends_with_return(b),
        _ => false,
    }
}

/// Moves the statements after an `if` whose taken branch returns into its `else`, so
/// that every `return` is in tail position.
pub fn lift_returns(body: Vec<Stmt>) -> Vec<Stmt> {
    let mut out: Vec<Stmt> = Vec::new();
    let mut iter = body.into_iter();
    while let Some(s) = iter.next() {
        match s {
            Stmt::If { cond, then, els, span } => {
                let then = lift_returns(then);
                let els = els.map(lift_returns);
                let then_ret = ends_with_return(&then);
                let els_ret = els.as_deref().is_some_and(ends_with_return);
                if then_ret != els_ret || (then_ret && els.is_none()) {
                    let rest: Vec<Stmt> = iter.collect();
                    if then_ret {
                        let mut e = els.unwrap_or_default();
                        e.extend(rest);
                        out.push(Stmt::If { cond, then, els: Some(lift_returns(e)), span });
                    } else {
                        let mut t = then;
                        t.extend(rest);
                        out.push(Stmt::If { cond, then: lift_returns(t), els, span });
                    }
                    return out;
                }
                out.push(Stmt::If { cond, then, els, span });
            }
            Stmt::Block(b, span) => out.push(Stmt::Block(lift_returns(b), span)),
            other => out.push(other),
        }
    }
    out
}

impl Ctx<'_> {
    /// Is `e` a call of a user function (not extern, not a builtin)?
    pub fn user_call<'e>(&self, e: &'e Expr) -> Option<(&'e str, &'e [Expr])> {
        match &e.kind {
            ExprKind::Call(n, args) if self.fns.contains_key(n.as_str()) => Some((n, args)),
            _ => None,
        }
    }

    /// Hoists user calls out of expressions: afterwards every user call in a
    /// differentiable position is the whole initializer / value of a statement.
    pub fn hoist(&mut self, body: Vec<Stmt>) -> Vec<Stmt> {
        let mut out = Vec::new();
        for s in body {
            match s {
                Stmt::Decl { name, mutable, ty, resolved, init: Some(e), span } => {
                    let e = self.hoist_top(e, &mut out);
                    out.push(Stmt::Decl { name, mutable, ty, resolved, init: Some(e), span });
                }
                Stmt::Assign { target, op, value, span } => {
                    let value = if op.is_none() { self.hoist_top(value, &mut out) } else { self.hoist_in(value, &mut out) };
                    out.push(Stmt::Assign { target, op, value, span });
                }
                Stmt::Expr(e) => {
                    let ret = e.ty();
                    let e = self.hoist_top(e, &mut out);
                    if self.user_call(&e).is_some() && ret != crate::types::Type::VOID {
                        let span = e.span;
                        let name = self.fresh("c");
                        out.push(Stmt::Decl { name, mutable: false, ty: None, resolved: Some(ret), init: Some(e), span });
                    } else {
                        out.push(Stmt::Expr(e));
                    }
                }
                Stmt::Return(Some(e), span) => {
                    let e = self.hoist_in(e, &mut out);
                    out.push(Stmt::Return(Some(e), span));
                }
                Stmt::If { cond, then, els, span } => {
                    let then = self.hoist(then);
                    let els = els.map(|e| self.hoist(e));
                    out.push(Stmt::If { cond, then, els, span });
                }
                Stmt::While { cond, body, span } => {
                    let body = self.hoist(body);
                    out.push(Stmt::While { cond, body, span });
                }
                Stmt::For(mut l) => {
                    l.body = self.hoist(std::mem::take(&mut l.body));
                    out.push(Stmt::For(l));
                }
                Stmt::Block(b, span) => {
                    let b = self.hoist(b);
                    out.push(Stmt::Block(b, span));
                }
                other => out.push(other),
            }
        }
        out
    }

    /// Hoists calls nested inside `e`, keeping `e` itself if it is a call.
    fn hoist_top(&mut self, e: Expr, out: &mut Vec<Stmt>) -> Expr {
        match e.kind {
            ExprKind::Call(n, args) if self.fns.contains_key(n.as_str()) => {
                let args = args.into_iter().map(|a| self.hoist_in(a, out)).collect();
                Expr { kind: ExprKind::Call(n, args), span: e.span, ty: e.ty }
            }
            kind => self.hoist_in(Expr { kind, span: e.span, ty: e.ty }, out),
        }
    }

    /// Replaces every user call inside `e` (returning float data) with a temporary.
    fn hoist_in(&mut self, e: Expr, out: &mut Vec<Stmt>) -> Expr {
        let span = e.span;
        let ty = e.ty;
        let kind = match e.kind {
            ExprKind::Call(n, args) => {
                let user = self.fns.contains_key(n.as_str());
                let args: Vec<Expr> = args.into_iter().map(|a| self.hoist_in(a, out)).collect();
                let call = Expr { kind: ExprKind::Call(n, args), span, ty };
                if user && self.has_float_leaves(call.ty()) {
                    let name = self.fresh("c");
                    out.push(Stmt::Decl { name: name.clone(), mutable: false, ty: None, resolved: ty, init: Some(call), span });
                    return Expr { kind: ExprKind::Var(name), span, ty };
                }
                return call;
            }
            ExprKind::Field(b, f) => ExprKind::Field(Box::new(self.hoist_in(*b, out)), f),
            ExprKind::Unary(op, b) => ExprKind::Unary(op, Box::new(self.hoist_in(*b, out))),
            ExprKind::Cast(b, t) => ExprKind::Cast(Box::new(self.hoist_in(*b, out)), t),
            ExprKind::Binary(op, l, r) => {
                let l = self.hoist_in(*l, out);
                ExprKind::Binary(op, Box::new(l), Box::new(self.hoist_in(*r, out)))
            }
            ExprKind::StructLit(n, fs) => ExprKind::StructLit(n, fs.into_iter().map(|(f, x)| (f, self.hoist_in(x, out))).collect()),
            ExprKind::ArrayLit(items) => ExprKind::ArrayLit(items.into_iter().map(|x| self.hoist_in(x, out)).collect()),
            other => other,
        };
        Expr { kind, span, ty }
    }
}
