//! Activity analysis: which variables carry derivatives.

use super::prep::{reads, root};
use super::Ctx;
use crate::ast::{Expr, ExprKind, FnDecl, Stmt};
use std::collections::HashSet;

impl Ctx<'_> {
    /// Variables that carry derivatives: data with float leaves that depends on an
    /// active parameter (fixpoint over assignments and `&mut` arguments).
    /// With `fwd` (forward mode), values popped from the tape, results of user calls
    /// and `&mut` arguments of user calls are active too: tangents also flow through
    /// the tape.
    pub fn activity(&self, f: &FnDecl, mask: &[bool], fwd: bool) -> HashSet<String> {
        let mut active: HashSet<String> =
            f.params.iter().zip(mask).filter(|(_, m)| **m).map(|(p, _)| p.name.clone()).collect();
        loop {
            let before = active.len();
            self.activity_stmts(&f.body, &mut active, fwd);
            if active.len() == before {
                return active;
            }
        }
    }

    fn activity_stmts(&self, body: &[Stmt], active: &mut HashSet<String>, fwd: bool) {
        let any_active = |e: &Expr, active: &HashSet<String>| {
            let mut r = Vec::new();
            reads(e, &mut r);
            r.iter().any(|n| active.contains(n))
        };
        for s in body {
            match s {
                Stmt::Decl { name, resolved, init: Some(e), .. } => {
                    let seeded = fwd && (self.user_call(e).is_some() || matches!(&e.kind, ExprKind::Call(n, _) if n == "__tape_pop"));
                    if self.has_float_leaves(resolved.unwrap()) && (seeded || any_active(e, active)) {
                        active.insert(name.clone());
                    }
                    self.mut_args(e, active, fwd);
                }
                Stmt::Assign { target, value, .. } => {
                    if let Some(r) = root(target) {
                        let seeded = fwd && self.user_call(value).is_some();
                        if self.has_float_leaves(target.ty()) && (seeded || any_active(value, active)) {
                            active.insert(r.to_string());
                        }
                    }
                    self.mut_args(value, active, fwd);
                }
                Stmt::Expr(e) => {
                    if let ExprKind::Call(n, args) = &e.kind {
                        if n == "unflatten" && any_active(&args[1], active) {
                            if let Some(r) = root(&args[0]) {
                                active.insert(r.to_string());
                            }
                        }
                    }
                    self.mut_args(e, active, fwd)
                }
                Stmt::If { then, els, .. } => {
                    self.activity_stmts(then, active, fwd);
                    if let Some(e) = els {
                        self.activity_stmts(e, active, fwd);
                    }
                }
                Stmt::While { body, .. } => self.activity_stmts(body, active, fwd),
                Stmt::For(l) => self.activity_stmts(&l.body, active, fwd),
                Stmt::Block(b, _) => self.activity_stmts(b, active, fwd),
                _ => {}
            }
        }
    }

    /// A call with an active argument makes its `&mut` arguments active.
    fn mut_args(&self, e: &Expr, active: &mut HashSet<String>, fwd: bool) {
        let Some((name, args)) = self.user_call(e) else { return };
        let mut r = Vec::new();
        args.iter().for_each(|a| reads(a, &mut r));
        if !fwd && !r.iter().any(|n| active.contains(n)) {
            return;
        }
        for (a, p) in args.iter().zip(&self.fns[name].params) {
            let pt = p.resolved.unwrap();
            if pt.as_ref().is_some_and(|(_, m)| m) && self.has_float_leaves(super::print::deref(pt)) {
                if let Some(r) = root(a) {
                    active.insert(r.to_string());
                }
            }
        }
    }
}
