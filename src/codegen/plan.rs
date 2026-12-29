//! Whole-block planning before C++ emission (off with `--no-plan`):
//!
//! * Graph building (`fold_lets`): a tensor `let` whose only use is as an operand of a
//!   tensor expression later in the same block is folded into that expression, so the
//!   statements of a layer become one dataflow graph for the fusion pass:
//!   `let h = x @ w; let y = relu(h + b);` is one GEMM with a bias + ReLU epilogue and
//!   no temporary for `h`.
//! * Memory planning (`releases`): each heap tensor local is freed right after the
//!   statement that mentions it last instead of at the end of its scope, so its memory
//!   goes back to the runtime's allocator cache and is reused by later tensors.
//!
//! Both are conservative: any name declared twice in a function, any view-typed local
//! and any `&x` turn them off for that function.

use crate::ast::{Expr, ExprKind, IndexArg, Stmt, UnOp};
use crate::types::Storage;
use std::collections::HashSet;

/// Calls `f` on every node of `e`, parents first.
pub fn each_expr(e: &Expr, f: &mut dyn FnMut(&Expr)) {
    f(e);
    match &e.kind {
        ExprKind::Field(b, _) | ExprKind::Unary(_, b) | ExprKind::Cast(b, _) => each_expr(b, f),
        ExprKind::Index(b, args) => {
            each_expr(b, f);
            for a in args {
                match a {
                    IndexArg::At(x) => each_expr(x, f),
                    IndexArg::Range(lo, hi) => lo.iter().chain(hi.iter()).for_each(|x| each_expr(x, f)),
                    IndexArg::Full => {}
                }
            }
        }
        ExprKind::Binary(_, l, r) => {
            each_expr(l, f);
            each_expr(r, f);
        }
        ExprKind::Call(_, args) | ExprKind::ArrayLit(args) => args.iter().for_each(|a| each_expr(a, f)),
        ExprKind::StructLit(_, fs) => fs.iter().for_each(|(_, x)| each_expr(x, f)),
        _ => {}
    }
}

/// Calls `f` on every expression of `s`, nested statements included.
pub fn each_in_stmt(s: &Stmt, f: &mut dyn FnMut(&Expr)) {
    let body = |b: &[Stmt], f: &mut dyn FnMut(&Expr)| b.iter().for_each(|s| each_in_stmt(s, f));
    match s {
        Stmt::Decl { init, .. } => init.iter().for_each(|e| each_expr(e, f)),
        Stmt::Assign { target, value, .. } => {
            each_expr(target, f);
            each_expr(value, f);
        }
        Stmt::Expr(e) | Stmt::Return(Some(e), _) => each_expr(e, f),
        Stmt::Print { args, .. } => args.iter().for_each(|a| each_expr(a, f)),
        Stmt::If { cond, then, els, .. } => {
            each_expr(cond, f);
            body(then, f);
            if let Some(e) = els {
                body(e, f);
            }
        }
        Stmt::While { cond, body: b, .. } => {
            each_expr(cond, f);
            body(b, f);
        }
        Stmt::For(l) => {
            each_expr(&l.start, f);
            each_expr(&l.end, f);
            body(&l.body, f);
        }
        Stmt::Block(b, _) => body(b, f),
        Stmt::Launch { grid, block, args, .. } => {
            each_expr(grid, f);
            each_expr(block, f);
            args.iter().for_each(|a| each_expr(a, f));
        }
        Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(None, _) => {}
    }
}

/// How often `s` mentions variable `name` (loop variables and reductions included).
fn mentions(s: &Stmt, name: &str) -> usize {
    let mut n = 0;
    each_in_stmt(s, &mut |e| {
        if matches!(&e.kind, ExprKind::Var(v) if v == name) {
            n += 1;
        }
    });
    let mut nested = 0;
    walk_stmts(std::slice::from_ref(s), &mut |s| {
        if let Stmt::For(l) = s {
            nested += usize::from(l.var == name) + l.reduce.iter().filter(|r| r.name == name).count();
        }
    });
    n + nested
}

fn walk_stmts(body: &[Stmt], f: &mut dyn FnMut(&Stmt)) {
    for s in body {
        f(s);
        match s {
            Stmt::If { then, els, .. } => {
                walk_stmts(then, f);
                if let Some(e) = els {
                    walk_stmts(e, f);
                }
            }
            Stmt::While { body, .. } | Stmt::Block(body, _) => walk_stmts(body, f),
            Stmt::For(l) => walk_stmts(&l.body, f),
            _ => {}
        }
    }
}

/// Names the planner must leave alone in a function body; `None` turns planning off
/// for the whole function (a view-typed local or an address taken).
pub fn unsafe_names(body: &[Stmt]) -> Option<HashSet<String>> {
    let (mut seen, mut dup, mut off) = (HashSet::new(), HashSet::new(), false);
    walk_stmts(body, &mut |s| {
        if let Stmt::Decl { name, resolved, .. } = s {
            if !seen.insert(name.clone()) {
                dup.insert(name.clone());
            }
            off |= resolved.and_then(|t| t.as_tensor()).is_some_and(|(_, _, st)| st == Storage::View);
        }
        if let Stmt::For(l) = s {
            dup.insert(l.var.clone());
        }
        each_in_stmt(s, &mut |e| off |= matches!(e.kind, ExprKind::Unary(UnOp::Addr, _)));
    });
    (!off).then_some(dup)
}

fn vars(e: &Expr) -> HashSet<String> {
    let mut out = HashSet::new();
    each_expr(e, &mut |x| {
        if let ExprKind::Var(v) = &x.kind {
            out.insert(v.clone());
        }
    });
    out
}

/// True if `e` calls no user function (only builtins, which never write their operands).
fn no_user_calls(e: &Expr, builtin: &dyn Fn(&str) -> bool) -> bool {
    let mut ok = true;
    each_expr(e, &mut |x| {
        if let ExprKind::Call(n, _) = &x.kind {
            ok &= builtin(n);
        }
    });
    ok
}

/// True if `name` occurs in `e` only as a direct operand of a tensor operation.
fn operand_use(e: &Expr, name: &str) -> bool {
    let mut ok = true;
    each_expr(e, &mut |x| {
        let kids: Vec<&Expr> = match &x.kind {
            ExprKind::Field(b, _) | ExprKind::Unary(_, b) | ExprKind::Cast(b, _) | ExprKind::Index(b, _) => vec![b],
            ExprKind::Binary(_, l, r) => vec![l, r],
            ExprKind::Call(_, a) | ExprKind::ArrayLit(a) => a.iter().collect(),
            ExprKind::StructLit(_, fs) => fs.iter().map(|(_, v)| v).collect(),
            _ => vec![],
        };
        for k in kids {
            if matches!(&k.kind, ExprKind::Var(v) if v == name) && !crate::ir::is_tensor_op(x) {
                ok = false;
            }
        }
    });
    ok
}

fn substitute(e: &mut Expr, name: &str, with: &Expr) {
    if matches!(&e.kind, ExprKind::Var(v) if v == name) {
        *e = with.clone();
        return;
    }
    match &mut e.kind {
        ExprKind::Field(b, _) | ExprKind::Unary(_, b) | ExprKind::Cast(b, _) => substitute(b, name, with),
        ExprKind::Index(b, args) => {
            substitute(b, name, with);
            for a in args {
                match a {
                    IndexArg::At(x) => substitute(x, name, with),
                    IndexArg::Range(lo, hi) => lo.iter_mut().chain(hi.iter_mut()).for_each(|x| substitute(x, name, with)),
                    IndexArg::Full => {}
                }
            }
        }
        ExprKind::Binary(_, l, r) => {
            substitute(l, name, with);
            substitute(r, name, with);
        }
        ExprKind::Call(_, args) | ExprKind::ArrayLit(args) => args.iter_mut().for_each(|a| substitute(a, name, with)),
        ExprKind::StructLit(_, fs) => fs.iter_mut().for_each(|(_, x)| substitute(x, name, with)),
        _ => {}
    }
}

/// The expression of statement `s` that may receive a folded `let`, if `s` is a
/// declaration, an assignment or a return.
fn host(s: &mut Stmt) -> Option<&mut Expr> {
    match s {
        Stmt::Decl { init: Some(e), .. } | Stmt::Return(Some(e), _) => Some(e),
        Stmt::Assign { value, .. } => Some(value),
        _ => None,
    }
}

/// Folds single-use tensor `let`s into the tensor expression that uses them.
pub fn fold_lets(mut body: Vec<Stmt>, skip: &HashSet<String>, builtin: &dyn Fn(&str) -> bool) -> Vec<Stmt> {
    let mut i = 0;
    while i < body.len() {
        if !try_fold(&mut body, i, skip, builtin) {
            i += 1;
        }
    }
    body
}

fn try_fold(body: &mut Vec<Stmt>, i: usize, skip: &HashSet<String>, builtin: &dyn Fn(&str) -> bool) -> bool {
    let Stmt::Decl { name, mutable: false, resolved: Some(t), init: Some(e), .. } = &body[i] else { return false };
    let heap = t.as_tensor().is_some_and(|(_, _, st)| st == Storage::Heap);
    if !heap || skip.contains(name) || !crate::ir::is_tensor_op(e) || e.ty != Some(*t) {
        return false;
    }
    let (name, e) = (name.clone(), e.clone());
    let counts: Vec<usize> = body[i + 1..].iter().map(|s| mentions(s, &name)).collect();
    if counts.iter().sum::<usize>() != 1 {
        return false;
    }
    let j = i + 1 + counts.iter().position(|c| *c == 1).unwrap();
    let inputs = vars(&e);
    // Statements in between only declare new values without effects or name clashes.
    for s in &body[i + 1..j] {
        let Stmt::Decl { name: n, init, .. } = s else { return false };
        if inputs.contains(n) || init.as_ref().is_some_and(|x| !no_user_calls(x, builtin)) {
            return false;
        }
    }
    if let Stmt::Assign { target, .. } = &body[j] {
        if vars(target).iter().any(|v| inputs.contains(v)) {
            return false;
        }
    }
    let Some(x) = host(&mut body[j]) else { return false };
    if !operand_use(x, &name) {
        return false;
    }
    // A user call in the receiving expression must not be handed the folded inputs.
    let mut clash = false;
    each_expr(x, &mut |c| {
        if let ExprKind::Call(n, args) = &c.kind {
            if !builtin(n) {
                clash |= args.iter().any(|a| vars(a).iter().any(|v| inputs.contains(v)));
            }
        }
    });
    if clash {
        return false;
    }
    substitute(x, &name, &e);
    body.remove(i);
    true
}

/// For each statement, the heap tensor locals declared in this block that it mentions
/// for the last time (to free right after it).
pub fn releases(body: &[Stmt], skip: &HashSet<String>) -> Vec<Vec<String>> {
    let mut out = vec![Vec::new(); body.len()];
    for (k, s) in body.iter().enumerate() {
        let Stmt::Decl { name, resolved: Some(t), .. } = s else { continue };
        let heap = t.as_tensor().is_some_and(|(_, _, st)| st == Storage::Heap);
        if !heap || skip.contains(name) {
            continue;
        }
        let last = (k + 1..body.len()).rev().find(|&j| mentions(&body[j], name) > 0).unwrap_or(k);
        if last + 1 < body.len() && !matches!(body[last], Stmt::Return(..) | Stmt::Break(_) | Stmt::Continue(_)) {
            out[last].push(name.clone());
        }
    }
    out
}

/// `fold_lets` on every block of `body` (for `c2c emit --ir`; code generation folds
/// each block as it emits it).
pub fn fold_all(body: Vec<Stmt>, skip: &HashSet<String>, builtin: &dyn Fn(&str) -> bool) -> Vec<Stmt> {
    let nest = |b: Vec<Stmt>| fold_all(b, skip, builtin);
    let body = fold_lets(body, skip, builtin);
    body.into_iter()
        .map(|s| match s {
            Stmt::If { cond, then, els, span } => Stmt::If { cond, then: nest(then), els: els.map(nest), span },
            Stmt::While { cond, body, span } => Stmt::While { cond, body: nest(body), span },
            Stmt::For(mut l) => {
                l.body = nest(std::mem::take(&mut l.body));
                Stmt::For(l)
            }
            Stmt::Block(b, span) => Stmt::Block(nest(b), span),
            other => other,
        })
        .collect()
}
