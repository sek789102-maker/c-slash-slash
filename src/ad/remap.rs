//! Source locations of generated code: every generated line remembers the user
//! statement it was derived from, and spans in the parsed `<autodiff-N>` module are
//! moved back onto that statement, so runtime errors (bounds, `--nan-check`) point at
//! the user's code.

use crate::ast::{Expr, ExprKind, IndexArg, Module, Stmt};
use crate::token::Span;

pub fn module(m: &mut Module, file: u32, map: &[Option<Span>]) {
    let fix = |s: &mut Span| {
        if s.file == file {
            if let Some(Some(to)) = (s.line as usize).checked_sub(1).and_then(|l| map.get(l)) {
                *s = *to;
            }
        }
    };
    for f in &mut m.fns {
        stmts(&mut f.body, &fix);
    }
}

fn stmts(body: &mut [Stmt], fix: &dyn Fn(&mut Span)) {
    for s in body {
        match s {
            Stmt::Decl { init, span, .. } => {
                fix(span);
                if let Some(e) = init {
                    expr(e, fix);
                }
            }
            Stmt::Assign { target, value, span, .. } => {
                fix(span);
                expr(target, fix);
                expr(value, fix);
            }
            Stmt::Expr(e) => expr(e, fix),
            Stmt::Print { args, span } => {
                fix(span);
                args.iter_mut().for_each(|a| expr(a, fix));
            }
            Stmt::If { cond, then, els, span } => {
                fix(span);
                expr(cond, fix);
                stmts(then, fix);
                if let Some(e) = els {
                    stmts(e, fix);
                }
            }
            Stmt::While { cond, body, span } => {
                fix(span);
                expr(cond, fix);
                stmts(body, fix);
            }
            Stmt::For(l) => {
                fix(&mut l.span);
                expr(&mut l.start, fix);
                expr(&mut l.end, fix);
                stmts(&mut l.body, fix);
            }
            Stmt::Return(v, span) => {
                fix(span);
                if let Some(e) = v {
                    expr(e, fix);
                }
            }
            Stmt::Block(b, span) => {
                fix(span);
                stmts(b, fix);
            }
            Stmt::Break(span) | Stmt::Continue(span) => fix(span),
            Stmt::Launch { span, .. } => fix(span),
        }
    }
}

fn expr(e: &mut Expr, fix: &dyn Fn(&mut Span)) {
    fix(&mut e.span);
    match &mut e.kind {
        ExprKind::Field(b, _) | ExprKind::Unary(_, b) | ExprKind::Cast(b, _) => expr(b, fix),
        ExprKind::Index(b, args) => {
            expr(b, fix);
            for a in args {
                match a {
                    IndexArg::At(x) => expr(x, fix),
                    IndexArg::Range(lo, hi) => lo.iter_mut().chain(hi.iter_mut()).for_each(|x| expr(x, fix)),
                    IndexArg::Full => {}
                }
            }
        }
        ExprKind::Binary(_, l, r) => {
            expr(l, fix);
            expr(r, fix);
        }
        ExprKind::Call(_, args) | ExprKind::ArrayLit(args) => args.iter_mut().for_each(|a| expr(a, fix)),
        ExprKind::StructLit(_, fs) => fs.iter_mut().for_each(|(_, x)| expr(x, fix)),
        _ => {}
    }
}

/// How `--nan-check` names a place of generated code.
pub fn describe(place: &str) -> String {
    let base = place.split(['.', '[']).next().unwrap_or(place);
    let rest = &place[base.len()..];
    if let Some(v) = base.strip_prefix("__b_") {
        format!("the gradient of `{v}{rest}`")
    } else if let Some(v) = base.strip_prefix("__t_") {
        format!("the tangent of `{v}{rest}`")
    } else if base.starts_with("__") {
        "a derivative computed for this line".into()
    } else {
        format!("`{place}`")
    }
}
