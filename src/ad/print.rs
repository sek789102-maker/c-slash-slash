//! Typed AST → C// source text, for generated derivative code. Expressions are fully
//! parenthesized; types print in source syntax (views print as tensors).

use crate::ast::{BinOp, Expr, ExprKind, IndexArg, Stmt, UnOp};
use crate::types::{Dim, Kind, Storage, Type};

/// A type in source syntax that resolves to the same runtime representation: a heap
/// tensor (or view) whose dimensions are all static prints fully dynamic, because a
/// static shape would make it an inline tensor.
pub fn ty(t: Type) -> String {
    match t.kind() {
        Kind::Tensor { elem, dims, storage } => {
            let all_dyn = storage != Storage::Inline && dims.iter().all(|d| d.is_fixed());
            let d: Vec<String> = dims
                .iter()
                .map(|d| match d {
                    Dim::Fixed(n) if !all_dyn => n.to_string(),
                    _ => "?".into(),
                })
                .collect();
            format!("tensor<{elem}, [{}]>", d.join(", "))
        }
        Kind::Ref { inner, mutable } => format!("&{}{}", if mutable { "mut " } else { "" }, ty(inner)),
        _ => t.to_string(),
    }
}

/// The type behind a reference parameter (or the type itself).
pub fn deref(t: Type) -> Type {
    t.as_ref().map(|(i, _)| i).unwrap_or(t)
}

pub fn string_lit(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\t' => o.push_str("\\t"),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn float_lit(v: f64) -> String {
    if v.is_infinite() {
        return if v > 0.0 { "(1.0 / 0.0)".into() } else { "(-1.0 / 0.0)".into() };
    }
    let s = format!("{v:?}");
    if s.contains('.') || s.contains('e') || s.contains("inf") || s.contains("NaN") {
        s
    } else {
        format!("{s}.0")
    }
}

/// Prints an expression; `rename` may substitute the text of any sub-expression
/// (returning `None` keeps the default printing).
pub fn expr_with(e: &Expr, rename: &mut dyn FnMut(&Expr) -> Option<String>) -> String {
    if let Some(s) = rename(e) {
        return s;
    }
    let mut p = |x: &Expr| expr_with(x, rename);
    match &e.kind {
        ExprKind::Int(v) => v.to_string(),
        ExprKind::Float(v) => float_lit(*v),
        ExprKind::Bool(b) => b.to_string(),
        ExprKind::Str(s) => string_lit(s),
        ExprKind::Var(n) => n.clone(),
        ExprKind::Field(b, f) => format!("{}.{f}", p(b)),
        ExprKind::Index(b, args) => {
            let a: Vec<String> = args
                .iter()
                .map(|a| match a {
                    IndexArg::At(x) => p(x),
                    IndexArg::Full => ":".into(),
                    IndexArg::Range(lo, hi) => {
                        format!("{}..{}", lo.as_ref().map(&mut p).unwrap_or_default(), hi.as_ref().map(&mut p).unwrap_or_default())
                    }
                })
                .collect();
            format!("{}[{}]", p(b), a.join(", "))
        }
        ExprKind::Call(n, args) => {
            let a: Vec<String> = args.iter().map(&mut p).collect();
            format!("{n}({})", a.join(", "))
        }
        ExprKind::StructLit(n, fs) => {
            let a: Vec<String> = fs.iter().map(|(f, x)| format!("{f}: {}", p(x))).collect();
            format!("{n} {{ {} }}", a.join(", "))
        }
        ExprKind::ArrayLit(items) => {
            let a: Vec<String> = items.iter().map(&mut p).collect();
            format!("[{}]", a.join(", "))
        }
        ExprKind::Unary(op, x) => {
            let s = match op {
                UnOp::Neg => "-",
                UnOp::Not => "!",
                UnOp::BitNot => "~",
                UnOp::Addr => "&",
                UnOp::Deref => "*",
            };
            format!("({s}{})", p(x))
        }
        ExprKind::Binary(op, a, b) => format!("({} {} {})", p(a), op.symbol(), p(b)),
        ExprKind::Cast(x, _) => format!("({} as {})", p(x), cast_target(e)),
    }
}

fn cast_target(e: &Expr) -> String {
    let t = e.ty();
    match t.as_tensor() {
        Some((elem, _, _)) => elem.to_string(),
        None => ty(t),
    }
}

pub fn expr(e: &Expr) -> String {
    expr_with(e, &mut |_| None)
}

/// Statements as source (used to copy code that needs no transformation).
pub fn stmts(body: &[Stmt], indent: usize, out: &mut String) {
    for s in body {
        stmt(s, indent, out);
    }
}

pub fn stmt(s: &Stmt, indent: usize, out: &mut String) {
    let pad = "    ".repeat(indent);
    match s {
        Stmt::Decl { name, mutable, resolved, init, .. } => {
            let kw = if *mutable { "var" } else { "let" };
            let t = resolved.unwrap();
            let is_view = matches!(t.as_tensor(), Some((_, _, crate::types::Storage::View)));
            let annot = if is_view { String::new() } else { format!(": {}", ty(t)) };
            match init {
                Some(i) => out.push_str(&format!("{pad}{kw} {name}{annot} = {};\n", expr(i))),
                None => out.push_str(&format!("{pad}{kw} {name}{annot};\n")),
            }
        }
        Stmt::Assign { target, op, value, .. } => {
            let o = op.map(|o| o.symbol()).unwrap_or("");
            out.push_str(&format!("{pad}{} {o}= {};\n", expr(target), expr(value)));
        }
        Stmt::Expr(e) => out.push_str(&format!("{pad}{};\n", expr(e))),
        Stmt::Print { args, .. } => {
            let a: Vec<String> = args.iter().map(expr).collect();
            out.push_str(&format!("{pad}print({});\n", a.join(", ")));
        }
        Stmt::If { cond, then, els, .. } => {
            out.push_str(&format!("{pad}if {} {{\n", expr(cond)));
            stmts(then, indent + 1, out);
            match els {
                Some(e) => {
                    out.push_str(&format!("{pad}}} else {{\n"));
                    stmts(e, indent + 1, out);
                    out.push_str(&format!("{pad}}}\n"));
                }
                None => out.push_str(&format!("{pad}}}\n")),
            }
        }
        Stmt::While { cond, body, .. } => {
            out.push_str(&format!("{pad}while {} {{\n", expr(cond)));
            stmts(body, indent + 1, out);
            out.push_str(&format!("{pad}}}\n"));
        }
        Stmt::For(l) => {
            out.push_str(&format!("{pad}for {} in {}..{} {{\n", l.var, expr(&l.start), expr(&l.end)));
            stmts(&l.body, indent + 1, out);
            out.push_str(&format!("{pad}}}\n"));
        }
        Stmt::Break(_) => out.push_str(&format!("{pad}break;\n")),
        Stmt::Continue(_) => out.push_str(&format!("{pad}continue;\n")),
        Stmt::Return(v, _) => match v {
            Some(v) => out.push_str(&format!("{pad}return {};\n", expr(v))),
            None => out.push_str(&format!("{pad}return;\n")),
        },
        Stmt::Block(b, _) => {
            out.push_str(&format!("{pad}{{\n"));
            stmts(b, indent + 1, out);
            out.push_str(&format!("{pad}}}\n"));
        }
        Stmt::Launch { .. } => out.push_str(&format!("{pad}// launch is not differentiable\n")),
    }
}

/// `true` for the operators that combine floats arithmetically.
pub fn is_arith(op: BinOp) -> bool {
    matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::MatMul)
}
