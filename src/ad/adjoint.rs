//! Expression adjoints: `adj(e, g)` emits statements that add the vector-Jacobian
//! product of `e` with `g` (an expression of `e`'s owned type) into the adjoint
//! variables (`__b_x`) of the active places read by `e`. Values are re-evaluated in
//! the reverse sweep, where the tape has restored them.

use super::prep::is_place;
use super::print::{self, ty};
use super::rev::RevState;
use super::Ctx;
use crate::ast::{BinOp, Expr, ExprKind, UnOp};
use crate::diagnostics::{err, Result};
use crate::sema::owned;
use crate::types::{Dim, Type};

const ZERO_GRAD: &[&str] = &["step", "sign", "round", "floor", "ceil", "zeros_like", "zeros", "shape", "numel", "detach"];

fn is_ident(s: &str) -> bool {
    s.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '.')
}

fn dims_of(t: Type) -> Vec<Dim> {
    t.as_tensor().map(|(_, d, _)| d).unwrap_or_default()
}

impl Ctx<'_> {
    /// Binds `text` (of type `t`) to a fresh variable unless it is already a name.
    pub(super) fn bind(&mut self, t: Type, text: String, ind: usize) -> String {
        if is_ident(&text) {
            return text;
        }
        let n = self.fresh("g");
        self.line(ind, &format!("let {n}: {} = {text};", ty(owned(t))));
        n
    }

    /// `bar += g` over every float leaf of a value of type `t`.
    pub(super) fn acc(&mut self, bar: &str, g: &str, t: Type, ind: usize) {
        if let Some(s) = t.as_struct() {
            let g = self.bind(t, g.to_string(), ind);
            for (f, ft) in self.structs[&s].clone() {
                if self.has_float_leaves(ft) {
                    self.acc(&format!("{bar}.{f}"), &format!("{g}.{f}"), ft, ind);
                }
            }
        } else if self.has_float_leaves(t) {
            self.line(ind, &format!("{bar} += {g};"));
        }
    }

    /// Dimension `j` of tensor expression `x` (of type `t`) as source text.
    pub(super) fn dim(&self, x: &str, t: Type, j: usize) -> String {
        match dims_of(t)[j] {
            Dim::Fixed(n) => n.to_string(),
            Dim::Dyn => format!("shape({x}, {j})"),
        }
    }

    /// Reduces `g` (type `gt`, the broadcast result) to the shape of `target`.
    fn unbroadcast(&mut self, g: String, gt: Type, target: &Expr, ind: usize) -> String {
        let tt = target.ty();
        let Some((telem, td, _)) = tt.as_tensor() else {
            if gt.is_tensor() {
                let (ge, _, _) = gt.as_tensor().unwrap();
                let acc = if ge.is_half() { Type::F32 } else { ge };
                return if acc == tt { format!("sum({g})") } else { format!("(sum({g}) as {tt})") };
            }
            return g;
        };
        let mut gd = dims_of(gt);
        let mut cur = g;
        while gd.len() > td.len() {
            cur = format!("sum({cur}, 0)");
            gd.remove(0);
        }
        for i in 0..td.len() {
            if td[i] == Dim::Fixed(1) && gd[i] != Dim::Fixed(1) {
                if td.len() == 1 {
                    cur = format!("full_like({}, (sum({cur}) as {telem}))", print::expr(target));
                } else {
                    let ct = Type::tensor(telem, gd.clone(), crate::types::Storage::Heap);
                    let b = self.bind(ct, cur, ind);
                    let mut keep: Vec<String> = (0..gd.len()).map(|j| self.dim(&b, ct, j)).collect();
                    keep[i] = "1".into();
                    cur = format!("reshape(sum({b}, {i}), {})", keep.join(", "));
                }
                gd[i] = Dim::Fixed(1);
            }
        }
        cur
    }

    pub(super) fn adj(&mut self, r: &RevState, e: &Expr, g: &str, ind: usize) -> Result<()> {
        if !self.is_active(r, e) {
            return Ok(());
        }
        let et = e.ty();
        let p = print::expr;
        match &e.kind {
            ExprKind::Var(_) | ExprKind::Field(..) | ExprKind::Index(..) if is_place(e) => {
                let b = self.bar(e);
                self.acc(&b, g, et, ind);
            }
            ExprKind::Field(b, f) => {
                let z = self.fresh("z");
                self.line(ind, &format!("var {z}: {} = zeros_like({});", ty(owned(b.ty())), p(b)));
                self.acc(&format!("{z}.{f}"), g, et, ind);
                self.adj(r, b, &z, ind)?;
            }
            ExprKind::Index(b, _) => {
                let z = self.fresh("z");
                self.line(ind, &format!("var {z}: {} = zeros_like({});", ty(owned(b.ty())), p(b)));
                let full = p(e);
                self.line(ind, &format!("{z}{} += {g};", &full[p(b).len()..]));
                self.adj(r, b, &z, ind)?;
            }
            ExprKind::Unary(UnOp::Neg, x) => {
                let n = self.bind(et, format!("(-{g})"), ind);
                self.adj(r, x, &n, ind)?;
            }
            ExprKind::Cast(x, _) => {
                let xt = x.ty();
                let to = xt.as_tensor().map(|(e, _, _)| e).unwrap_or(xt);
                let n = self.bind(owned(xt), format!("({g} as {to})"), ind);
                self.adj(r, x, &n, ind)?;
            }
            ExprKind::Binary(op, a, b) => self.adj_binary(r, *op, a, b, g, et, ind)?,
            ExprKind::Call(name, args) => self.adj_call(r, e, name, args, g, ind)?,
            ExprKind::StructLit(_, fs) => {
                let g = self.bind(et, g.to_string(), ind);
                for (f, x) in fs {
                    self.adj(r, x, &format!("{g}.{f}"), ind)?;
                }
            }
            ExprKind::ArrayLit(items) => {
                let g = self.bind(et, g.to_string(), ind);
                let dims: Vec<u64> = dims_of(et).iter().map(|d| if let Dim::Fixed(n) = d { *n } else { 0 }).collect();
                for (k, x) in items.iter().enumerate() {
                    let mut rem = k as u64;
                    let mut idx = vec![0u64; dims.len()];
                    for j in (0..dims.len()).rev() {
                        idx[j] = rem % dims[j];
                        rem /= dims[j];
                    }
                    let idx: Vec<String> = idx.iter().map(u64::to_string).collect();
                    self.adj(r, x, &format!("{g}[{}]", idx.join(", ")), ind)?;
                }
            }
            _ => return err("this expression cannot be differentiated", e.span),
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn adj_binary(&mut self, r: &RevState, op: BinOp, a: &Expr, b: &Expr, g: &str, et: Type, ind: usize) -> Result<()> {
        let (pa, pb) = (print::expr(a), print::expr(b));
        let g = self.bind(et, g.to_string(), ind);
        let side = |cx: &mut Self, x: &Expr, text: String| -> Result<()> {
            if !cx.is_active(r, x) {
                return Ok(());
            }
            let u = cx.unbroadcast(text, et, x, ind);
            let u = cx.bind(x.ty(), u, ind);
            cx.adj(r, x, &u, ind)
        };
        match op {
            BinOp::Add => {
                side(self, a, g.clone())?;
                side(self, b, g)
            }
            BinOp::Sub => {
                side(self, a, g.clone())?;
                side(self, b, format!("(-{g})"))
            }
            BinOp::Mul => {
                side(self, a, format!("({g} * {pb})"))?;
                side(self, b, format!("({g} * {pa})"))
            }
            BinOp::Div => {
                side(self, a, format!("({g} / {pb})"))?;
                side(self, b, format!("(-(({g} * {pa}) / ({pb} * {pb})))"))
            }
            BinOp::MatMul => {
                if self.is_active(r, a) {
                    let n = self.bind(a.ty(), format!("({g} @ transpose({pb}))"), ind);
                    self.adj(r, a, &n, ind)?;
                }
                if self.is_active(r, b) {
                    let n = self.bind(b.ty(), format!("(transpose({pa}) @ {g})"), ind);
                    self.adj(r, b, &n, ind)?;
                }
                Ok(())
            }
            _ => err(format!("operator `{}` cannot be differentiated", op.symbol()), a.span),
        }
    }

    /// `y = f(x)` once in the reverse sweep, for rules that reuse the result.
    fn result(&mut self, e: &Expr, ind: usize) -> String {
        self.bind(e.ty(), print::expr(e), ind)
    }

    fn adj_call(&mut self, r: &RevState, e: &Expr, name: &str, args: &[Expr], g: &str, ind: usize) -> Result<()> {
        let et = e.ty();
        let px = args.first().map(print::expr).unwrap_or_default();
        let one = |cx: &mut Self, text: String| -> Result<()> {
            let n = cx.bind(args[0].ty(), text, ind);
            cx.adj(r, &args[0], &n, ind)
        };
        match name {
            _ if ZERO_GRAD.contains(&name) => Ok(()),
            "exp" => {
                let y = self.result(e, ind);
                one(self, format!("({g} * {y})"))
            }
            "log" => one(self, format!("({g} / {px})")),
            "sqrt" => {
                let y = self.result(e, ind);
                one(self, format!("({g} / ({y} * 2.0))"))
            }
            "tanh" => {
                let y = self.result(e, ind);
                one(self, format!("({g} * (1.0 - {y} * {y}))"))
            }
            "sigmoid" => {
                let y = self.result(e, ind);
                one(self, format!("({g} * {y} * (1.0 - {y}))"))
            }
            "sin" => one(self, format!("({g} * cos({px}))")),
            "cos" => one(self, format!("(-({g} * sin({px})))")),
            "relu" => one(self, format!("({g} * step({px}))")),
            "gelu" => one(self, format!("({g} * gelu_grad({px}))")),
            "abs" => one(self, format!("({g} * sign({px}))")),
            "clone" => one(self, g.to_string()),
            "transpose" => one(self, format!("transpose({g})")),
            "min" | "max" => {
                let cmp = if name == "max" { ">=" } else { "<=" };
                self.line(ind, &format!("if {px} {cmp} {} {{", print::expr(&args[1])));
                self.adj(r, &args[0], g, ind + 1)?;
                self.line(ind, "} else {");
                self.adj(r, &args[1], g, ind + 1)?;
                self.line(ind, "}");
                Ok(())
            }
            "fma" => {
                let g = self.bind(et, g.to_string(), ind);
                let (pa, pb) = (px.clone(), print::expr(&args[1]));
                one(self, format!("({g} * {pb})"))?;
                let n = self.bind(et, format!("({g} * {pa})"), ind);
                self.adj(r, &args[1], &n, ind)?;
                self.adj(r, &args[2], &g, ind)
            }
            "sum" => {
                let xt = args[0].ty();
                let (elem, xd, _) = xt.as_tensor().unwrap();
                if args.len() == 1 {
                    return one(self, format!("full_like({px}, ({g} as {elem}))"));
                }
                let ExprKind::Int(axis) = args[1].kind else { unreachable!("sum axis is folded by sema") };
                let g = self.bind(et, g.to_string(), ind);
                let mut ds: Vec<String> = (0..xd.len() - 1).map(|j| self.dim(&g, et, j)).collect();
                ds.insert(axis as usize, "1".into());
                one(self, format!("(zeros_like({px}) + reshape({g}, {}))", ds.join(", ")))
            }
            "reshape" => {
                let xt = args[0].ty();
                let ds: Vec<String> = (0..dims_of(xt).len()).map(|j| self.dim(&px, xt, j)).collect();
                let g = self.bind(et, g.to_string(), ind);
                one(self, format!("clone(reshape({g}, {}))", ds.join(", ")))
            }
            "full_like" | "full" => {
                let v = &args[if name == "full" { 0 } else { 1 }];
                let n = self.unbroadcast(g.to_string(), et, v, ind);
                let n = self.bind(v.ty(), n, ind);
                self.adj(r, v, &n, ind)
            }
            "softmax" => {
                let y = self.result(e, ind);
                let g = self.bind(et, g.to_string(), ind);
                let rank = dims_of(et).len();
                if rank == 1 {
                    return one(self, format!("({y} * ({g} - sum({g} * {y})))"));
                }
                let mut ds: Vec<String> = (0..rank - 1).map(|j| self.dim(&y, et, j)).collect();
                ds.push("1".into());
                one(self, format!("({y} * ({g} - reshape(sum({g} * {y}, {}), {})))", rank - 1, ds.join(", ")))
            }
            "log_softmax" => {
                // d x = g - softmax(x) * sum(g) over the last axis, softmax(x) = exp(y).
                let y = self.result(e, ind);
                let g = self.bind(et, g.to_string(), ind);
                let rank = dims_of(et).len();
                if rank == 1 {
                    return one(self, format!("({g} - exp({y}) * sum({g}))"));
                }
                let mut ds: Vec<String> = (0..rank - 1).map(|j| self.dim(&y, et, j)).collect();
                ds.push("1".into());
                one(self, format!("({g} - exp({y}) * reshape(sum({g}, {}), {}))", rank - 1, ds.join(", ")))
            }
            "layernorm" => self.adj_layernorm(r, args, g, ind),
            "flatten" => {
                let z = self.fresh("z");
                self.line(ind, &format!("var {z}: {} = zeros_like({px});", ty(owned(args[0].ty()))));
                self.line(ind, &format!("unflatten({z}, {g});"));
                self.adj(r, &args[0], &z, ind)
            }
            n if crate::sema::MODEL_BUILTINS.contains(&n) => self.adj_model(r, e, n, args, g, ind),
            _ => err(
                format!("no derivative rule for `{name}` (give the enclosing function one with `@grad(rule)`)"),
                e.span,
            ),
        }
    }

    /// LayerNorm over the last axis, written in primitives on a `[rows, n]` reshape.
    fn adj_layernorm(&mut self, r: &RevState, args: &[Expr], g: &str, ind: usize) -> Result<()> {
        let x = &args[0];
        let xt = x.ty();
        let (elem, xd, _) = xt.as_tensor().unwrap();
        let px = print::expr(x);
        let rank = xd.len();
        let n = self.dim(&px, xt, rank - 1);
        let eps = args.get(3).map(print::expr).unwrap_or_else(|| "0.00001".into());
        let m = format!("tensor<{elem}, [?, ?]>");
        let v = format!("tensor<{elem}, [?]>");
        let id = self.fresh("ln");
        let gg = self.bind(xt, g.to_string(), ind);
        let gm = print::expr(&args[1]);
        let lines = [
            format!("let {id}x: {m} = reshape(clone({px}), -1, {n});"),
            format!("let {id}g: {m} = reshape(clone({gg}), -1, {n});"),
            format!("let {id}n: {elem} = ({n}) as {elem};"),
            format!("let {id}mu: {m} = reshape(sum({id}x, 1), -1, 1) / {id}n;"),
            format!("let {id}xc: {m} = {id}x - {id}mu;"),
            format!("let {id}rs: {m} = 1.0 / sqrt(reshape(sum({id}xc * {id}xc, 1), -1, 1) / {id}n + (({eps}) as {elem}));"),
            format!("let {id}xh: {m} = {id}xc * {id}rs;"),
            format!("let {id}dh: {m} = {id}g * {gm};"),
            format!("let {id}m1: {m} = reshape(sum({id}dh, 1), -1, 1) / {id}n;"),
            format!("let {id}m2: {m} = reshape(sum({id}dh * {id}xh, 1), -1, 1) / {id}n;"),
            format!("let {id}dx: {m} = {id}rs * ({id}dh - {id}m1 - {id}xh * {id}m2);"),
            format!("let {id}dg: {v} = sum({id}g * {id}xh, 0);"),
            format!("let {id}db: {v} = sum({id}g, 0);"),
        ];
        for l in lines {
            self.line(ind, &l);
        }
        let ds: Vec<String> = (0..rank).map(|j| self.dim(&px, xt, j)).collect();
        let dx = self.bind(xt, format!("clone(reshape({id}dx, {}))", ds.join(", ")), ind);
        self.adj(r, x, &dx, ind)?;
        self.adj(r, &args[1], &format!("{id}dg"), ind)?;
        self.adj(r, &args[2], &format!("{id}db"), ind)?;
        Ok(())
    }
}
