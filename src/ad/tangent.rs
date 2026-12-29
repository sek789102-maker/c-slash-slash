//! Tangent (forward-mode) rules of builtin calls.

use super::jvp::{terms, Fw};
use super::print;
use super::Ctx;
use crate::ast::Expr;
use crate::diagnostics::{err, Result};

const ZERO: &[&str] = &["step", "sign", "round", "floor", "ceil", "zeros_like", "zeros", "shape", "numel", "detach"];

impl Ctx<'_> {
    pub(super) fn tan_call(&mut self, w: &mut Fw, e: &Expr, name: &str, args: &[Expr], ind: usize) -> Result<Option<String>> {
        if ZERO.contains(&name) || self.user_call(e).is_some() {
            return Ok(None);
        }
        let et = e.ty();
        let px = args.first().map(print::expr).unwrap_or_default();
        let unary = matches!(
            name,
            "exp" | "log" | "sqrt" | "tanh" | "sigmoid" | "sin" | "cos" | "relu" | "gelu" | "abs" | "clone" | "transpose"
                | "reshape" | "sum" | "flatten" | "softmax" | "log_softmax" | "gelu_grad"
        );
        if unary {
            let Some(t) = self.tan(w, &args[0], ind)? else { return Ok(None) };
            let mut y = || self.bind(et, print::expr(e), ind);
            return Ok(Some(match name {
                "exp" => format!("({t} * {})", y()),
                "log" => format!("({t} / {px})"),
                "sqrt" => format!("({t} / ({} * 2.0))", y()),
                "tanh" => {
                    let y = y();
                    format!("({t} * (1.0 - {y} * {y}))")
                }
                "sigmoid" => {
                    let y = y();
                    format!("({t} * {y} * (1.0 - {y}))")
                }
                "sin" => format!("({t} * cos({px}))"),
                "cos" => format!("(-({t} * sin({px})))"),
                "relu" => format!("({t} * step({px}))"),
                "gelu" => format!("({t} * gelu_grad({px}))"),
                "abs" => format!("({t} * sign({px}))"),
                "clone" => format!("clone({t})"),
                "transpose" => format!("transpose({t})"),
                "flatten" => format!("flatten({t})"),
                "reshape" | "sum" => {
                    let rest: Vec<String> = args[1..].iter().map(print::expr).collect();
                    let sep = if rest.is_empty() { "" } else { ", " };
                    format!("{name}({t}{sep}{})", rest.join(", "))
                }
                "softmax" => {
                    let y = y();
                    let t = self.bind(et, t, ind);
                    let rank = et.as_tensor().unwrap().1.len();
                    if rank == 1 {
                        format!("({y} * ({t} - sum({t} * {y})))")
                    } else {
                        let mut ds: Vec<String> = (0..rank - 1).map(|j| self.dim(&y, et, j)).collect();
                        ds.push("1".into());
                        format!("({y} * ({t} - reshape(sum({t} * {y}, {}), {})))", rank - 1, ds.join(", "))
                    }
                }
                "log_softmax" => {
                    // t - sum(softmax(x) * t) over the last axis.
                    let y = y();
                    let p = format!("exp({y})");
                    let t = self.bind(et, t, ind);
                    let rank = et.as_tensor().unwrap().1.len();
                    if rank == 1 {
                        format!("({t} - sum({p} * {t}))")
                    } else {
                        let mut ds: Vec<String> = (0..rank - 1).map(|j| self.dim(&y, et, j)).collect();
                        ds.push("1".into());
                        format!("({t} - reshape(sum({p} * {t}, {}), {}))", rank - 1, ds.join(", "))
                    }
                }
                _ => return err("second derivatives through `gelu` are not available yet", e.span),
            }));
        }
        Ok(match name {
            "min" | "max" => {
                let (ta, tb) = (self.tan(w, &args[0], ind)?, self.tan(w, &args[1], ind)?);
                if ta.is_none() && tb.is_none() {
                    return Ok(None);
                }
                let q = self.fresh("tm");
                let cmp = if name == "max" { ">=" } else { "<=" };
                self.line(ind, &format!("var {q}: {et} = 0.0;"));
                self.line(ind, &format!("if {px} {cmp} {} {{", print::expr(&args[1])));
                self.line(ind + 1, &format!("{q} = {};", ta.unwrap_or_else(|| "0.0".into())));
                self.line(ind, "} else {");
                self.line(ind + 1, &format!("{q} = {};", tb.unwrap_or_else(|| "0.0".into())));
                self.line(ind, "}");
                Some(q)
            }
            "fma" => {
                let (ta, tb, tc) = (self.tan(w, &args[0], ind)?, self.tan(w, &args[1], ind)?, self.tan(w, &args[2], ind)?);
                let (pa, pb) = (px.clone(), print::expr(&args[1]));
                terms(vec![ta.map(|t| format!("({t} * {pb})")), tb.map(|t| format!("({pa} * {t})")), tc])
            }
            "full_like" => self.tan(w, &args[1], ind)?.map(|t| format!("full_like({px}, {t})")),
            "full" => {
                let Some(t) = self.tan(w, &args[0], ind)? else { return Ok(None) };
                let rest: Vec<String> = args[1..].iter().map(print::expr).collect();
                Some(self.bind(et, format!("full({t}, {})", rest.join(", ")), ind))
            }
            "layernorm" => self.tan_layernorm(w, args, ind)?,
            n if crate::sema::MODEL_BUILTINS.contains(&n) => self.tan_model(w, n, args, ind)?,
            _ => {
                for a in args {
                    if self.tan(w, a, ind)?.is_some() {
                        return err(format!("no forward-mode rule for `{name}`"), e.span);
                    }
                }
                None
            }
        })
    }

    fn tan_layernorm(&mut self, w: &mut Fw, args: &[Expr], ind: usize) -> Result<Option<String>> {
        let x = &args[0];
        let (tx, tg, tb) = (self.tan(w, x, ind)?, self.tan(w, &args[1], ind)?, self.tan(w, &args[2], ind)?);
        if tx.is_none() && tg.is_none() && tb.is_none() {
            return Ok(None);
        }
        let xt = x.ty();
        let (elem, xd, _) = xt.as_tensor().unwrap();
        let px = print::expr(x);
        let rank = xd.len();
        let n = self.dim(&px, xt, rank - 1);
        let eps = args.get(3).map(print::expr).unwrap_or_else(|| "0.00001".into());
        let m = format!("tensor<{elem}, [?, ?]>");
        let id = self.fresh("ln");
        for l in [
            format!("let {id}x: {m} = reshape(clone({px}), -1, {n});"),
            format!("let {id}n: {elem} = ({n}) as {elem};"),
            format!("let {id}mu: {m} = reshape(sum({id}x, 1), -1, 1) / {id}n;"),
            format!("let {id}xc: {m} = {id}x - {id}mu;"),
            format!("let {id}rs: {m} = 1.0 / sqrt(reshape(sum({id}xc * {id}xc, 1), -1, 1) / {id}n + (({eps}) as {elem}));"),
            format!("let {id}xh: {m} = {id}xc * {id}rs;"),
        ] {
            self.line(ind, &l);
        }
        let mut parts = Vec::new();
        if let Some(t) = tx {
            for l in [
                format!("let {id}t: {m} = reshape(clone({t}), -1, {n});"),
                format!("let {id}m1: {m} = reshape(sum({id}t, 1), -1, 1) / {id}n;"),
                format!("let {id}m2: {m} = reshape(sum({id}t * {id}xh, 1), -1, 1) / {id}n;"),
                format!("let {id}dh: {m} = {id}rs * ({id}t - {id}m1 - {id}xh * {id}m2);"),
            ] {
                self.line(ind, &l);
            }
            parts.push(Some(format!("({id}dh * {})", print::expr(&args[1]))));
        }
        parts.push(tg.map(|t| format!("({id}xh * {t})")));
        parts.push(tb.map(|t| format!("(zeros_like({id}xh) + {t})")));
        let sum = terms(parts).unwrap();
        self.line(ind, &format!("let {id}y: {m} = {sum};"));
        let ds: Vec<String> = (0..rank).map(|j| self.dim(&px, xt, j)).collect();
        Ok(Some(format!("clone(reshape({id}y, {}))", ds.join(", "))))
    }
}
