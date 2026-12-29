//! Derivatives of the model-building builtins. Each is linear in its differentiable
//! operand, so the rules pair them up: `take` / `scatter_add` and `unfold` / `fold` are
//! each other's adjoints, and an `einsum` adjoint is another `einsum`
//! (`Spec::adjoint`).

use super::jvp::{terms, Fw};
use super::print;
use super::rev::RevState;
use super::Ctx;
use crate::ast::{Expr, ExprKind};
use crate::diagnostics::Result;
use crate::sema::einsum::Spec;

fn spec_of(args: &[Expr]) -> Spec {
    let ExprKind::Str(text) = &args[0].kind else { unreachable!("checked by sema") };
    let ranks: Vec<usize> = args[1..].iter().map(|a| a.ty().as_tensor().unwrap().1.len()).collect();
    Spec::parse(text, &ranks).expect("checked by sema")
}

fn call(name: &str, parts: &[String]) -> String {
    format!("{name}({})", parts.join(", "))
}

impl Ctx<'_> {
    pub(super) fn adj_model(&mut self, r: &RevState, e: &Expr, name: &str, args: &[Expr], g: &str, ind: usize) -> Result<()> {
        let p: Vec<String> = args.iter().map(print::expr).collect();
        let g = self.bind(e.ty(), g.to_string(), ind);
        let give = |cx: &mut Self, i: usize, text: String| -> Result<()> {
            if !cx.is_active(r, &args[i]) {
                return Ok(());
            }
            let n = cx.bind(args[i].ty(), text, ind);
            cx.adj(r, &args[i], &n, ind)
        };
        match name {
            "einsum" => {
                let spec = spec_of(args);
                for i in 0..spec.inputs.len() {
                    if !self.is_active(r, &args[i + 1]) {
                        continue;
                    }
                    let (s, ones) = spec.adjoint(i);
                    let mut parts = vec![print::string_lit(&s), g.clone()];
                    parts.extend((0..spec.inputs.len()).filter(|&j| j != i).map(|j| p[j + 1].clone()));
                    if ones {
                        parts.push(format!("full_like({}, 1.0)", p[i + 1]));
                    }
                    give(self, i + 1, call("einsum", &parts))?;
                }
                Ok(())
            }
            "take" => give(self, 0, call("scatter_add", &[g.clone(), p[1].clone(), format!("shape({}, 0)", p[0])])),
            "scatter_add" => give(self, 0, call("take", &[g.clone(), p[1].clone()])),
            "unfold" => give(self, 0, call("fold", &[g.clone(), p[0].clone(), p[1].clone(), p[2].clone(), p[3].clone()])),
            // `fold`'s second operand only supplies a shape.
            _ => give(self, 0, call("unfold", &[g.clone(), p[2].clone(), p[3].clone(), p[4].clone()])),
        }
    }

    pub(super) fn tan_model(&mut self, w: &mut Fw, name: &str, args: &[Expr], ind: usize) -> Result<Option<String>> {
        let p: Vec<String> = args.iter().map(print::expr).collect();
        let with = |i: usize, t: String| -> Vec<String> {
            let mut q = p.clone();
            q[i] = t;
            q
        };
        Ok(match name {
            "einsum" => {
                let mut parts = Vec::new();
                for (i, a) in args.iter().enumerate().skip(1) {
                    parts.push(self.tan(w, a, ind)?.map(|t| call("einsum", &with(i, t))));
                }
                terms(parts)
            }
            "fold" => self.tan(w, &args[0], ind)?.map(|t| call("fold", &with(0, t))),
            _ => self.tan(w, &args[0], ind)?.map(|t| call(name, &with(0, t))),
        })
    }
}
