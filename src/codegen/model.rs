//! Code for the model-building builtins (`einsum`, `take`, `scatter_add`, `unfold`,
//! `fold`). An `einsum` becomes one runtime contraction per pairwise step of its plan.

use super::Gen;
use crate::ast::{Expr, ExprKind};
use crate::sema::einsum::Spec;

impl Gen<'_> {
    pub(super) fn model_call(&mut self, name: &str, args: &[Expr], e: &Expr) -> Option<String> {
        if !crate::sema::MODEL_BUILTINS.contains(&name) {
            return None;
        }
        let loc = self.loc(e.span);
        let v = |g: &mut Self, a: &Expr| format!("c2rt::view({})", g.expr(a));
        let i64 = |g: &mut Self, a: &Expr| format!("static_cast<c2rt::i64>({})", g.expr(a));
        Some(match name {
            "einsum" => {
                let ExprKind::Str(text) = &args[0].kind else { unreachable!("checked by sema") };
                let ranks: Vec<usize> = args[1..].iter().map(|a| a.ty().as_tensor().unwrap().1.len()).collect();
                let spec = Spec::parse(text, &ranks).expect("checked by sema");
                let mut cur = v(self, &args[1]);
                let steps = spec.steps();
                for (i, st) in steps.iter().enumerate() {
                    let rank = st.out.len();
                    cur = if st.b.is_empty() {
                        format!("c2rt::einsum1<{rank}>({cur}, \"{}\", \"{}\", {loc})", st.a, st.out)
                    } else {
                        let b = v(self, &args[i + 2]);
                        format!("c2rt::einsum2<{rank}>({cur}, {b}, \"{}\", \"{}\", \"{}\", {loc})", st.a, st.b, st.out)
                    };
                    if i + 1 < steps.len() {
                        cur = format!("c2rt::view({cur})");
                    }
                }
                cur
            }
            "take" => format!("c2rt::take({}, {}, {loc})", v(self, &args[0]), v(self, &args[1])),
            "scatter_add" => {
                let (s, ids, n) = (v(self, &args[0]), v(self, &args[1]), i64(self, &args[2]));
                format!("c2rt::scatter_add({s}, {ids}, {n}, {loc})")
            }
            "unfold" => {
                let x = v(self, &args[0]);
                let (k, s, p) = (i64(self, &args[1]), i64(self, &args[2]), i64(self, &args[3]));
                format!("c2rt::unfold({x}, {k}, {s}, {p}, {loc})")
            }
            _ => {
                let (c, like) = (v(self, &args[0]), v(self, &args[1]));
                let (k, s, p) = (i64(self, &args[2]), i64(self, &args[3]), i64(self, &args[4]));
                format!("c2rt::fold({c}, {like}, {k}, {s}, {p}, {loc})")
            }
        })
    }
}
