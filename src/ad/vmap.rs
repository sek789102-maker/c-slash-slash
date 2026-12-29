//! `vmap(f, xs, ...)`: `f` applied to every slice `xs[i, ...]` along the leading axis,
//! the results stacked. Generated as an ordinary C// function `__ad_vmap_f` (a loop
//! that calls `f`), so it compiles, interprets and differentiates like user code.

use super::print::{deref, ty};
use super::Ctx;
use crate::ast::FnDecl;
use crate::diagnostics::Result;
use crate::sema::{owned, wrapper_param};
use crate::types::{Dim, Storage, Type};

/// The leading-axis batch of values of type `t` (a number or a tensor).
pub fn batched(t: Type) -> Type {
    match t.as_tensor() {
        Some((elem, dims, _)) => {
            let mut d = vec![Dim::Dyn];
            d.extend(dims);
            Type::tensor(elem, d, Storage::Heap)
        }
        None => Type::tensor(t, vec![Dim::Dyn], Storage::Heap),
    }
}

impl Ctx<'_> {
    /// Writes the header and body of `__ad_vmap_f` (the caller closes it).
    pub(super) fn gen_vmap(&mut self, f: &FnDecl) -> Result<()> {
        let name = &f.name;
        let x = owned(deref(f.params[0].resolved.unwrap()));
        let r = f.ret_resolved.unwrap();
        let (xs, out) = (batched(x), batched(r));
        let mut sig = vec![format!("__xs: {}", ty(wrapper_param(xs)))];
        sig.extend(f.params[1..].iter().map(|p| format!("{}: {}", p.name, ty(wrapper_param(p.resolved.unwrap())))));
        self.line(0, &format!("fn __ad_vmap_{name}({}) -> {} {{", sig.join(", "), ty(out)));
        let rest = Self::call_args(f, None)[1..].join(", ");
        let rest = if rest.is_empty() { rest } else { format!(", {rest}") };
        let by_ref = f.params[0].resolved.unwrap().as_ref().is_some();
        // `t[i, .., ..]`: one `..` per remaining axis.
        let at = |t: &str, i: &str, rank: usize| format!("{t}[{i}{}]", ", ..".repeat(rank - 1));
        let xrank = xs.as_tensor().unwrap().1.len();
        let item = |i: &str| -> String {
            if !x.is_tensor() || by_ref {
                at("__xs", i, xrank)
            } else {
                format!("clone({})", at("__xs", i, xrank))
            }
        };
        let rank = out.as_tensor().unwrap().1.len();
        let slot = |i: &str| at("__out", i, rank);
        let empty: Vec<String> = std::iter::repeat_n("0".to_string(), rank).collect();
        let dims: Vec<String> = (0..rank - 1).map(|k| format!("shape(__y0, {k})")).collect();
        let mut sizes = vec!["__n".to_string()];
        sizes.extend(dims);
        for l in [
            "let __n = shape(__xs, 0);".to_string(),
            "if __n == 0 {".into(),
            format!("    let __e: {} = zeros({});", ty(out), empty.join(", ")),
            "    return __e;".into(),
            "}".into(),
            format!("let __y0: {} = {name}({}{rest});", ty(owned(r)), item("0")),
            format!("var __out: {} = zeros({});", ty(out), sizes.join(", ")),
            format!("{} = __y0;", slot("0")),
            "for __i in 1..__n {".into(),
            format!("    let __y: {} = {name}({}{rest});", ty(owned(r)), item("__i")),
            format!("    {} = __y;", slot("__i")),
            "}".into(),
            "return __out;".into(),
        ] {
            self.line(1, &l);
        }
        Ok(())
    }
}
