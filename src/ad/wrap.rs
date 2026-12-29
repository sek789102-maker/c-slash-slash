//! User-facing derivative functions (`__ad_grad_f`, `__ad_vgrad_f`, `__ad_gradcheck_f`,
//! `__ad_jvp_f`, `__ad_hvp_f`), custom derivative rules (`@grad(rule)`) and
//! checkpointed functions (`@checkpoint`: taped by value, recomputed in reverse).

use super::print::{deref, ty};
use super::{Ctx, Job};
use crate::ast::FnDecl;
use crate::diagnostics::{err, Result};
use crate::sema::{owned, wrapper_name, wrapper_param};
use crate::token::Span;
use crate::types::Type;

impl Ctx<'_> {
    pub(super) fn request(&mut self, builtin: &str, f: &str, span: Span) -> Result<()> {
        let kind = wrapper_name(builtin, f)[2..].trim_end_matches(&format!("_{f}")).to_string();
        let _ = span;
        if builtin == "hvp" {
            let g = wrapper_name("grad", f);
            if !self.fns.contains_key(&g) {
                self.want(Job::Wrapper("ad_grad".into(), f.into()));
                return Ok(());
            }
        }
        self.want(Job::Wrapper(kind, f.into()));
        Ok(())
    }

    /// Widens a mask: once anything is active, every `&mut` float parameter is too.
    pub(super) fn grow_mask(&self, f: &FnDecl, mut m: Vec<bool>) -> Vec<bool> {
        if m.iter().any(|b| *b) {
            for (i, p) in f.params.iter().enumerate() {
                let t = p.resolved.unwrap();
                if t.as_ref().is_some_and(|(_, m)| m) && self.has_float_leaves(deref(t)) {
                    m[i] = true;
                }
            }
        }
        m
    }

    fn first_mask(&self, f: &FnDecl) -> Vec<bool> {
        let m = (0..f.params.len()).map(|i| i == 0).collect();
        self.grow_mask(f, m)
    }

    /// `name: type` list of a wrapper (by-value tensors and structs are borrowed).
    fn wrapper_sig(f: &FnDecl, extra: &[(usize, String)]) -> String {
        let mut ps: Vec<String> = f.params.iter().map(|p| format!("{}: {}", p.name, ty(wrapper_param(p.resolved.unwrap())))).collect();
        for (at, s) in extra.iter().rev() {
            ps.insert(*at, s.clone());
        }
        ps.join(", ")
    }

    /// Arguments that call `f` from inside a wrapper (borrowed values are cloned).
    pub(super) fn call_args(f: &FnDecl, rename0: Option<&str>) -> Vec<String> {
        f.params
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let n = if i == 0 { rename0.unwrap_or(&p.name).to_string() } else { p.name.clone() };
                let t = p.resolved.unwrap();
                if wrapper_param(t) != t {
                    format!("clone({n})")
                } else {
                    n
                }
            })
            .collect()
    }

    fn zero_decl(&mut self, ind: usize, name: &str, of: &str, t: Type) {
        let t = owned(deref(t));
        let init = if t.is_tensor() || t.as_struct().is_some() { format!("zeros_like({of})") } else { "0.0".into() };
        self.line(ind, &format!("var {name}: {} = {init};", ty(t)));
    }

    /// `__fwd_f(...)` then `__rev_f_M(...)`, leaving the gradient in `__b_<p0>`.
    fn fwd_then_rev(&mut self, f: &FnDecl) -> Result<()> {
        let mask = self.first_mask(f);
        self.want(Job::Fwd(f.name.clone()));
        self.want(Job::Rev(f.name.clone(), mask.clone()));
        let ret = f.ret_resolved.unwrap();
        self.line(1, &format!("let __y: {} = __fwd_{}({});", ty(ret), f.name, Self::call_args(f, None).join(", ")));
        for (p, m) in f.params.iter().zip(&mask) {
            if *m {
                self.zero_decl(1, &format!("__b_{}", p.name), &p.name, p.resolved.unwrap());
            }
        }
        let mut args: Vec<String> =
            f.params.iter().filter(|p| !self.taped_param(p.resolved.unwrap())).map(|p| p.name.clone()).collect();
        args.push("1.0".into());
        args.extend(f.params.iter().zip(&mask).filter(|(_, m)| **m).map(|(p, _)| format!("__b_{}", p.name)));
        self.line(1, &format!("__rev_{}_{}({});", f.name, super::mask_text(&mask), args.join(", ")));
        Ok(())
    }

    pub(super) fn gen_wrapper(&mut self, kind: &str, name: &str) -> Result<()> {
        let f = self.func(name);
        let p0 = &f.params[0];
        let x = owned(deref(p0.resolved.unwrap()));
        let r = f.ret_resolved.unwrap();
        match kind {
            "ad_grad" => {
                self.line(0, &format!("fn __ad_grad_{name}({}) -> {} {{", Self::wrapper_sig(f, &[]), ty(x)));
                self.fwd_then_rev(f)?;
                self.line(1, &format!("return __b_{};", p0.name));
            }
            "ad_vgrad" => {
                let n = f.params.len();
                let sig = Self::wrapper_sig(f, &[(n, format!("__out: &mut {}", ty(x)))]);
                self.line(0, &format!("fn __ad_vgrad_{name}({sig}) -> {} {{", ty(r)));
                self.fwd_then_rev(f)?;
                self.line(1, &format!("__out = __b_{};", p0.name));
                self.line(1, "return __y;");
            }
            "ad_gradcheck" => self.gen_gradcheck(f, x)?,
            "ad_vmap" => self.gen_vmap(f)?,
            "ad_jvp" => {
                let mask = self.first_mask(f);
                self.want(Job::Jvp(name.into(), mask.clone()));
                let sig = Self::wrapper_sig(f, &[(1, format!("__v: {}", ty(wrapper_param(x))))]);
                self.line(0, &format!("fn __ad_jvp_{name}({sig}) -> {} {{", ty(owned(r))));
                let call = self.jvp_call_args(f, &mask, "__v");
                self.line(1, &format!("let __y: {} = __jvp_{name}_{}({call});", ty(r), super::mask_text(&mask)));
                self.line(1, &format!("let __t: {} = __tape_pop();", ty(owned(r))));
                self.line(1, "return __t;");
            }
            "ad_hvp" => {
                let gname = wrapper_name("grad", name);
                let g = self.func(&gname);
                let mask = self.first_mask(g);
                self.want(Job::Jvp(gname.clone(), mask.clone()));
                let sig = Self::wrapper_sig(f, &[(1, format!("__v: {}", ty(wrapper_param(x))))]);
                self.line(0, &format!("fn __ad_hvp_{name}({sig}) -> {} {{", ty(x)));
                let call = self.jvp_call_args(g, &mask, "__v");
                self.line(1, &format!("let __gx: {} = __jvp_{gname}_{}({call});", ty(x), super::mask_text(&mask)));
                self.line(1, &format!("let __hv: {} = __tape_pop();", ty(x)));
                self.line(1, "return __hv;");
            }
            _ => unreachable!("unknown wrapper {kind}"),
        }
        self.line(0, "}\n");
        Ok(())
    }

    /// Arguments of a call to `__jvp_g_M` from a wrapper: the primal arguments, then a
    /// tangent for every masked parameter (`v` for the first, zeros for the others).
    fn jvp_call_args(&mut self, g: &FnDecl, mask: &[bool], v: &str) -> String {
        let mut args = Self::call_args(g, None);
        for (i, (p, m)) in g.params.iter().zip(mask).enumerate() {
            if !*m {
                continue;
            }
            let t = p.resolved.unwrap();
            if i == 0 {
                args.push(if wrapper_param(t) != t { format!("clone({v})") } else { v.to_string() });
            } else {
                let z = format!("__t0_{}", p.name);
                self.zero_decl(1, &z, &p.name, t);
                args.push(z);
            }
        }
        args.join(", ")
    }

    fn gen_gradcheck(&mut self, f: &FnDecl, x: Type) -> Result<()> {
        let name = &f.name;
        let p0 = f.params[0].name.clone();
        self.want(Job::Wrapper("ad_grad".into(), name.clone()));
        self.line(0, &format!("fn __ad_gradcheck_{name}({}) -> f64 {{", Self::wrapper_sig(f, &[])));
        let plain: Vec<String> = f.params.iter().map(|p| p.name.clone()).collect();
        if !x.is_tensor() && x.as_struct().is_none() {
            let probe = |at: &str| {
                let mut a = Self::call_args(f, Some(at));
                a[0] = at.to_string();
                a.join(", ")
            };
            for l in [
                format!("let __g: {x} = __ad_grad_{name}({});", plain.join(", ")),
                format!("let __h: {x} = 0.001 * max(1.0, abs({p0}));"),
                format!("let __xp: {x} = {p0} + __h;"),
                format!("let __xm: {x} = {p0} - __h;"),
                format!("let __fp: f64 = {name}({}) as f64;", probe("__xp")),
                format!("let __fm: f64 = {name}({}) as f64;", probe("__xm")),
                "let __num: f64 = (__fp - __fm) / ((__xp as f64) - (__xm as f64));".into(),
                "return abs(__num - (__g as f64)) / max(1.0, abs(__num));".into(),
            ] {
                self.line(1, &l);
            }
            return Ok(());
        }
        let args = Self::call_args(f, Some("__p")).join(", ");
        for l in [
            format!("let __ad: tensor<f32, [?]> = flatten(__ad_grad_{name}({}));", plain.join(", ")),
            format!("var __p: {} = clone({p0});", ty(x)),
            "var __v: tensor<f32, [?]> = flatten(__p);".into(),
            "var __worst: f64 = 0.0;".into(),
            "let __n: i64 = numel(__p);".into(),
            "for __i in 0..__n {".into(),
            "    let __x0: f32 = __v[__i];".into(),
            "    let __h: f32 = 0.001 * max(1.0, abs(__x0));".into(),
            "    __v[__i] = __x0 + __h;".into(),
            "    let __xp: f32 = __v[__i];".into(),
            "    unflatten(__p, __v);".into(),
            format!("    let __fp: f64 = {name}({args}) as f64;"),
            "    __v[__i] = __x0 - __h;".into(),
            "    let __xm: f32 = __v[__i];".into(),
            "    unflatten(__p, __v);".into(),
            format!("    let __fm: f64 = {name}({args}) as f64;"),
            "    __v[__i] = __x0;".into(),
            "    unflatten(__p, __v);".into(),
            "    let __num: f64 = (__fp - __fm) / ((__xp as f64) - (__xm as f64));".into(),
            "    let __e: f64 = abs(__num - (__ad[__i] as f64)) / max(1.0, abs(__num));".into(),
            "    if !(__e <= __worst) {".into(),
            "        __worst = __e;".into(),
            "    }".into(),
            "}".into(),
            "return __worst;".into(),
        ] {
            self.line(1, &l);
        }
        Ok(())
    }

    // ---- custom rules and checkpointing ----------------------------------------------

    fn check_special(&self, f: &FnDecl) -> Result<()> {
        for p in &f.params {
            if p.resolved.unwrap().as_ref().is_some_and(|(_, m)| m) {
                let what = if f.checkpoint { "@checkpoint" } else { "@grad" };
                return err(format!("{what} functions cannot take `&mut` parameters (`{}`)", p.name), p.span);
            }
        }
        if let Some((rule, span)) = &f.grad_rule {
            let Some(r) = self.fns.get(rule.as_str()) else {
                return err(format!("unknown derivative function `{rule}`"), *span);
            };
            let floats = f.params.iter().filter(|p| self.has_float_leaves(deref(p.resolved.unwrap()))).count();
            let want = f.params.len() + 1 + floats;
            if r.params.len() != want {
                return err(
                    format!(
                        "`{rule}` must take `{}`'s {} parameter(s), the result's adjoint `g`, and a `&mut` adjoint for each of the {floats} float parameter(s): {want} in all, found {}",
                        f.name,
                        f.params.len(),
                        r.params.len()
                    ),
                    *span,
                );
            }
        }
        Ok(())
    }

    fn taped_params(&self, f: &FnDecl) -> Vec<(String, Type)> {
        f.params.iter().filter(|p| self.taped_param(p.resolved.unwrap())).map(|p| (p.name.clone(), p.resolved.unwrap())).collect()
    }

    /// Forward sweep of a `@grad` / `@checkpoint` function: tape the by-value
    /// parameters, then run the plain function.
    pub(super) fn special_fwd(&mut self, name: &str) -> Result<bool> {
        let f = self.func(name);
        if f.grad_rule.is_none() && !f.checkpoint {
            return Ok(false);
        }
        self.check_special(f)?;
        self.line(0, &format!("fn __fwd_{name}{}{} {{", self.signature(f), Self::ret_suffix(f)));
        for (n, t) in self.taped_params(f) {
            let v = if t.is_tensor() || t.as_struct().is_some() { format!("clone({n})") } else { n };
            self.line(1, &format!("__tape_push({v});"));
        }
        let args: Vec<String> = f.params.iter().map(|p| p.name.clone()).collect();
        let call = format!("{name}({})", args.join(", "));
        if f.ret_resolved.is_some_and(|t| t != Type::VOID) {
            self.line(1, &format!("return {call};"));
        } else {
            self.line(1, &format!("{call};"));
        }
        self.line(0, "}\n");
        Ok(true)
    }

    pub(super) fn special_rev(&mut self, name: &str, mask: &[bool]) -> Result<bool> {
        let f = self.func(name);
        if f.grad_rule.is_none() && !f.checkpoint {
            return Ok(false);
        }
        self.check_special(f)?;
        let m = super::mask_text(mask);
        self.line(0, &format!("fn __rev_{name}_{m}({}) {{", self.rev_params(f, mask).join(", ")));
        for (n, t) in self.taped_params(f).iter().rev() {
            self.line(1, &format!("var {n}: {} = __tape_pop();", ty(owned(*t))));
        }
        let has_ret = super::rev::takes_ret_adjoint(f, mask);
        if !mask.iter().any(|m| *m) {
            // Nothing to differentiate: the sweep only pops the tape.
        } else if let Some((rule, _)) = f.grad_rule.clone() {
            let mut args: Vec<String> = f.params.iter().map(|p| p.name.clone()).collect();
            args.push(if has_ret { "__b_ret".into() } else { "0.0".into() });
            for (p, on) in f.params.iter().zip(mask) {
                let t = p.resolved.unwrap();
                if !self.has_float_leaves(deref(t)) {
                    continue;
                }
                if *on {
                    args.push(format!("__b_{}", p.name));
                } else {
                    let z = format!("__d_{}", p.name);
                    self.zero_decl(1, &z, &p.name, t);
                    args.push(z);
                }
            }
            self.line(1, &format!("{rule}({});", args.join(", ")));
        } else {
            self.want(Job::PlainFwd(name.into()));
            self.want(Job::PlainRev(name.into(), mask.to_vec()));
            let args: Vec<String> = f.params.iter().map(|p| p.name.clone()).collect();
            let call = format!("__cfwd_{name}({})", args.join(", "));
            match f.ret_resolved.filter(|t| *t != Type::VOID) {
                Some(rt) => self.line(1, &format!("let __y: {} = {call};", ty(rt))),
                None => self.line(1, &format!("{call};")),
            }
            let mut rargs: Vec<String> =
                f.params.iter().filter(|p| !self.taped_param(p.resolved.unwrap())).map(|p| p.name.clone()).collect();
            if has_ret {
                rargs.push("__b_ret".into());
            }
            rargs.extend(f.params.iter().zip(mask).filter(|(_, on)| **on).map(|(p, _)| format!("__b_{}", p.name)));
            self.line(1, &format!("__crev_{name}_{m}({});", rargs.join(", ")));
        }
        self.line(0, "}\n");
        Ok(true)
    }
}
