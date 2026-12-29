//! Typing of the autodiff builtins. `grad(f, x, ...)` and friends are checked against
//! the signature of the derivative wrapper that `crate::ad` generates for `f`; once the
//! wrapper exists, the call is rewritten to it (`grad(f, w, x)` → `__ad_grad_f(w, x)`).

use super::{owned, Sema};
use crate::ast::{Expr, ExprKind};
use crate::diagnostics::{err, CompileError, Result};
use crate::types::{Kind, Type};

/// `grad(f, x, ...)`: gradient of scalar `f` w.r.t. its first argument;
/// `value_and_grad(f, x, ..., out)`: the value, gradient written to `out`;
/// `hvp(f, x, v, ...)`: Hessian-vector product; `jvp(f, x, v, ...)`: directional
/// derivative of `f`'s result; `gradcheck(f, x, ...)`: worst relative error of `grad`
/// against central differences.
pub const AD_BUILTINS: &[&str] = &["grad", "value_and_grad", "hvp", "jvp", "gradcheck"];

pub fn wrapper_name(builtin: &str, f: &str) -> String {
    let k = match builtin {
        "value_and_grad" => "vgrad",
        other => other,
    };
    format!("__ad_{k}_{f}")
}

pub fn ref_to(t: Type, mutable: bool) -> Type {
    Type::intern(Kind::Ref { inner: t, mutable })
}

/// Parameter types of generated wrappers: tensors and structs taken by value are
/// borrowed instead (`grad` never moves its arguments).
pub fn wrapper_param(t: Type) -> Type {
    if t.as_ref().is_none() && (t.is_tensor() || t.as_struct().is_some()) {
        ref_to(t, false)
    } else {
        t
    }
}

impl Sema {
    pub(super) fn ad_call(&mut self, e: &mut Expr, expected: Option<Type>) -> Result<Type> {
        let span = e.span;
        let ExprKind::Call(name, args) = &mut e.kind else { unreachable!() };
        let name = name.clone();
        let f = match args.first().map(|a| &a.kind) {
            Some(ExprKind::Var(f)) => f.clone(),
            _ => return err(format!("`{name}` takes a function name first, e.g. `{name}(loss, w, x)`"), span),
        };
        let Some(sig) = self.fns.get(&f).cloned() else {
            let e = CompileError::new(format!("unknown function `{f}`"), args[0].span);
            return Err(match self.suggest_fn(&f) {
                Some(h) => e.with_help(h),
                None => e,
            });
        };
        if sig.is_extern || sig.kernel {
            return err(format!("`{f}` is an extern function or a kernel and cannot be differentiated"), args[0].span);
        }
        let wrapper = wrapper_name(&name, &f);
        if self.fns.contains_key(&wrapper) {
            let mut rest = std::mem::take(args);
            rest.remove(0);
            e.kind = ExprKind::Call(wrapper.clone(), rest);
            let ExprKind::Call(_, args) = &mut e.kind else { unreachable!() };
            return self.call(&wrapper, args, expected, span);
        }
        let Some(&p0) = sig.params.first() else {
            return err(format!("`{f}` has no parameters to differentiate"), args[0].span);
        };
        let x = owned(p0.as_ref().map(|(i, _)| i).unwrap_or(p0));
        if !self.has_float_leaves(x) {
            return err(format!("the first parameter of `{f}` must hold floats (`f32`, `f64`, float tensors or structs of them), not `{x}`"), args[0].span);
        }
        let mut params: Vec<Type> = sig.params.iter().map(|t| wrapper_param(*t)).collect();
        let scalar_loss = sig.ret == Type::F32 || sig.ret == Type::F64;
        let ret = match name.as_str() {
            "jvp" => {
                if !self.has_float_leaves(sig.ret) {
                    return err(format!("`jvp` needs `{f}` to return floats, it returns `{}`", sig.ret), args[0].span);
                }
                params.insert(1, wrapper_param(x));
                owned(sig.ret)
            }
            _ if !scalar_loss => {
                return err(format!("`{name}` needs `{f}` to return a scalar loss (`f32` or `f64`), not `{}`", sig.ret), args[0].span)
            }
            "grad" => x,
            "value_and_grad" => {
                params.push(ref_to(x, true));
                sig.ret
            }
            "hvp" => {
                params.insert(1, wrapper_param(x));
                x
            }
            _ => Type::F64,
        };
        args[0].ty = Some(Type::VOID);
        if args.len() - 1 != params.len() {
            return err(format!("`{name}({f}, ...)` expects {} argument(s) after the function, found {}", params.len(), args.len() - 1), span);
        }
        for (a, p) in args[1..].iter_mut().zip(params) {
            self.argument(a, p)?;
        }
        Ok(ret)
    }
}
