//! Named dimensions (`tensor<f32, [B, D]>`). A function's signature declares them; its
//! body may use them. At a call, the arguments' sizes bind the callee's names (a name
//! bound to two different known sizes is an error), and the result type gets the
//! caller's sizes. Sizes known only at run time are compared when the function starts.

use crate::ast::FnDecl;
use crate::types::{Dim, Kind, Type};
use std::collections::HashMap;
use std::fmt;
use std::sync::{Mutex, OnceLock};

fn dim_names() -> &'static Mutex<Vec<String>> {
    static NAMES: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
    NAMES.get_or_init(|| Mutex::new(Vec::new()))
}

impl Dim {
    /// The named dimension `name`.
    pub fn named(name: &str) -> Dim {
        let mut names = dim_names().lock().unwrap();
        match names.iter().position(|n| n == name) {
            Some(i) => Dim::Named(i as u32),
            None => {
                names.push(name.to_string());
                Dim::Named(names.len() as u32 - 1)
            }
        }
    }

    pub fn is_fixed(self) -> bool {
        matches!(self, Dim::Fixed(_))
    }

    /// Sizes that cannot be equal: two different numbers, or two different names.
    pub fn conflicts(self, other: Dim) -> bool {
        match (self, other) {
            (Dim::Fixed(a), Dim::Fixed(b)) => a != b,
            (Dim::Named(a), Dim::Named(b)) => a != b,
            _ => false,
        }
    }
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Dim::Fixed(n) => write!(f, "{n}"),
            Dim::Dyn => write!(f, "?"),
            Dim::Named(i) => write!(f, "{}", dim_names().lock().unwrap()[*i as usize]),
        }
    }
}

fn tensor_dims(t: Type) -> Option<Vec<Dim>> {
    let inner = t.as_ref().map_or(t, |(i, _)| i);
    inner.as_tensor().map(|(_, d, _)| d)
}

/// Whether a type mentions a named dimension.
pub fn has_named(t: Type) -> bool {
    tensor_dims(t).is_some_and(|d| d.iter().any(|x| matches!(x, Dim::Named(_))))
}

/// `t` with every named dimension replaced by `f(name)`.
fn map_dims(t: Type, f: &dyn Fn(Dim) -> Dim) -> Type {
    match t.kind() {
        Kind::Ref { inner, mutable } => Type::intern(Kind::Ref {
            inner: map_dims(inner, f),
            mutable,
        }),
        Kind::Tensor {
            elem,
            dims,
            storage,
        } => Type::tensor(
            elem,
            dims.into_iter()
                .map(|d| if let Dim::Named(_) = d { f(d) } else { d })
                .collect(),
            storage,
        ),
        _ => t,
    }
}

/// `t` with its names unknown (`?`): what a call checks its arguments against.
pub fn erase(t: Type) -> Type {
    map_dims(t, &|_| Dim::Dyn)
}

/// Binds the names of parameter type `param` to the sizes of argument type `arg`; on a
/// conflict, the name and its two sizes.
pub fn bind(binds: &mut HashMap<Dim, Dim>, param: Type, arg: Type) -> Result<(), (Dim, Dim, Dim)> {
    let (Some(pd), Some(ad)) = (tensor_dims(param), tensor_dims(arg)) else {
        return Ok(());
    };
    for (p, a) in pd.into_iter().zip(ad) {
        if !matches!(p, Dim::Named(_)) || a == Dim::Dyn {
            continue;
        }
        match binds.get(&p) {
            Some(&prev) if prev.conflicts(a) => return Err((p, prev, a)),
            Some(_) => {}
            None => {
                binds.insert(p, a);
            }
        }
    }
    Ok(())
}

/// The result type at a call: the callee's names replaced by the caller's sizes.
pub fn subst(t: Type, binds: &HashMap<Dim, Dim>) -> Type {
    map_dims(t, &|d| binds.get(&d).copied().unwrap_or(Dim::Dyn))
}

/// Axis `.1` of parameter `.0`.
pub type Axis = (usize, usize);

/// A named dimension and two parameter axes that must have its size.
pub type DimCheck = (Dim, Axis, Axis);

/// Pairs of parameter axes `(param, axis)` that a name says are equal: every later use
/// of a name in the parameters, paired with its first use. Checked when the function
/// starts (the compiler cannot know run-time sizes).
pub fn entry_checks(f: &FnDecl) -> Vec<DimCheck> {
    let mut first: HashMap<Dim, Axis> = HashMap::new();
    let mut out = Vec::new();
    for (i, p) in f.params.iter().enumerate() {
        let Some(dims) = p.resolved.and_then(tensor_dims) else {
            continue;
        };
        for (k, d) in dims.into_iter().enumerate() {
            if let Dim::Named(_) = d {
                match first.get(&d) {
                    Some(&at) => out.push((d, at, (i, k))),
                    None => {
                        first.insert(d, (i, k));
                    }
                }
            }
        }
    }
    out
}
