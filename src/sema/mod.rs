//! Semantic analysis: resolves names and types, checks every expression, enforces
//! mutability, ownership (moves of heap tensors / device buffers), data-race freedom of
//! parallel loops and definite returns. Fills `Expr::ty` and all `resolved` fields.
//!
//! Files: `mod.rs` (global tables, type resolution, scopes), `items.rs` (functions,
//! structs, consts), `stmt.rs`, `expr.rs`, `place.rs` (lvalues, moves), `call.rs`
//! (functions and builtins), `tensor.rs` (indexing, slicing, tensor algebra).

mod ad;
mod call;
pub mod dims;
pub mod einsum;
mod expr;
mod ext;
mod items;
mod model;
mod place;
mod stmt;
mod sys;
mod tensor;
mod tensor_ops;
#[cfg(test)]
mod tests;

pub use ad::{ref_to, wrapper_name, wrapper_param, AD_BUILTINS};
pub use call::{builtin_names, UNARY_MATH};
pub use ext::{bits_type, owned, EXT_BUILTINS};
pub use model::MODEL_BUILTINS;
pub use sys::{is_net, SYS_BUILTINS};

use crate::ast::{DimExpr, LoopMode, Program, TypeExpr};
use crate::diagnostics::{err, Result};
use crate::token::Span;
use crate::types::{Dim, Kind, Storage, Type};
use std::collections::HashMap;

/// Tensors declared inside functions or blocks live on the stack; bigger ones must be
/// top-level (static storage) or dynamic (heap).
pub const MAX_STACK_TENSOR_BYTES: u64 = 256 * 1024;
pub const MAX_RANK: usize = 5;

#[derive(Debug, Clone)]
pub struct FnSig {
    pub params: Vec<Type>,
    pub ret: Type,
    pub kernel: bool,
    pub is_extern: bool,
}

#[derive(Debug, Clone)]
pub struct StructInfo {
    pub fields: Vec<(String, Type)>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConstVal {
    Int(i128),
    Float(f64),
    Bool(bool),
}

#[derive(Debug, Clone)]
pub struct Binding {
    pub ty: Type,
    pub mutable: bool,
    /// Bound to a `&T` / `&mut T` parameter: may not be moved out of.
    pub by_ref: bool,
    pub moved: bool,
    /// Where the value was last moved (for the "moved here" note).
    pub moved_at: Option<Span>,
    /// Loop nesting depth at the declaration (moves inside deeper loops are rejected).
    pub loop_depth: usize,
}

/// An enclosing `parallel for` / `simd for` body.
struct Region {
    mode: LoopMode,
    floor: usize,
    reduce: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum LoopKind {
    Plain,
    Parallel,
    Simd,
}

struct FnCtx {
    ret: Type,
    kernel: bool,
}

pub struct Sema {
    structs: HashMap<String, StructInfo>,
    fns: HashMap<String, FnSig>,
    consts: HashMap<String, (Type, ConstVal)>,
    scopes: Vec<HashMap<String, Binding>>,
    regions: Vec<Region>,
    loops: Vec<LoopKind>,
    cur_fn: Option<FnCtx>,
    /// Named dimensions in scope (`[B, D]`), and whether a signature is declaring them.
    dim_scope: std::cell::RefCell<Option<(std::collections::HashSet<String>, bool)>>,
    /// The named dimensions each function's signature declares.
    fn_dims: HashMap<String, std::collections::HashSet<String>>,
}

pub fn check_program(program: &mut Program) -> Result<()> {
    let mut s = Sema {
        structs: HashMap::new(),
        fns: HashMap::new(),
        consts: HashMap::new(),
        scopes: Vec::new(),
        regions: Vec::new(),
        loops: Vec::new(),
        cur_fn: None,
        dim_scope: Default::default(),
        fn_dims: HashMap::new(),
    };
    s.check(program)
}

impl Sema {
    // ---- types ---------------------------------------------------------

    pub(crate) fn resolve(&self, t: &TypeExpr, allow_ref: bool) -> Result<Type> {
        Ok(match t {
            TypeExpr::Named(name, span) => match Type::from_name(name) {
                Some(Type::VOID) => return err("`void` is only allowed as a return type", *span),
                Some(ty) => ty,
                None if self.structs.contains_key(name) => Type::intern(Kind::Struct(name.clone())),
                None => {
                    let mut names: Vec<&str> = SCALAR_TYPES.to_vec();
                    names.extend(self.structs.keys().map(String::as_str));
                    let e = crate::diagnostics::CompileError::new(format!("unknown type `{name}`"), *span);
                    return Err(match crate::diagnostics::suggest(name, names) {
                        Some(h) => e.with_help(h),
                        None => e,
                    });
                }
            },
            TypeExpr::Tensor { elem, dims, span } => {
                let elem_ty = self.resolve(elem, false)?;
                if !elem_ty.is_numeric() {
                    return err(format!("tensor elements must be numeric, not `{elem_ty}`"), *span);
                }
                if dims.len() > MAX_RANK {
                    return err(format!("tensor rank must be 1..={MAX_RANK}"), *span);
                }
                let dims = dims.iter().map(|d| self.resolve_dim(d, *span)).collect::<Result<Vec<_>>>()?;
                let storage = if dims.iter().all(|d| d.is_fixed()) { Storage::Inline } else { Storage::Heap };
                if storage == Storage::Inline && crate::types::static_len(&dims).is_none() {
                    return err("tensor is too large", *span);
                }
                Type::tensor(elem_ty, dims, storage)
            }
            TypeExpr::Ptr { pointee, volatile } => {
                let p = self.resolve(pointee, false)?;
                Type::ptr(p, *volatile)
            }
            TypeExpr::Ref { inner, mutable } => {
                let span = type_span(inner);
                if !allow_ref {
                    return err("references `&T` are only allowed as parameter types", span);
                }
                Type::intern(Kind::Ref { inner: self.resolve(inner, false)?, mutable: *mutable })
            }
            TypeExpr::Vec { elem, lanes } => {
                let span = type_span(elem);
                let e = self.resolve(elem, false)?;
                let Dim::Fixed(n) = self.resolve_dim(lanes, span)? else {
                    return err("vector lane count must be a constant", span);
                };
                let bytes = n * e.scalar_size().unwrap_or(0);
                if !e.is_numeric() || e.is_half() || !n.is_power_of_two() || n < 2 || bytes > 64 {
                    return err(
                        format!("`vec<{e}, {n}>` is not a supported SIMD type (numeric, non-half, 2..=64 bytes, power-of-two lanes)"),
                        span,
                    );
                }
                Type::intern(Kind::Vec { elem: e, lanes: n as u32 })
            }
            TypeExpr::Atomic(inner) => {
                let e = self.resolve(inner, false)?;
                if !(e.is_int() || e == Type::F32 || e == Type::F64) {
                    return err(format!("`atomic<{e}>` is not supported (integers, f32, f64)"), type_span(inner));
                }
                Type::intern(Kind::Atomic(e))
            }
            TypeExpr::Device(inner) => {
                let e = self.resolve(inner, false)?;
                if !e.is_numeric() {
                    return err(format!("`device<{e}>` must hold numbers"), type_span(inner));
                }
                Type::intern(Kind::Device(e))
            }
        })
    }

    fn resolve_dim(&self, d: &DimExpr, span: Span) -> Result<Dim> {
        match d {
            DimExpr::Lit(0) => err("tensor dimensions must be > 0", span),
            DimExpr::Lit(n) => Ok(Dim::Fixed(*n)),
            DimExpr::Dyn => Ok(Dim::Dyn),
            DimExpr::Name(name, span) => match self.consts.get(name) {
                Some((_, ConstVal::Int(v))) if *v > 0 => Ok(Dim::Fixed(*v as u64)),
                Some(_) => err(format!("constant `{name}` must be a positive integer to be a dimension"), *span),
                None => match &mut *self.dim_scope.borrow_mut() {
                    Some((names, true)) => {
                        names.insert(name.clone());
                        Ok(Dim::named(name))
                    }
                    Some((names, false)) if names.contains(name) => Ok(Dim::named(name)),
                    _ => Err(crate::diagnostics::CompileError::new(format!("unknown constant or dimension `{name}` in tensor shape"), *span)
                        .with_help("a named dimension is declared by using it in a function's parameters or result")),
                },
            },
        }
    }

    /// Owned values that are moved, not copied: heap tensors, device buffers and structs
    /// containing them.
    pub(crate) fn is_move_only(&self, t: Type) -> bool {
        match t.kind() {
            Kind::Tensor { storage, .. } => storage == Storage::Heap,
            Kind::Device(_) => true,
            Kind::Struct(n) => self.structs[&n].fields.iter().any(|(_, f)| self.is_move_only(*f)),
            _ => false,
        }
    }

    /// Values with a fixed address that can neither be copied nor moved (atomics).
    pub(crate) fn is_pinned(&self, t: Type) -> bool {
        match t.kind() {
            Kind::Atomic(_) => true,
            Kind::Struct(n) => self.structs[&n].fields.iter().any(|(_, f)| self.is_pinned(*f)),
            _ => false,
        }
    }

    // ---- scopes --------------------------------------------------------

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    pub(crate) fn lookup(&self, name: &str) -> Option<(&Binding, usize)> {
        self.scopes.iter().enumerate().rev().find_map(|(i, s)| s.get(name).map(|b| (b, i)))
    }

    fn lookup_mut(&mut self, name: &str) -> Option<&mut Binding> {
        self.scopes.iter_mut().rev().find_map(|s| s.get_mut(name))
    }

    pub(crate) fn declare(&mut self, name: &str, ty: Type, mutable: bool, by_ref: bool, span: Span) -> Result<()> {
        if Type::from_name(name).is_some() || name == "print" {
            return err(format!("`{name}` is a reserved name"), span);
        }
        if self.lookup(name).is_some() || self.consts.contains_key(name) {
            return err(format!("`{name}` is already declared"), span);
        }
        let b = Binding { ty, mutable, by_ref, moved: false, moved_at: None, loop_depth: self.loops.len() };
        self.scopes.last_mut().unwrap().insert(name.to_string(), b);
        Ok(())
    }

    /// Moved-state of every visible binding, for merging control-flow branches.
    fn moved_state(&self) -> Vec<Vec<(String, bool)>> {
        self.scopes.iter().map(|s| s.iter().map(|(n, b)| (n.clone(), b.moved)).collect()).collect()
    }

    fn restore_moved(&mut self, state: &[Vec<(String, bool)>], merge: bool) {
        for (scope, saved) in self.scopes.iter_mut().zip(state) {
            for (name, was) in saved {
                if let Some(b) = scope.get_mut(name) {
                    b.moved = if merge { b.moved || *was } else { *was };
                }
            }
        }
    }

    fn in_kernel(&self) -> bool {
        self.cur_fn.as_ref().is_some_and(|f| f.kernel)
    }

    /// Block depth inside the current function (0 = function body / top level of main).
    fn block_depth(&self) -> usize {
        self.scopes.len().saturating_sub(1)
    }

    fn in_main(&self) -> bool {
        self.cur_fn.is_none()
    }
}

const SCALAR_TYPES: &[&str] =
    &["i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f16", "bf16", "f32", "f64", "bool", "str", "int8"];

impl Sema {
    /// "did you mean" for an unknown variable name (visible bindings and constants).
    pub(crate) fn suggest_var(&self, name: &str) -> Option<String> {
        let mut names: Vec<&str> = self.scopes.iter().flat_map(|s| s.keys().map(String::as_str)).collect();
        names.extend(self.consts.keys().map(String::as_str));
        crate::diagnostics::suggest(name, names)
    }

    /// "did you mean" for an unknown function (user functions and builtins).
    pub(crate) fn suggest_fn(&self, name: &str) -> Option<String> {
        let mut names: Vec<String> = self.fns.keys().cloned().collect();
        names.extend(call::builtin_names().map(String::from));
        crate::diagnostics::suggest(name, names.iter().map(String::as_str))
    }
}

pub(crate) fn type_span(t: &TypeExpr) -> Span {
    match t {
        TypeExpr::Named(_, s) | TypeExpr::Tensor { span: s, .. } => *s,
        TypeExpr::Ptr { pointee: i, .. } | TypeExpr::Ref { inner: i, .. } => type_span(i),
        TypeExpr::Vec { elem, .. } => type_span(elem),
        TypeExpr::Atomic(i) | TypeExpr::Device(i) => type_span(i),
    }
}
