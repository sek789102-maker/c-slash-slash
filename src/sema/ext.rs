//! Typing of the v0.6 builtins: value utilities (`zeros_like`, `clone`, `full_like`,
//! `reshape`, `numel`, `flatten`, `unflatten`, `resize`), bytes and files (`bytes`,
//! `read_file`, `write_file`, `print_text`, `to_bits`, `from_bits`) and the autodiff tape
//! (`__tape_push`, `__tape_pop`, `__tape_len`, `__tape_clear`, used by generated code).

use super::expr::expect_type;
use super::place::Access;
use super::{ConstVal, Sema, MAX_RANK};
use crate::ast::{Expr, ExprKind};
use crate::diagnostics::{err, CompileError, Result};
use crate::token::Span;
use crate::types::{Dim, Kind, Storage, Type};

pub const EXT_BUILTINS: &[&str] = &[
    "zeros_like",
    "clone",
    "detach",
    "full_like",
    "reshape",
    "numel",
    "flatten",
    "unflatten",
    "resize",
    "bytes",
    "read_file",
    "write_file",
    "print_text",
    "to_bits",
    "from_bits",
    "__tape_push",
    "__tape_pop",
    "__tape_len",
    "__tape_clear",
];

/// The unsigned integer type with the same size as scalar `t`.
pub fn bits_type(t: Type) -> Option<Type> {
    Some(match t.scalar_size()? {
        1 => Type::U8,
        2 => Type::U16,
        4 => Type::U32,
        _ => Type::U64,
    })
}

/// Owned form of a value type: views become heap tensors, everything else is unchanged.
pub fn owned(t: Type) -> Type {
    match t.as_tensor() {
        Some((e, d, Storage::View)) => Type::tensor(e, d, Storage::Heap),
        _ => t,
    }
}

impl Sema {
    /// Plain data: numbers, bools, tensors and structs made only of those.
    pub(crate) fn is_data(&self, t: Type) -> bool {
        match t.kind() {
            Kind::Tensor { .. } | Kind::Bool => true,
            Kind::Struct(n) => self.structs[&n].fields.iter().all(|(_, f)| self.is_data(*f)),
            _ => t.is_numeric(),
        }
    }

    /// Float leaves (scalars and tensors) reachable from `t`, in field order.
    pub(crate) fn has_float_leaves(&self, t: Type) -> bool {
        match t.kind() {
            Kind::Tensor { elem, .. } => elem.is_float(),
            Kind::Struct(n) => self.structs[&n].fields.iter().any(|(_, f)| self.has_float_leaves(*f)),
            _ => t.is_float(),
        }
    }

    fn data_arg(&mut self, e: &mut Expr, name: &str) -> Result<Type> {
        let t = self.expr(e, None)?;
        if !self.is_data(t) {
            return err(format!("`{name}` needs numbers, tensors or structs of them, found `{t}`"), e.span);
        }
        Ok(t)
    }

    fn str_arg(&mut self, e: &mut Expr) -> Result<()> {
        let t = self.expr(e, None)?;
        expect_type(Type::STR, t, e.span)
    }

    fn i64_arg(&mut self, e: &mut Expr) -> Result<()> {
        let t = self.expr(e, Some(Type::I64))?;
        expect_type(Type::I64, t, e.span)
    }

    pub(super) fn ext_builtin(&mut self, name: &str, args: &mut [Expr], expected: Option<Type>, span: Span) -> Result<Option<Type>> {
        if !EXT_BUILTINS.contains(&name) {
            return Ok(None);
        }
        if self.in_kernel() {
            return err(format!("`{name}` is not available inside kernels"), span);
        }
        let bytes_ty = Type::tensor(Type::U8, vec![Dim::Dyn], Storage::Heap);
        let t = match name {
            "zeros_like" | "clone" | "detach" => {
                self.arity(name, args, 1, span)?;
                owned(self.data_arg(&mut args[0], name)?)
            }
            "full_like" => {
                self.arity(name, args, 2, span)?;
                let t = self.expr(&mut args[0], None)?;
                let Some((elem, dims, _)) = t.as_tensor() else {
                    return err(format!("`full_like` needs a tensor, found `{t}`"), args[0].span);
                };
                let v = self.expr(&mut args[1], Some(elem))?;
                expect_type(elem, v, args[1].span)?;
                let _ = dims;
                owned(t)
            }
            "reshape" => {
                if args.len() < 2 || args.len() > MAX_RANK + 1 {
                    return err(format!("`reshape(x, d0, ...)` takes a tensor and 1..={MAX_RANK} dimensions"), span);
                }
                let t = self.expr(&mut args[0], None)?;
                let Some((elem, _, _)) = t.as_tensor() else {
                    return err(format!("`reshape` needs a tensor, found `{t}`"), args[0].span);
                };
                let mut dims = Vec::new();
                for a in args[1..].iter_mut() {
                    self.i64_arg(a)?;
                    dims.push(match self.const_eval(a) {
                        Some(ConstVal::Int(v)) if v > 0 => Dim::Fixed(v as u64),
                        Some(ConstVal::Int(v)) if v != -1 => return err("reshape dimensions must be > 0 (or -1 to infer one)", a.span),
                        _ => Dim::Dyn,
                    });
                }
                // A place is reshaped as a zero-copy view (it must be contiguous at run
                // time); a computed tensor keeps its buffer under the new shape.
                let st = if crate::ir::is_place(&args[0]) { Storage::View } else { Storage::Heap };
                Type::tensor(elem, dims, st)
            }
            "numel" => {
                self.arity(name, args, 1, span)?;
                let t = self.data_arg(&mut args[0], name)?;
                if !t.is_tensor() && t.as_struct().is_none() {
                    return err(format!("`numel` needs a tensor or a struct, found `{t}`"), args[0].span);
                }
                Type::I64
            }
            "flatten" => {
                self.arity(name, args, 1, span)?;
                let t = self.data_arg(&mut args[0], name)?;
                if !t.is_tensor() && !self.has_float_leaves(t) {
                    return err(format!("`flatten` needs a tensor or a struct with float fields, found `{t}`"), args[0].span);
                }
                Type::tensor(Type::F32, vec![Dim::Dyn], Storage::Heap)
            }
            "unflatten" => {
                self.arity(name, args, 2, span)?;
                let t = self.place_access(&mut args[0], Access::WriteElem)?;
                if !self.is_data(t) || (!t.is_tensor() && !self.has_float_leaves(t)) {
                    return err(format!("`unflatten` writes into a tensor or a struct with float fields, found `{t}`"), args[0].span);
                }
                self.f32_vector(&mut args[1], "unflatten")?;
                Type::VOID
            }
            "resize" => {
                if let ExprKind::Var(v) = &args[0].kind {
                    if self.lookup(v).is_some_and(|(b, _)| b.by_ref) {
                        return err(
                            format!("`resize` cannot resize `{v}`: a `&mut` tensor parameter may be a view of another tensor"),
                            args[0].span,
                        )
                        .map_err(|e: CompileError| e.with_help("return the resized tensor, or pass a struct that holds it"));
                    }
                }
                let t = self.place_access(&mut args[0], Access::Write)?;
                let Some((_, dims, Storage::Heap)) = t.as_tensor() else {
                    return err(format!("`resize` needs a dynamic (heap) tensor variable, found `{t}`"), args[0].span);
                };
                if dims.iter().any(|d| *d != Dim::Dyn) {
                    return err("`resize` needs a tensor whose dimensions are all dynamic (`?`)", args[0].span);
                }
                if args.len() != dims.len() + 1 {
                    return err(format!("`resize` of a rank-{} tensor takes {} size(s)", dims.len(), dims.len()), span);
                }
                for a in args[1..].iter_mut() {
                    self.i64_arg(a)?;
                }
                Type::VOID
            }
            "bytes" => {
                self.arity(name, args, 1, span)?;
                self.str_arg(&mut args[0])?;
                bytes_ty
            }
            "read_file" => {
                self.arity(name, args, 1, span)?;
                self.str_arg(&mut args[0])?;
                bytes_ty
            }
            "write_file" => {
                self.arity(name, args, 2, span)?;
                self.str_arg(&mut args[0])?;
                let t = self.expr(&mut args[1], None)?;
                if !t.is_tensor() {
                    return err(format!("`write_file` writes a tensor's raw bytes, found `{t}`"), args[1].span);
                }
                Type::BOOL
            }
            "print_text" => {
                self.arity(name, args, 1, span)?;
                let t = self.expr(&mut args[0], None)?;
                match t.as_tensor() {
                    Some((Type::U8, d, _)) if d.len() == 1 => Type::VOID,
                    _ => return err(format!("`print_text` prints a `tensor<u8, [?]>` of bytes, found `{t}`"), args[0].span),
                }
            }
            "to_bits" => {
                self.arity(name, args, 1, span)?;
                let t = self.expr(&mut args[0], None)?;
                match bits_type(t).filter(|_| t.is_numeric()) {
                    Some(u) => u,
                    None => return err(format!("`to_bits` needs a number, found `{t}`"), args[0].span),
                }
            }
            "from_bits" => {
                self.arity(name, args, 1, span)?;
                let Some(target) = expected.filter(|t| t.is_numeric()) else {
                    return err("`from_bits(u)` needs a declared number type, e.g. `let x: f32 = from_bits(u);`", span);
                };
                let u = bits_type(target).unwrap();
                let t = self.expr(&mut args[0], Some(u))?;
                if !t.is_int() || t.scalar_size() != target.scalar_size() {
                    return err(format!("`from_bits` for `{target}` needs a `{u}`, found `{t}`"), args[0].span);
                }
                target
            }
            "__tape_push" => {
                self.arity(name, args, 1, span)?;
                let t = self.data_arg(&mut args[0], name)?;
                if owned(t) != t {
                    return err("`__tape_push` stores owned values (use `clone(view)`)", args[0].span);
                }
                self.consume(&args[0])?;
                Type::VOID
            }
            "__tape_pop" => {
                self.arity(name, args, 0, span)?;
                match expected.filter(|t| self.is_data(*t) && owned(*t) == *t) {
                    Some(t) => t,
                    None => return err("`__tape_pop()` needs a declared owned type", span),
                }
            }
            "__tape_len" => {
                self.arity(name, args, 0, span)?;
                Type::I64
            }
            _ => {
                self.arity(name, args, 0, span)?; // __tape_clear
                Type::VOID
            }
        };
        Ok(Some(t))
    }

    fn f32_vector(&mut self, e: &mut Expr, name: &str) -> Result<()> {
        let t = self.expr(e, None)?;
        match t.as_tensor() {
            Some((Type::F32, d, _)) if d.len() == 1 => Ok(()),
            _ => Err(CompileError::new(format!("`{name}` needs a `tensor<f32, [?]>`, found `{t}`"), e.span)),
        }
    }
}
