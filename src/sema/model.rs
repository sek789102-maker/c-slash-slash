//! Typing of the model-building builtins: `einsum`, `take` / `scatter_add` (embeddings,
//! graph messages, mixture-of-experts routing) and `unfold` / `fold` (convolutions as
//! patch matrices). Each pair is the other's derivative.

use super::einsum::Spec;
use super::expr::expect_type;
use super::{ConstVal, Sema, MAX_RANK};
use crate::ast::{Expr, ExprKind};
use crate::diagnostics::{err, Result};
use crate::token::Span;
use crate::types::{Dim, Storage, Type};

pub const MODEL_BUILTINS: &[&str] = &["einsum", "take", "scatter_add", "unfold", "fold"];

/// Most operands one `einsum` takes.
pub const EINSUM_MAX_OPERANDS: usize = 8;

impl Sema {
    fn tensor_of(&mut self, e: &mut Expr, name: &str) -> Result<(Type, Vec<Dim>)> {
        let t = self.expr(e, None)?;
        match t.as_tensor() {
            Some((elem, dims, _)) => Ok((elem, dims)),
            None => err(format!("`{name}` needs a tensor, found `{t}`"), e.span),
        }
    }

    fn index_vector(&mut self, e: &mut Expr, name: &str) -> Result<Dim> {
        let t = self.expr(e, None)?;
        match t.as_tensor() {
            Some((elem, d, _)) if elem.is_int() && d.len() == 1 => Ok(d[0]),
            _ => err(format!("`{name}` needs its indices as a 1-D integer tensor, found `{t}`"), e.span),
        }
    }

    fn count_arg(&mut self, e: &mut Expr) -> Result<Option<i128>> {
        let t = self.expr(e, Some(Type::I64))?;
        expect_type(Type::I64, t, e.span)?;
        Ok(match self.const_eval(e) {
            Some(ConstVal::Int(v)) => Some(v),
            _ => None,
        })
    }

    /// `k, stride, pad` of `unfold` / `fold`.
    fn window_args(&mut self, args: &mut [Expr]) -> Result<()> {
        for (a, what) in args.iter_mut().zip(["kernel size", "stride", "padding"]) {
            if let Some(v) = self.count_arg(a)? {
                let min = if what == "padding" { 0 } else { 1 };
                if v < min {
                    return err(format!("the {what} must be >= {min}"), a.span);
                }
            }
        }
        Ok(())
    }

    pub(super) fn model_builtin(&mut self, name: &str, args: &mut [Expr], span: Span) -> Result<Option<Type>> {
        if !MODEL_BUILTINS.contains(&name) {
            return Ok(None);
        }
        if self.in_kernel() {
            return err(format!("`{name}` is not available inside kernels"), span);
        }
        let t = match name {
            "einsum" => self.einsum(args, span)?,
            "take" => {
                self.arity(name, args, 2, span)?;
                let (elem, dims) = self.tensor_of(&mut args[0], name)?;
                let n = self.index_vector(&mut args[1], name)?;
                let mut out = vec![n];
                out.extend_from_slice(&dims[1..]);
                Type::tensor(elem, out, Storage::Heap)
            }
            "scatter_add" => {
                self.arity(name, args, 3, span)?;
                let (elem, dims) = self.tensor_of(&mut args[0], name)?;
                if elem == Type::BOOL {
                    return err("`scatter_add` adds numbers, found `bool` elements", args[0].span);
                }
                let n = self.index_vector(&mut args[1], name)?;
                if let (Dim::Fixed(a), Dim::Fixed(b)) = (dims[0], n) {
                    if a != b {
                        return err(format!("`scatter_add` has {a} rows but {b} indices"), args[1].span);
                    }
                }
                let rows = match self.count_arg(&mut args[2])? {
                    Some(v) if v > 0 => Dim::Fixed(v as u64),
                    Some(v) if v < 0 => return err("the row count must be >= 0", args[2].span),
                    _ => Dim::Dyn,
                };
                let mut out = vec![rows];
                out.extend_from_slice(&dims[1..]);
                Type::tensor(elem, out, Storage::Heap)
            }
            "unfold" => {
                self.arity(name, args, 4, span)?;
                let (elem, dims) = self.tensor_of(&mut args[0], name)?;
                spatial(name, dims.len(), args[0].span)?;
                self.window_args(&mut args[1..])?;
                Type::tensor(elem, vec![Dim::Dyn, Dim::Dyn], Storage::Heap)
            }
            _ => {
                self.arity(name, args, 5, span)?; // fold
                let (elem, dims) = self.tensor_of(&mut args[0], name)?;
                if dims.len() != 2 {
                    return err("`fold` needs the 2-D patch matrix that `unfold` returns", args[0].span);
                }
                let (le, ld) = self.tensor_of(&mut args[1], name)?;
                spatial(name, ld.len(), args[1].span)?;
                if le != elem {
                    return err(format!("`fold` element types differ: `{elem}` vs `{le}`"), args[1].span);
                }
                self.window_args(&mut args[2..])?;
                Type::tensor(elem, ld, Storage::Heap)
            }
        };
        Ok(Some(t))
    }

    fn einsum(&mut self, args: &mut [Expr], span: Span) -> Result<Type> {
        if args.len() < 2 || args.len() > EINSUM_MAX_OPERANDS + 1 {
            return err(format!("`einsum(spec, a, ...)` takes a spec and 1..={EINSUM_MAX_OPERANDS} tensors"), span);
        }
        let st = self.expr(&mut args[0], None)?;
        let ExprKind::Str(text) = &args[0].kind else {
            return err("`einsum` needs its spec as a string literal, e.g. \"ij,jk->ik\"", args[0].span);
        };
        expect_type(Type::STR, st, args[0].span)?;
        let text = text.clone();
        let mut ops = Vec::new();
        for a in args[1..].iter_mut() {
            let (elem, dims) = self.tensor_of(a, "einsum")?;
            if !elem.is_float() {
                return err(format!("`einsum` multiplies float tensors, found `{elem}` elements"), a.span);
            }
            ops.push((elem, dims, a.span));
        }
        let elem = ops[0].0;
        if let Some((e, _, s)) = ops.iter().find(|o| o.0 != elem) {
            return err(format!("`einsum` element types differ: `{elem}` vs `{e}` (use `as`)"), *s);
        }
        let ranks: Vec<usize> = ops.iter().map(|o| o.1.len()).collect();
        let spec = Spec::parse(&text, &ranks).map_err(|m| crate::diagnostics::CompileError::new(m, args[0].span))?;
        if spec.output.is_empty() {
            return err("einsum output needs at least one axis (use `sum` for a scalar)", args[0].span);
        }
        if spec.output.len() > MAX_RANK {
            return err(format!("einsum output has rank {} (at most {MAX_RANK})", spec.output.len()), args[0].span);
        }
        // Statically known sizes must agree; they give the output its fixed dimensions.
        let mut size = std::collections::HashMap::new();
        for ((_, dims, s), labels) in ops.iter().zip(&spec.inputs) {
            for (d, c) in dims.iter().zip(labels.chars()) {
                if let Dim::Fixed(v) = d {
                    if let Some(&old) = size.get(&c) {
                        if old != *v {
                            return err(format!("einsum axis `{c}` has size {old} and {v}"), *s);
                        }
                    }
                    size.insert(c, *v);
                }
            }
        }
        let dims = spec.output.chars().map(|c| size.get(&c).map_or(Dim::Dyn, |&v| Dim::Fixed(v))).collect();
        Ok(Type::tensor(elem, dims, Storage::Heap))
    }
}

/// `unfold` / `fold` work on channels-last batches: `[N, L, C]`, `[N, H, W, C]` or
/// `[N, D, H, W, C]` (1-D, 2-D and 3-D convolutions).
fn spatial(name: &str, rank: usize, span: Span) -> Result<()> {
    if (3..=5).contains(&rank) {
        Ok(())
    } else {
        err(format!("`{name}` needs a channels-last batch `[N, ..., C]` of rank 3, 4 or 5, found rank {rank}"), span)
    }
}
