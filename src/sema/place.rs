//! Places (lvalues): variables, fields, elements, pointer targets. Checks mutability,
//! use-after-move and data races on writes, and implements moves of owned values.

use super::Sema;
use crate::ast::{Expr, ExprKind, UnOp};
use crate::diagnostics::{err, suggest, CompileError, Result};
use crate::types::Type;

/// How a place is used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    Read,
    /// The place itself is overwritten (subject to race checks).
    Write,
    /// An element / pointee inside it is written (needs mutability, race-exempt).
    WriteElem,
}

impl Sema {
    /// Type-checks a place expression for the given access and records its type.
    pub(crate) fn place_access(&mut self, e: &mut Expr, access: Access) -> Result<Type> {
        let span = e.span;
        let t = match &mut e.kind {
            ExprKind::Var(name) => {
                let name = name.clone();
                let Some((b, scope)) = self.lookup(&name) else {
                    if let Some((t, _)) = self.consts.get(&name) {
                        if access != Access::Read {
                            return err(format!("cannot assign to constant `{name}`"), span);
                        }
                        let t = *t;
                        e.ty = Some(t);
                        return Ok(t);
                    }
                    let e = CompileError::new(format!("undeclared variable `{name}`"), span);
                    return Err(match self.suggest_var(&name) {
                        Some(h) => e.with_help(h),
                        None => e,
                    });
                };
                let (ty, mutable, moved, moved_at) = (b.ty, b.mutable, b.moved, b.moved_at);
                if moved {
                    let mut e = CompileError::new(format!("use of moved value `{name}`"), span)
                        .with_help("pass it to a `&T` parameter to borrow it, or re-assign it before use");
                    if let Some(at) = moved_at {
                        e = e.with_note(format!("`{name}` was moved here"), at);
                    }
                    return Err(e);
                }
                if access != Access::Read && !mutable {
                    return err(
                        format!("cannot assign to immutable variable `{name}` (declare it with `var`)"),
                        span,
                    );
                }
                if access == Access::Write {
                    self.check_shared_write(&name, scope, span)?;
                }
                ty
            }
            ExprKind::Field(base, field) => {
                let field = field.clone();
                let base_access = if access == Access::Read { Access::Read } else { access };
                let bt = self.place_access(base, base_access)?;
                let Some(sname) = bt.as_struct() else {
                    return err(format!("`{bt}` has no fields"), span);
                };
                match self.structs[&sname].fields.iter().find(|(n, _)| *n == field) {
                    Some((_, t)) => *t,
                    None => {
                        let fields = &self.structs[&sname].fields;
                        let e = CompileError::new(format!("struct `{sname}` has no field `{field}`"), span);
                        let names: Vec<String> = fields.iter().map(|(n, _)| n.clone()).collect();
                        let help = suggest(&field, names.iter().map(String::as_str))
                            .unwrap_or_else(|| format!("available fields: {}", names.join(", ")));
                        return Err(e.with_help(help));
                    }
                }
            }
            ExprKind::Index(base, args) => {
                // Writing an element of a tensor is race-exempt; a vector lane is not.
                let probe = self.peek_type(base)?;
                let base_access = match access {
                    Access::Read => Access::Read,
                    _ if probe.as_vec().is_some() => Access::Write,
                    _ => Access::WriteElem,
                };
                let bt = if probe.as_ptr().is_some() || probe.as_device().is_some() {
                    self.expr(base, None)?
                } else {
                    self.place_access(base, base_access)?
                };
                let t = self.index(bt, args, span)?;
                if t.is_tensor() && !super::stmt::view_of_storage(base) {
                    return err("cannot slice a temporary tensor; bind it to a variable first", span);
                }
                t
            }
            ExprKind::Unary(UnOp::Deref, inner) => {
                let pt = self.expr(inner, None)?;
                match pt.as_ptr() {
                    Some((pointee, _)) => pointee,
                    None => return err(format!("cannot dereference a value of type `{pt}`"), span),
                }
            }
            _ if access == Access::Read => return self.expr(e, None),
            _ => return err("cannot assign to this expression", span),
        };
        e.ty = Some(t);
        Ok(t)
    }

    pub(crate) fn place(&mut self, e: &mut Expr, write: bool) -> Result<Type> {
        self.place_access(e, if write { Access::Write } else { Access::Read })
    }

    /// The type a place would have, without recording anything (used to pick an access mode).
    fn peek_type(&mut self, e: &Expr) -> Result<Type> {
        let mut probe = e.clone();
        let saved: Vec<_> = self.moved_state();
        let t = self.place_access(&mut probe, Access::Read);
        self.restore_moved(&saved, false);
        t
    }

    /// Called when a value is consumed (initializer, by-value argument, return, field of a
    /// struct literal): moves owned values and rejects copies of pinned ones.
    pub(crate) fn consume(&mut self, e: &Expr) -> Result<()> {
        let t = e.ty();
        if self.is_pinned(t) {
            return err(format!("values of type `{t}` cannot be copied or moved"), e.span);
        }
        if !self.is_move_only(t) {
            return Ok(());
        }
        match &e.kind {
            ExprKind::Var(name) => {
                let depth = self.loops.len();
                let b = self.lookup_mut(name).expect("checked variable");
                if b.by_ref {
                    return err(format!("cannot move out of `{name}`, which is a reference parameter"), e.span);
                }
                if b.loop_depth < depth {
                    return err(
                        format!("cannot move `{name}` inside a loop (it would be moved on every iteration)"),
                        e.span,
                    );
                }
                b.moved = true;
                b.moved_at = Some(e.span);
                Ok(())
            }
            ExprKind::Field(..) | ExprKind::Index(..) | ExprKind::Unary(UnOp::Deref, _) => err(
                format!("cannot move `{t}` out of a field or element; move the whole value instead"),
                e.span,
            ),
            _ => Ok(()),
        }
    }
}

