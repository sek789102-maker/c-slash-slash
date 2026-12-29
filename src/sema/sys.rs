//! Typing of the system builtins: program arguments (`arg_count`, `arg`), `flush` (of
//! printed output, for programs that run for long, like servers), `sleep_ms` and TCP sockets
//! (`tcp_listen`, `tcp_connect`, `tcp_port`, `tcp_accept`, `tcp_read`, `tcp_write`,
//! `tcp_eof`, `tcp_close`). Sockets are small integer handles (-1: failure), numbered
//! the same way by the compiled runtime and the interpreter.

use super::expr::expect_type;
use super::Sema;
use crate::ast::Expr;
use crate::diagnostics::{err, Result};
use crate::token::Span;
use crate::types::{Dim, Storage, Type};

pub const SYS_BUILTINS: &[&str] =
    &["arg_count", "arg", "flush", "sleep_ms", "tcp_listen", "tcp_connect", "tcp_port", "tcp_accept", "tcp_read", "tcp_write", "tcp_eof", "tcp_close"];

/// True if `name` is a socket builtin (the C++ runtime then needs its network section).
pub fn is_net(name: &str) -> bool {
    name.starts_with("tcp_")
}

impl Sema {
    fn sys_args(&mut self, name: &str, args: &mut [Expr], want: &[Type], span: Span) -> Result<()> {
        if args.len() != want.len() {
            return err(format!("`{name}` expects {} argument(s), found {}", want.len(), args.len()), span);
        }
        for (a, &w) in args.iter_mut().zip(want) {
            if w.is_tensor() {
                let t = self.expr(a, None)?;
                match t.as_tensor() {
                    Some((Type::U8, d, _)) if d.len() == 1 => {}
                    _ => return err(format!("`{name}` sends a `tensor<u8, [?]>` of bytes, found `{t}`"), a.span),
                }
            } else {
                let t = self.expr(a, Some(w))?;
                expect_type(w, t, a.span)?;
            }
        }
        Ok(())
    }

    pub(super) fn sys_builtin(&mut self, name: &str, args: &mut [Expr], span: Span) -> Result<Option<Type>> {
        if !SYS_BUILTINS.contains(&name) {
            return Ok(None);
        }
        if self.in_kernel() {
            return err(format!("`{name}` is not available inside kernels"), span);
        }
        let bytes = Type::tensor(Type::U8, vec![Dim::Dyn], Storage::Heap);
        let (i, s) = (Type::I64, Type::STR);
        let (want, ret): (&[Type], Type) = match name {
            "arg_count" => (&[], i),
            "flush" => (&[], Type::VOID),
            "arg" => (&[i], s),
            "tcp_listen" | "tcp_connect" => (&[s, i], i),
            "tcp_port" => (&[i], i),
            "tcp_accept" => (&[i, i], i),
            "tcp_read" => (&[i, i, i], bytes),
            "tcp_write" => (&[i, bytes], Type::BOOL),
            "tcp_eof" => (&[i], Type::BOOL),
            _ => (&[i], Type::VOID),
        };
        self.sys_args(name, args, want, span)?;
        Ok(Some(ret))
    }
}
