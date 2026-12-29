//! Code for the system builtins: program arguments and TCP sockets (`c2rt::` runtime
//! functions of the same names; see runtime/sys.rs).

use super::Gen;
use crate::ast::Expr;

impl Gen<'_> {
    pub(super) fn sys_call(&mut self, name: &str, args: &[Expr]) -> Option<String> {
        if !crate::sema::SYS_BUILTINS.contains(&name) {
            return None;
        }
        let a: Vec<String> = args.iter().map(|x| self.expr(x)).collect();
        Some(format!("c2rt::{name}({})", a.join(", ")))
    }
}
