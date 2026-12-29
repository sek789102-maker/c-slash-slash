//! Code for the v0.6 builtins (value utilities, bytes and files, autodiff tape). The
//! struct-generic ones rely on the `c2_zip` visitor emitted after each struct.

use super::types::{convert, cpp_type, tensor_parts};
use super::Gen;
use crate::ast::Expr;
use crate::types::Storage;

impl Gen<'_> {
    pub(super) fn ext_call(&mut self, name: &str, args: &[Expr], e: &Expr) -> Option<String> {
        if !crate::sema::EXT_BUILTINS.contains(&name) {
            return None;
        }
        let loc = self.loc(e.span);
        let t = e.ty();
        let dims = |g: &mut Self, from: &[Expr]| -> String {
            let d: Vec<String> = from.iter().map(|a| format!("static_cast<c2rt::i64>({})", g.expr(a))).collect();
            format!("{{{}}}", d.join(", "))
        };
        Some(match name {
            "zeros_like" | "clone" | "flatten" => format!("c2rt::{name}({})", self.expr(&args[0])),
            "detach" => format!("c2rt::clone({})", self.expr(&args[0])),
            "numel" => format!("c2rt::numel_all({})", self.expr(&args[0])),
            "full_like" => {
                let v = convert(tensor_parts(t).0, &self.expr(&args[1]));
                format!("c2rt::full_like({}, {v})", self.expr(&args[0]))
            }
            "reshape" => {
                let (_, rank, _, st) = tensor_parts(t);
                let x = self.expr(&args[0]);
                let d = dims(self, &args[1..]);
                if st == Storage::View {
                    format!("c2rt::reshape_view<{rank}>(c2rt::view({x}), {d}, {loc})")
                } else if tensor_parts(args[0].ty()).3 == Storage::Heap {
                    format!("c2rt::reshape_heap<{rank}>({x}, {d}, {loc})")
                } else {
                    format!("c2rt::reshape_heap<{rank}>(c2rt::to_heap(c2rt::view({x})), {d}, {loc})")
                }
            }
            "unflatten" => format!("c2rt::unflatten({}, c2rt::view({}), {loc})", self.expr(&args[0]), self.expr(&args[1])),
            "resize" => {
                let x = self.expr(&args[0]);
                format!("c2rt::resize({x}, {})", dims(self, &args[1..]))
            }
            "bytes" => format!("c2rt::bytes_of({})", self.expr(&args[0])),
            "read_file" => format!("c2rt::read_file({})", self.expr(&args[0])),
            "write_file" => format!("c2rt::write_file({}, {})", self.expr(&args[0]), self.expr(&args[1])),
            "print_text" => format!("c2rt::print_text({})", self.expr(&args[0])),
            "to_bits" => format!("std::bit_cast<{}>({})", cpp_type(t), self.expr(&args[0])),
            "from_bits" => {
                let u = cpp_type(crate::sema::bits_type(t).unwrap());
                format!("std::bit_cast<{}>(static_cast<{u}>({}))", cpp_type(t), self.expr(&args[0]))
            }
            "__tape_push" => {
                let at = args[0].ty();
                format!("c2rt::tape_push<{}>({})", cpp_type(at), self.convert(&args[0], at))
            }
            "__tape_pop" => format!("c2rt::tape_pop<{}>({loc})", cpp_type(t)),
            "__tape_len" => "c2rt::tape_count()".into(),
            _ => "c2rt::tape_clear()".into(),
        })
    }
}
