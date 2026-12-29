//! Statements: declarations, assignments, print, control flow, kernel launches.

use super::types::{cpp_type, tensor_parts};
use super::{c_string, var_name, Gen};
use crate::ast::{BinOp, Expr, ExprKind, Stmt};
use crate::types::{Storage, Type};

impl Gen<'_> {
    pub(super) fn stmts(&mut self, stmts: &[Stmt]) {
        let Some(skip) = self.plan_skip.clone() else {
            stmts.iter().for_each(|s| self.timed_stmt(s));
            return;
        };
        let sigs = &self.sigs;
        let body = super::plan::fold_lets(stmts.to_vec(), &skip, &|n| !sigs.contains_key(n));
        let free = super::plan::releases(&body, &skip);
        for (s, names) in body.iter().zip(free) {
            self.timed_stmt(s);
            for n in names {
                self.line(&format!("c2rt::release({});", var_name(&n)));
            }
        }
    }

    /// A statement, timed as its own region under `--profile` if it computes a tensor.
    fn timed_stmt(&mut self, s: &Stmt) {
        let simple = matches!(s, Stmt::Decl { .. } | Stmt::Assign { .. } | Stmt::Expr(_) | Stmt::Return(Some(_), _));
        let mut tensor = false;
        if self.opts.profile && simple && !self.in_kernel {
            super::plan::each_in_stmt(s, &mut |e| tensor |= crate::ir::is_tensor_op(e));
        }
        if !tensor {
            return self.stmt(s);
        }
        let span = s.span();
        let id = self.prof_region(format!("{}:{} (tensor)", self.sources.path(span.file), span.line));
        if matches!(s, Stmt::Return(..)) {
            // Timed until the returned value is built.
            self.line(&format!("{{ c2rt::ProfScope c2_prof_ret({id});"));
            self.stmt(s);
            self.line("}");
            return;
        }
        self.line(&format!("c2rt::prof_enter({id});"));
        self.stmt(s);
        self.line("c2rt::prof_leave();");
    }

    /// Registers a profiled region (code generated twice for one line shares it).
    pub(super) fn prof_region(&mut self, name: String) -> usize {
        if let Some(i) = self.prof.iter().position(|n| *n == name) {
            return i;
        }
        self.prof.push(name);
        self.prof.len() - 1
    }

    /// Whether to plan the blocks of a function body (see `plan.rs`).
    pub(super) fn planning(&self, body: &[Stmt], kernel: bool) -> Option<std::collections::HashSet<String>> {
        if self.opts.no_plan || self.opts.nan_check || kernel {
            return None;
        }
        super::plan::unsafe_names(body)
    }

    fn nested(&mut self, header: &str, body: &[Stmt]) {
        self.line(&format!("{header}{{"));
        self.indent += 1;
        self.depth += 1;
        self.stmts(body);
        self.depth -= 1;
        self.indent -= 1;
        self.line("}");
    }

    fn stmt(&mut self, s: &Stmt) {
        self.line_directive(s.span());
        match s {
            Stmt::Decl { name, resolved, init, span, .. } => {
                self.decl(name, resolved.unwrap(), init.as_ref());
                if init.is_some() {
                    self.nan_check(&var_name(name), resolved.unwrap(), &crate::ad::remap::describe(name), *span);
                }
            }
            Stmt::Assign { target, op, value, span } => {
                self.assign(target, *op, value, *span);
                if self.opts.nan_check {
                    let place = self.expr(target);
                    self.nan_check(&place, target.ty(), &crate::ad::remap::describe(&crate::ad::print::expr(target)), *span);
                }
            }
            Stmt::Expr(e) => {
                let code = self.expr(e);
                self.line(&format!("{code};"));
            }
            Stmt::Print { args, .. } => self.print(args),
            Stmt::If { cond, then, els, .. } => {
                let c = self.expr(cond);
                self.nested(&format!("if ({c}) "), then);
                if let Some(els) = els {
                    self.nested("else ", els);
                }
            }
            Stmt::While { cond, body, .. } => {
                let c = self.expr(cond);
                self.nested(&format!("while ({c}) "), body);
            }
            Stmt::For(l) => self.for_loop(l),
            Stmt::Break(_) => self.line("break;"),
            Stmt::Continue(_) => self.line("continue;"),
            Stmt::Return(value, _) => match (value, self.ret) {
                (None, None) => self.line("std::fflush(stdout); return 0;"),
                (None, Some(_)) => self.line("return;"),
                (Some(v), ret) => {
                    let code = self.convert(v, ret.unwrap_or(Type::VOID));
                    self.line(&format!("return {code};"));
                }
            },
            Stmt::Block(b, _) => self.nested("", b),
            Stmt::Launch { kernel, grid, block, args, span } => self.launch(kernel, grid, block, args, *span),
        }
    }

    /// `--nan-check`: fail at this line if the stored value holds a NaN or infinity.
    fn nan_check(&mut self, place: &str, t: Type, what: &str, span: crate::token::Span) {
        if self.opts.nan_check && !self.in_kernel && self.holds_floats(t) {
            let loc = self.loc(span);
            self.line(&format!("c2rt::nan_check({place}, {loc}, {});", c_string(what)));
        }
    }

    fn holds_floats(&self, t: Type) -> bool {
        match t.kind() {
            crate::types::Kind::Tensor { elem, .. } => elem.is_float(),
            crate::types::Kind::Struct(n) => self.structs.get(&n).is_some_and(|fs| fs.iter().any(|(_, f)| self.holds_floats(*f))),
            _ => t.is_float(),
        }
    }

    fn decl(&mut self, name: &str, t: Type, init: Option<&Expr>) {
        let v = var_name(name);
        let ty = cpp_type(t);
        if let Some((_, _, _, Storage::Inline)) = t.as_tensor().map(|_| tensor_parts(t)) {
            // Top-level tensors of the main program have static storage (no stack limit).
            let storage = if self.ret.is_none() && self.depth == 0 && !self.in_kernel { "static " } else { "" };
            match init {
                Some(Expr { kind: ExprKind::ArrayLit(items), .. }) => {
                    let items: Vec<String> = items.iter().map(|i| self.expr(i)).collect();
                    self.line(&format!("{storage}{ty} {v}{{{{{}}}}};", items.join(", ")));
                }
                Some(e) => {
                    self.line(&format!("{storage}{ty} {v}{{}};"));
                    self.store_tensor(&v, t, None, e, e.span, name);
                }
                None => self.line(&format!("{storage}{ty} {v}{{}};")),
            }
            return;
        }
        match init {
            None => self.line(&format!("{ty} {v}{{}};")),
            Some(e) if t.as_atomic().is_some() => {
                let code = self.expr(e);
                self.line(&format!("{ty} {v}{{{code}}};"));
            }
            Some(e) => {
                let code = self.convert(e, t);
                self.line(&format!("{ty} {v} = {code};"));
            }
        }
    }

    fn assign(&mut self, target: &Expr, op: Option<BinOp>, value: &Expr, span: crate::token::Span) {
        let tt = target.ty();
        let place = self.expr(target);
        if tt.is_tensor() {
            let root = super::tensor::root_var(target);
            self.store_tensor(&place, tt, op, value, span, &root);
            return;
        }
        let Some(op) = op else {
            let code = self.convert(value, tt);
            self.line(&format!("{place} = {code};"));
            return;
        };
        let v = self.expr(value);
        if super::types::needs_narrowing(tt) {
            let code = super::types::convert(tt, &format!("{place} {} {v}", op.symbol()));
            self.line(&format!("{place} = {code};"));
        } else {
            self.line(&format!("{place} {}= {v};", op.symbol()));
        }
    }

    /// `print(a, b, ...)`: values separated by spaces, newline at the end. Adjacent
    /// constant text is merged into one write.
    fn print(&mut self, args: &[Expr]) {
        let mut pending = String::new();
        for (i, arg) in args.iter().enumerate() {
            if i > 0 {
                pending.push(' ');
            }
            if let ExprKind::Str(s) = &arg.kind {
                pending.push_str(s);
                continue;
            }
            self.flush_text(&mut pending);
            let code = self.expr(arg);
            let call = match arg.ty() {
                t if t.is_int() && t.is_signed() => format!("c2rt::put_i(static_cast<long long>({code}))"),
                t if t.is_int() => format!("c2rt::put_u(static_cast<unsigned long long>({code}))"),
                Type::F64 => format!("c2rt::put_f({code})"),
                t if t.is_float() => format!("c2rt::put_f(static_cast<float>({code}))"),
                Type::BOOL => format!("c2rt::put_bool({code})"),
                Type::STR => format!("c2rt::put_str({code})"),
                _ => format!("c2rt::put_ptr({code})"),
            };
            self.line(&format!("{call};"));
        }
        pending.push('\n');
        self.flush_text(&mut pending);
    }

    fn flush_text(&mut self, pending: &mut String) {
        if !pending.is_empty() {
            let text = format!("c2rt::write({}, {});", c_string(pending), pending.len());
            self.line(&text);
            pending.clear();
        }
    }

    fn launch(&mut self, kernel: &str, grid: &Expr, block: &Expr, args: &[Expr], span: crate::token::Span) {
        let (g, b) = (self.expr(grid), self.expr(block));
        self.line("{");
        self.indent += 1;
        let mut names = Vec::new();
        for a in args {
            let n = self.fresh("arg");
            let code = self.expr(a);
            if a.ty().as_device().is_some() && self.opts.gpu == super::Gpu::Vulkan {
                self.line(&format!("const VkBuffer {n}_buf = ({code}).buf;"));
            } else if a.ty().as_device().is_some() {
                self.line(&format!("auto* {n} = ({code}).d;"));
            } else {
                self.line(&format!("const auto {n} = {code};"));
            }
            names.push(n);
        }
        let f = super::fn_name(kernel);
        let loc = self.loc(span);
        if self.opts.gpu == super::Gpu::Vulkan {
            let (mut bufs, mut slots) = (Vec::new(), Vec::new());
            for (a, n) in args.iter().zip(&names) {
                if a.ty().as_device().is_some() {
                    bufs.push(format!("{n}_buf"));
                } else {
                    slots.push(n.clone());
                }
            }
            self.line(&format!("unsigned char c2_args[{}] = {{}};", 8 * (slots.len() + 1)));
            for (i, n) in slots.iter().enumerate() {
                self.line(&format!("std::memcpy(c2_args + {}, &{n}, sizeof({n}));", 8 * i));
            }
            bufs.push("VK_NULL_HANDLE".into());
            self.line(&format!("const VkBuffer c2_bufs[] = {{{}}};", bufs.join(", ")));
            self.line(&format!("c2rt::vk_launch(c2_kern_{f}, {g}, {b}, c2_bufs, c2_args, {loc});"));
        } else if self.opts.gpu.cuda_like() {
            self.line(&format!(
                "{f}<<<static_cast<unsigned>({g}), static_cast<unsigned>({b})>>>({});",
                names.join(", ")
            ));
            self.line(&format!("c2rt::cuda_check(cudaGetLastError(), {loc});"));
        } else {
            let mut all = vec!["c2_k".to_string()];
            all.extend(names);
            self.line(&format!(
                "c2rt::launch({g}, {b}, [&](const c2rt::KCtx& c2_k) {{ {f}({}); }}, {loc});",
                all.join(", ")
            ));
        }
        self.indent -= 1;
        self.line("}");
    }
}
