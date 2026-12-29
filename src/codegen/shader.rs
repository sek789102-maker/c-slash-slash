//! `@kernel` functions as GPU shaders: GLSL compute shaders for Vulkan (`--target
//! vulkan`, compiled to SPIR-V by glslangValidator) and Metal Shading Language
//! (`--target metal`). Kernels are scalar code over device buffers, so the translation
//! is direct. Parameters: device buffers become storage buffers (bindings 0, 1, ... in
//! parameter order); scalars go into 8-byte slots of a push-constant block (Vulkan) or a
//! constant struct (Metal), followed by the grid size. Large grids are dispatched as 2-D
//! grids of blocks; blocks past the requested grid return at once.

use super::var_name;
use crate::ast::{BinOp, Expr, ExprKind, FnDecl, IndexArg, Stmt, UnOp};
use crate::diagnostics::{err, Result};
use crate::types::Type;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    Glsl,
    Msl,
}

/// A translated kernel: its source, buffer count and argument block size in bytes.
pub struct Shader {
    pub source: String,
    pub buffers: usize,
    pub push_bytes: u32,
}

struct Tr {
    lang: Lang,
    out: String,
    indent: usize,
    tmp: usize,
}

fn ty(lang: Lang, t: Type, span: crate::token::Span) -> Result<&'static str> {
    Ok(match (t, lang) {
        (Type::F32, _) => "float",
        (Type::F64, Lang::Glsl) => "double",
        (Type::I64, Lang::Glsl) => "int64_t",
        (Type::U64, Lang::Glsl) => "uint64_t",
        (Type::I64, Lang::Msl) => "long",
        (Type::U64, Lang::Msl) => "ulong",
        (Type::I32, _) => "int",
        (Type::U32, _) => "uint",
        (Type::BOOL, _) => "bool",
        _ => {
            let target = if lang == Lang::Glsl { "Vulkan" } else { "Metal" };
            return err(format!("`{t}` values are not supported in {target} kernels (use f32, i32, u32, i64, u64 or bool)"), span);
        }
    })
}

/// Translates kernel `f`.
pub fn translate(f: &FnDecl, lang: Lang) -> Result<Shader> {
    let mut t = Tr { lang, out: String::new(), indent: 0, tmp: 0 };
    let (mut bufs, mut scalars) = (Vec::new(), Vec::new());
    for p in &f.params {
        let pt = p.resolved.unwrap();
        match pt.as_device() {
            Some(e) => bufs.push((var_name(&p.name), ty(lang, e, p.span)?)),
            None if pt.is_value_scalar() => scalars.push((var_name(&p.name), ty(lang, pt, p.span)?)),
            None => return err(format!("GPU shaders cannot take a `{pt}` parameter (use a device buffer)"), p.span),
        }
    }
    if scalars.len() > 15 {
        return err("GPU shaders take at most 15 scalar parameters", f.span);
    }
    let push_bytes = 8 * (scalars.len() as u32 + 1);
    let name = super::fn_name(&f.name);
    match lang {
        Lang::Glsl => {
            t.raw("#version 450\n#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require");
            t.raw("layout(local_size_x_id = 0) in;");
            for (i, (n, e)) in bufs.iter().enumerate() {
                t.raw(&format!("layout(std430, set = 0, binding = {i}) buffer B{i} {{ {e} d[]; }} {n};"));
            }
            let mut block = String::from("layout(push_constant) uniform Args {");
            for (i, (n, e)) in scalars.iter().enumerate() {
                block += &format!(" layout(offset = {}) {e} {n};", 8 * i);
            }
            block += &format!(" layout(offset = {}) int64_t c2_grid; }} c2_a;", 8 * scalars.len());
            t.raw(&block);
            t.raw("void main() {");
            t.indent = 1;
            t.line("const int64_t c2_block = int64_t(gl_WorkGroupID.y) * int64_t(gl_NumWorkGroups.x) + int64_t(gl_WorkGroupID.x);");
        }
        Lang::Msl => {
            t.raw("#include <metal_stdlib>\nusing namespace metal;");
            let mut fields: String = scalars.iter().map(|(n, e)| format!(" alignas(8) {e} {n};")).collect();
            fields += " long c2_grid;";
            t.raw(&format!("struct Args_{name} {{{fields} }};"));
            let mut params: Vec<String> = bufs.iter().enumerate().map(|(i, (n, e))| format!("device {e}* {n} [[buffer({i})]]")).collect();
            params.push(format!("constant Args_{name}& c2_a [[buffer({})]]", bufs.len()));
            params.push("uint3 c2_wg [[threadgroup_position_in_grid]]".into());
            params.push("uint3 c2_ng [[threadgroups_per_grid]]".into());
            params.push("uint3 c2_lid [[thread_position_in_threadgroup]]".into());
            params.push("uint3 c2_ls [[threads_per_threadgroup]]".into());
            t.raw(&format!("kernel void {name}({}) {{", params.join(", ")));
            t.indent = 1;
            t.line("const long c2_block = long(c2_wg.y) * long(c2_ng.x) + long(c2_wg.x);");
        }
    }
    t.line("if (c2_block >= c2_a.c2_grid) return;");
    for (n, e) in &scalars {
        t.line(&format!("{e} {n} = c2_a.{n};"));
    }
    t.stmts(&f.body)?;
    t.indent = 0;
    t.raw("}");
    Ok(Shader { source: t.out, buffers: bufs.len(), push_bytes })
}

impl Tr {
    fn raw(&mut self, s: &str) {
        self.out += s;
        self.out.push('\n');
    }

    fn line(&mut self, s: &str) {
        self.out += &"    ".repeat(self.indent);
        self.raw(s);
    }

    fn i64(&self) -> &'static str {
        if self.lang == Lang::Glsl {
            "int64_t"
        } else {
            "long"
        }
    }

    fn stmts(&mut self, body: &[Stmt]) -> Result<()> {
        body.iter().try_for_each(|s| self.stmt(s))
    }

    fn block(&mut self, head: &str, body: &[Stmt]) -> Result<()> {
        self.line(&format!("{head} {{"));
        self.indent += 1;
        self.stmts(body)?;
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn stmt(&mut self, s: &Stmt) -> Result<()> {
        match s {
            Stmt::Decl { name, resolved, init, span, .. } => {
                let t = ty(self.lang, resolved.unwrap(), *span)?;
                let v = match init {
                    Some(e) => self.expr(e)?,
                    None => format!("{t}(0)"),
                };
                self.line(&format!("{t} {} = {v};", var_name(name)));
            }
            Stmt::Assign { target, op, value, .. } => {
                let (l, r) = (self.expr(target)?, self.expr(value)?);
                let op = op.map(|o| o.symbol()).unwrap_or("");
                self.line(&format!("{l} {op}= {r};"));
            }
            Stmt::Expr(e) => {
                let c = self.expr(e)?;
                self.line(&format!("{c};"));
            }
            Stmt::If { cond, then, els, .. } => {
                let c = self.expr(cond)?;
                self.block(&format!("if ({c})"), then)?;
                if let Some(e) = els {
                    self.block("else", e)?;
                }
            }
            Stmt::While { cond, body, .. } => {
                let c = self.expr(cond)?;
                self.block(&format!("while ({c})"), body)?;
            }
            Stmt::For(l) => {
                let t = ty(self.lang, l.start.ty(), l.span)?;
                let (lo, hi) = (self.expr(&l.start)?, self.expr(&l.end)?);
                self.tmp += 1;
                let end = format!("c2_end{}", self.tmp);
                let v = var_name(&l.var);
                self.line("{");
                self.indent += 1;
                self.line(&format!("const {t} {end} = {hi};"));
                self.block(&format!("for ({t} {v} = {lo}; {v} < {end}; ++{v})"), &l.body)?;
                self.indent -= 1;
                self.line("}");
            }
            Stmt::Break(_) => self.line("break;"),
            Stmt::Continue(_) => self.line("continue;"),
            Stmt::Return(None, _) => self.line("return;"),
            Stmt::Block(b, _) => self.block("", b)?,
            other => return err("this statement is not supported in GPU shaders", other.span()),
        }
        Ok(())
    }

    fn lit_float(&self, v: f64, t: Type) -> String {
        if t == Type::F64 {
            format!("{v:?}lf")
        } else {
            let s = format!("{:?}", v as f32);
            if s.contains(['.', 'e', 'i', 'N']) {
                s
            } else {
                format!("{s}.0")
            }
        }
    }

    fn expr(&mut self, e: &Expr) -> Result<String> {
        let t = e.ty();
        Ok(match &e.kind {
            ExprKind::Int(v) => match t {
                Type::I32 => format!("int({v})"),
                Type::U32 => format!("{v}u"),
                Type::BOOL => (*v != 0).to_string(),
                t if t.is_float() => self.lit_float(*v as f64, t),
                _ => format!("{}({v})", ty(self.lang, t, e.span)?),
            },
            ExprKind::Float(v) => self.lit_float(*v, t),
            ExprKind::Bool(b) => b.to_string(),
            ExprKind::Var(n) => var_name(n),
            ExprKind::Index(b, args) => {
                let (ExprKind::Var(n), [IndexArg::At(i)]) = (&b.kind, args.as_slice()) else {
                    return err("GPU shaders can only index device buffers, as `x[i]`", e.span);
                };
                let i = self.expr(i)?;
                match self.lang {
                    Lang::Glsl => format!("{}.d[int({i})]", var_name(n)),
                    Lang::Msl => format!("{}[{i}]", var_name(n)),
                }
            }
            ExprKind::Unary(op, x) => {
                let x = self.expr(x)?;
                match op {
                    UnOp::Neg => format!("(-{x})"),
                    UnOp::Not => format!("(!{x})"),
                    UnOp::BitNot => format!("(~{x})"),
                    _ => return err("pointers are not supported in GPU shaders", e.span),
                }
            }
            ExprKind::Binary(op, l, r) => {
                if *op == BinOp::MatMul {
                    return err("`@` is not supported in GPU shaders", e.span);
                }
                let (a, b) = (self.expr(l)?, self.expr(r)?);
                format!("({a} {} {b})", op.symbol())
            }
            ExprKind::Cast(x, _) => {
                let x = self.expr(x)?;
                format!("{}({x})", ty(self.lang, t, e.span)?)
            }
            ExprKind::Call(name, args) => self.call(name, args, e)?,
            _ => return err("this expression is not supported in GPU shaders", e.span),
        })
    }

    fn call(&mut self, name: &str, args: &[Expr], e: &Expr) -> Result<String> {
        let a: Vec<String> = args.iter().map(|x| self.expr(x)).collect::<Result<_>>()?;
        let t = e.ty();
        let i64 = self.i64();
        let one = self.lit_float(1.0, t);
        let msl = self.lang == Lang::Msl;
        if t == Type::F64 && ["exp", "log", "tanh", "sin", "cos", "sigmoid", "gelu"].contains(&name) {
            return err(format!("`{name}` of an `f64` is not available in GPU shaders (use f32)"), e.span);
        }
        Ok(match name {
            "global_id" => format!("(c2_block * {i64}({}) + {i64}({}))", self.ctx("size"), self.ctx("local")),
            "thread_id" => format!("{i64}({})", self.ctx("local")),
            "block_id" => "c2_block".into(),
            "block_dim" => format!("{i64}({})", self.ctx("size")),
            "grid_dim" => "c2_a.c2_grid".into(),
            "sqrt" | "exp" | "log" | "tanh" | "sin" | "cos" | "floor" | "ceil" | "sign" => format!("{name}({})", a[0]),
            "abs" => format!("abs({})", a[0]),
            "min" | "max" => format!("{name}({}, {})", a[0], a[1]),
            "fma" if t.is_float() => format!("fma({}, {}, {})", a[0], a[1], a[2]),
            "fma" => format!("({} * {} + {})", a[0], a[1], a[2]),
            // C's round: halves away from zero.
            "round" if msl => format!("round({})", a[0]),
            "round" => format!("(sign({x}) * floor(abs({x}) + {h}))", x = a[0], h = self.lit_float(0.5, t)),
            "relu" => format!("max({}, {})", a[0], self.lit_float(0.0, t)),
            "step" => format!("({} > {} ? {one} : {})", a[0], self.lit_float(0.0, t), self.lit_float(0.0, t)),
            "sigmoid" => format!("({one} / ({one} + exp(-({}))))", a[0]),
            "gelu" => format!("(0.5 * {x} * (1.0 + tanh(0.7978845608 * ({x} + 0.044715 * {x} * {x} * {x}))))", x = a[0]),
            _ => return err(format!("`{name}` is not available in GPU shaders"), e.span),
        })
    }

    fn ctx(&self, what: &str) -> &'static str {
        match (self.lang, what) {
            (Lang::Glsl, "size") => "gl_WorkGroupSize.x",
            (Lang::Glsl, _) => "gl_LocalInvocationID.x",
            (Lang::Msl, "size") => "c2_ls.x",
            (Lang::Msl, _) => "c2_lid.x",
        }
    }
}
