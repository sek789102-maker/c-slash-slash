//! Code generation: typed AST (+ fused tensor kernels from `ir`) → one C++20 translation
//! unit (or CUDA C++ with `--target cuda`) that starts with the embedded runtime.
//!
//! Files: `mod.rs` (state, output helpers), `types.rs` (C++ types, literals, math),
//! `items.rs` (structs, consts, functions, main), `stmt.rs`, `loops.rs`, `expr.rs`,
//! `tensor.rs` (tensor values, conversions, stores), `kernels.rs` (IR plan → loops/GEMM).

mod expr;
mod ext;
mod items;
mod kernels;
mod loops;
mod model;
mod plan;
mod export;
pub mod shader;
mod stmt;
mod sys;
mod tensor;
#[cfg(test)]
mod tests;
mod types;

use crate::ast::Program;
use crate::source::SourceMap;
use crate::token::Span;
use crate::types::Type;
use std::collections::HashMap;
use std::fmt::Write;

#[derive(Debug, Clone, Default)]
pub struct Options {
    /// Runtime bounds checks on every tensor index.
    pub debug: bool,
    /// Where `@kernel` functions run (`--target`).
    pub gpu: Gpu,
    /// SPIR-V of each kernel for `Gpu::Vulkan` (kernel name, words), from the driver.
    pub spirv: Vec<(String, Vec<u32>)>,
    /// Emit `#line` directives mapping back to the `.c2` sources.
    pub line_directives: bool,
    /// Check every stored float for NaN / infinity (`--nan-check`).
    pub nan_check: bool,
    /// Turn off block planning (`--no-plan`): no folding of tensor `let`s, no early frees.
    pub no_plan: bool,
    /// Time every function and tensor statement (`--profile`).
    pub profile: bool,
    /// Build a library (`--lib`): no `main`; C wrappers for every `@export fn`.
    pub lib: bool,
}

/// Where `@kernel` functions run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Gpu {
    /// On the CPU thread pool (the default; also the interpreter's model).
    #[default]
    Emulated,
    /// CUDA C++ (`__global__`, `<<<grid, block>>>`) for NVIDIA GPUs.
    Cuda,
    /// The same source with the HIP runtime, for AMD GPUs.
    Hip,
    /// GLSL compute shaders (SPIR-V) and the Vulkan API: any vendor.
    Vulkan,
    /// Metal Shading Language kernels for Apple GPUs (`c2c emit` only).
    Metal,
}

impl Gpu {
    /// CUDA and HIP share the kernel dialect.
    pub fn cuda_like(self) -> bool {
        matches!(self, Gpu::Cuda | Gpu::Hip)
    }
}

/// Signature information codegen needs at call sites.
#[derive(Debug, Clone)]
struct Sig {
    params: Vec<Type>,
    is_extern: bool,
}

struct Gen<'a> {
    out: String,
    indent: usize,
    tmp: usize,
    opts: &'a Options,
    sources: &'a SourceMap,
    structs: HashMap<String, Vec<(String, Type)>>,
    sigs: HashMap<String, Sig>,
    /// Return type of the function being generated (`None` in main).
    ret: Option<Type>,
    in_kernel: bool,
    /// Block depth inside the current function (0 = body / top level of main).
    depth: usize,
    /// Destination of the compound tensor assignment being generated (`x` in `x += y`).
    self_leaf: Option<String>,
    /// Names block planning must not touch in the current function (`None`: no planning).
    plan_skip: Option<std::collections::HashSet<String>>,
    /// Names of the regions timed by `--profile`, by id.
    prof: Vec<String>,
}

/// The program as code generation plans it: single-use tensor `let`s folded into their
/// consumers (see `plan.rs`).
pub fn fold_program(program: &mut Program) {
    let user: std::collections::HashSet<String> = program.fns.iter().map(|f| f.name.clone()).chain(program.externs.iter().map(|e| e.name.clone())).collect();
    let builtin = |n: &str| !user.contains(n);
    for f in program.fns.iter_mut().filter(|f| !f.kernel) {
        if let Some(skip) = plan::unsafe_names(&f.body) {
            f.body = plan::fold_all(std::mem::take(&mut f.body), &skip, &builtin);
        }
    }
    if let Some(skip) = plan::unsafe_names(&program.main) {
        program.main = plan::fold_all(std::mem::take(&mut program.main), &skip, &builtin);
    }
}

pub fn generate(program: &Program, sources: &SourceMap, opts: &Options) -> String {
    let mut g = Gen {
        out: String::with_capacity(128 * 1024),
        indent: 0,
        tmp: 0,
        opts,
        sources,
        structs: HashMap::new(),
        sigs: HashMap::new(),
        ret: None,
        in_kernel: false,
        depth: 0,
        self_leaf: None,
        plan_skip: None,
        prof: Vec::new(),
    };
    g.program(program);
    g.out
}

impl Gen<'_> {
    fn line(&mut self, text: &str) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
        self.out.push_str(text);
        self.out.push('\n');
    }

    /// A preprocessor line at column 0.
    fn raw(&mut self, text: &str) {
        self.out.push_str(text);
        self.out.push('\n');
    }

    fn fresh(&mut self, what: &str) -> String {
        self.tmp += 1;
        format!("c2_{what}{}", self.tmp)
    }

    /// Runs `f` with an empty output buffer and returns what it wrote.
    fn capture(&mut self, f: impl FnOnce(&mut Self)) -> String {
        let saved = std::mem::take(&mut self.out);
        f(self);
        std::mem::replace(&mut self.out, saved)
    }

    /// `"file.c2", line` — the arguments runtime checks use to report a location.
    fn loc(&self, span: Span) -> String {
        format!("{}, {}", c_string(&self.path(span)), span.line)
    }

    fn path(&self, span: Span) -> String {
        if !self.sources.is_empty() && (span.file as usize) < self.sources.len() {
            self.sources.path(span.file).to_string()
        } else {
            "<input>".to_string()
        }
    }

    fn line_directive(&mut self, span: Span) {
        if self.opts.line_directives && span.line > 0 {
            let text = format!("#line {} {}", span.line, c_string(&self.path(span)));
            self.raw(&text);
        }
    }

}

pub fn var_name(name: &str) -> String {
    format!("v_{name}")
}

pub fn field_name(name: &str) -> String {
    format!("m_{name}")
}

pub fn fn_name(name: &str) -> String {
    format!("f_{name}")
}

pub fn struct_name(name: &str) -> String {
    format!("s_{name}")
}

/// Encodes text as a C++ string literal. Non-printable / non-ASCII bytes become 3-digit
/// octal escapes (so a following digit can never extend the escape).
pub fn c_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for &b in s.as_bytes() {
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\t' => out.push_str("\\t"),
            b'?' => out.push_str("\\?"),
            0x20..=0x7e => out.push(b as char),
            _ => {
                let _ = write!(out, "\\{b:03o}");
            }
        }
    }
    out.push('"');
    out
}
