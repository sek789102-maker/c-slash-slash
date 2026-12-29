//! Automatic differentiation by source transformation. After sema, every `grad`,
//! `value_and_grad`, `hvp`, `jvp` and `gradcheck` call requests derivative functions,
//! which are generated as C// source (`<autodiff-N>` files, shown by `c2c emit --grad`),
//! parsed, merged and type-checked again; sema then rewrites the calls to them.
//!
//! Reverse mode is split: `__fwd_f` runs `f` and records on a typed LIFO tape what the
//! reverse sweep needs (overwritten values, branch decisions, loop trip counts, the
//! locals of each block at its exit); `__rev_f_<mask>` pops them in reverse order and
//! accumulates adjoints into `&mut` adjoint parameters for the active parameters.
//! Forward mode (`jvp.rs`) differentiates any function, including generated reverse
//! sweeps, which gives Hessian-vector products (forward-over-reverse).
//!
//! Files: `print.rs` (typed AST → source), `prep.rs` (checks, normalization, activity),
//! `rev.rs` (forward / reverse sweeps), `adjoint.rs` (expression adjoints),
//! `jvp.rs` (tangents), `wrap.rs` (user-facing wrappers, custom rules, checkpointing).

mod activity;
mod adjoint;
mod fwd;
mod jvp;
mod model;
pub mod print;
mod prep;
pub mod remap;
mod rev;
mod tangent;
mod vmap;
mod wrap;

use crate::ast::{Expr, ExprKind, FnDecl, Program, Stmt};
use crate::diagnostics::{CompileError, Result};
use crate::source::SourceMap;
use crate::types::{Kind, Storage, Type};
use std::collections::{HashMap, HashSet};

pub use crate::sema::AD_BUILTINS;
pub use vmap::batched;

/// Work items of one generation round.
#[derive(Debug, Clone, PartialEq)]
enum Job {
    Fwd(String),
    Rev(String, Vec<bool>),
    /// The ordinary sweeps of a `@checkpoint` function (`__cfwd_f`, `__crev_f_M`).
    PlainFwd(String),
    PlainRev(String, Vec<bool>),
    Jvp(String, Vec<bool>),
    Wrapper(String, String),
}

pub struct Ctx<'p> {
    pub fns: HashMap<String, &'p FnDecl>,
    pub structs: HashMap<String, Vec<(String, Type)>>,
    counter: usize,
    out: String,
    done: HashSet<String>,
    queue: Vec<Job>,
    /// Normalized bodies (returns lifted, calls hoisted), shared by both sweeps.
    prepared: HashMap<String, std::rc::Rc<FnDecl>>,
    /// The user statement each line of `out` comes from.
    lines: Vec<Option<crate::token::Span>>,
    pub origin: Option<crate::token::Span>,
}

pub fn mask_text(mask: &[bool]) -> String {
    mask.iter().map(|m| if *m { '1' } else { '0' }).collect()
}

impl<'p> Ctx<'p> {
    fn new(p: &'p Program) -> Self {
        let structs = p
            .structs
            .iter()
            .map(|s| (s.name.clone(), s.fields.iter().map(|f| (f.name.clone(), f.resolved.unwrap())).collect()))
            .collect();
        Ctx {
            fns: p.fns.iter().map(|f| (f.name.clone(), f)).collect(),
            structs,
            counter: 0,
            out: String::new(),
            done: p.fns.iter().map(|f| f.name.clone()).collect(),
            queue: Vec::new(),
            prepared: HashMap::new(),
            lines: Vec::new(),
            origin: None,
        }
    }

    /// Already indented source lines (each ending in a newline).
    pub fn raw(&mut self, text: &str) {
        self.lines.extend(std::iter::repeat_n(self.origin, text.matches('\n').count()));
        self.out.push_str(text);
    }

    pub fn line(&mut self, indent: usize, text: &str) {
        let origin = if indent == 0 { None } else { self.origin };
        self.lines.extend(std::iter::repeat_n(origin, text.matches('\n').count() + 1));
        for _ in 0..indent {
            self.out.push_str("    ");
        }
        self.out.push_str(text);
        self.out.push('\n');
    }

    /// The checked, normalized form of user function `name`.
    pub fn prepare(&mut self, name: &str) -> Result<std::rc::Rc<FnDecl>> {
        if let Some(p) = self.prepared.get(name) {
            return Ok(p.clone());
        }
        let f = self.func(name);
        self.check_supported(f)?;
        let mut g = f.clone();
        g.body = prep::lift_returns(g.body);
        g.body = self.hoist(std::mem::take(&mut g.body));
        let rc = std::rc::Rc::new(g);
        self.prepared.insert(name.to_string(), rc.clone());
        Ok(rc)
    }

    pub fn fresh(&mut self, what: &str) -> String {
        self.counter += 1;
        format!("__{what}{}", self.counter)
    }

    pub fn has_float_leaves(&self, t: Type) -> bool {
        match t.kind() {
            Kind::Tensor { elem, .. } => elem.is_float(),
            Kind::Struct(n) => self.structs[&n].iter().any(|(_, f)| self.has_float_leaves(*f)),
            Kind::Ref { inner, .. } => self.has_float_leaves(inner),
            _ => t.is_float(),
        }
    }

    pub fn is_data(&self, t: Type) -> bool {
        match t.kind() {
            Kind::Tensor { .. } | Kind::Bool => true,
            Kind::Struct(n) => self.structs[&n].iter().all(|(_, f)| self.is_data(*f)),
            _ => t.is_numeric(),
        }
    }

    pub fn is_move_only(&self, t: Type) -> bool {
        match t.kind() {
            Kind::Tensor { storage, .. } => storage == Storage::Heap,
            Kind::Struct(n) => self.structs[&n].iter().any(|(_, f)| self.is_move_only(*f)),
            Kind::Device(_) => true,
            _ => false,
        }
    }

    pub fn func(&self, name: &str) -> &'p FnDecl {
        self.fns[name]
    }

    fn want(&mut self, job: Job) {
        let name = job_name(&job);
        if !self.done.contains(&name) && !self.queue.contains(&job) {
            self.queue.push(job);
        }
    }

    fn drain(&mut self) -> Result<()> {
        while let Some(job) = self.queue.pop() {
            let name = job_name(&job);
            if !self.done.insert(name) {
                continue;
            }
            self.origin = None;
            match job {
                Job::Fwd(f) => self.gen_fwd(&f, false)?,
                Job::Rev(f, m) => self.gen_rev(&f, &m, false)?,
                Job::PlainFwd(f) => self.gen_fwd(&f, true)?,
                Job::PlainRev(f, m) => self.gen_rev(&f, &m, true)?,
                Job::Jvp(f, m) => self.gen_jvp(&f, &m)?,
                Job::Wrapper(kind, f) => self.gen_wrapper(&kind, &f)?,
            }
        }
        Ok(())
    }
}

fn job_name(job: &Job) -> String {
    match job {
        Job::Fwd(f) => format!("__fwd_{f}"),
        Job::Rev(f, m) => format!("__rev_{f}_{}", mask_text(m)),
        Job::PlainFwd(f) => format!("__cfwd_{f}"),
        Job::PlainRev(f, m) => format!("__crev_{f}_{}", mask_text(m)),
        Job::Jvp(f, m) => format!("__jvp_{f}_{}", mask_text(m)),
        Job::Wrapper(k, f) => format!("__{k}_{f}"),
    }
}

/// `(builtin, function, span)` of every derivative request left in a typed program.
fn requests(p: &Program) -> Vec<(String, String, crate::token::Span)> {
    let mut out = Vec::new();
    let mut visit = |e: &Expr| {
        if let ExprKind::Call(name, args) = &e.kind {
            if AD_BUILTINS.contains(&name.as_str()) {
                if let Some(ExprKind::Var(f)) = args.first().map(|a| &a.kind) {
                    out.push((name.clone(), f.clone(), e.span));
                }
            }
        }
    };
    for f in &p.fns {
        walk_stmts(&f.body, &mut visit);
    }
    walk_stmts(&p.main, &mut visit);
    out
}

fn walk_stmts(body: &[Stmt], f: &mut dyn FnMut(&Expr)) {
    for s in body {
        prep::visit_exprs(s, f);
        match s {
            Stmt::If { then, els, .. } => {
                walk_stmts(then, f);
                if let Some(e) = els {
                    walk_stmts(e, f);
                }
            }
            Stmt::While { body, .. } | Stmt::Block(body, _) => walk_stmts(body, f),
            Stmt::For(l) => walk_stmts(&l.body, f),
            _ => {}
        }
    }
}

/// Front end: sema, then derivative generation rounds until every request is served.
/// Returns the generated source (empty if the program uses no autodiff).
pub fn analyze(program: &mut Program, sources: &mut SourceMap) -> std::result::Result<String, CompileError> {
    let pristine = program.clone();
    crate::sema::check_program(program)?;
    let mut generated = String::new();
    let mut modules = Vec::new();
    let mut counter = 0;
    for round in 1..=6 {
        let mut reqs = requests(program);
        if reqs.is_empty() {
            return Ok(generated);
        }
        // `vmap` wrappers first: derivatives of code that uses them then see plain calls.
        if reqs.iter().any(|(k, ..)| k == "vmap") {
            reqs.retain(|(k, ..)| k == "vmap");
        }
        let mut cx = Ctx::new(program);
        cx.counter = counter;
        for (kind, f, span) in &reqs {
            cx.request(kind, f, *span)?;
        }
        cx.drain()?;
        if cx.out.is_empty() {
            let (k, f, span) = &reqs[0];
            return Err(CompileError::new(format!("internal error: `{k}({f}, ...)` could not be generated"), *span));
        }
        let text = std::mem::take(&mut cx.out);
        counter = cx.counter;
        generated.push_str(&format!("// ---- round {round} ----\n{text}"));
        let id = sources.add(format!("<autodiff-{round}>"), text);
        let tokens = crate::lexer::tokenize(sources.text(id), id)?;
        let mut module = crate::parser::parse_module(tokens)?;
        remap::module(&mut module, id, &cx.lines);
        modules.push(module);
        let mut p = pristine.clone();
        for m in &modules {
            p.fns.extend(m.fns.iter().cloned());
        }
        crate::sema::check_program(&mut p)?;
        *program = p;
    }
    Err(CompileError::new("internal error: autodiff did not converge", crate::token::Span::default()))
}
