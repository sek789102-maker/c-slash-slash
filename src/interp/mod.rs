//! A tree-walking interpreter for type-checked C// programs. It needs no C++ compiler,
//! so C// also runs where none is available (`c2c interp`, the Android app). Semantics
//! follow the compiled program: the same integer wrapping, float rounding, tensor
//! operators and printed text. `parallel for`, `simd for` and GPU kernels run
//! sequentially; `extern "C"` functions are limited to a few built-in ones.

mod call;
mod expr;
mod ext;
mod model;
mod nn;
pub mod num;
mod place;
mod profile;
mod sys;
mod tensor;
pub mod value;

use crate::ast::{ConstDecl, ExternFn, FnDecl, LoopMode, Program, Stmt};
use crate::diagnostics::CompileError;
use crate::source::SourceMap;
use crate::token::Span;
use crate::types::Type;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::sync::Arc;
use value::{cell, Buf, Loc, Value};

/// Why evaluation stopped early.
#[derive(Debug)]
pub enum Stop {
    Error(String, Option<Span>),
    Exit(i32),
}

impl Stop {
    /// Attaches a source location to an error that has none yet.
    fn at(self, span: Span) -> Stop {
        match self {
            Stop::Error(m, None) => Stop::Error(m, Some(span)),
            other => other,
        }
    }
}

pub type R<T> = Result<T, Stop>;

pub fn fail<T>(msg: impl Into<String>) -> R<T> {
    Err(Stop::Error(msg.into(), None))
}

/// Interpreter settings.
#[derive(Debug, Clone)]
pub struct Options {
    /// Where `save`/`load` paths starting with `/tmp/` go (default: the system temp dir).
    pub tmp_dir: Option<PathBuf>,
    /// Stop with an error once the program has printed this many bytes.
    pub max_output: usize,
    /// Set from another thread to stop the program.
    pub cancel: Option<Arc<AtomicBool>>,
    /// In-memory files that the program may `import` (relative paths).
    pub files: Vec<(String, String)>,
    /// Stop at the first NaN / infinity stored by a declaration or assignment.
    pub nan_check: bool,
    /// The program's arguments (`arg_count`, `arg`).
    pub args: Vec<String>,
    /// Write output to stdout as it is printed instead of collecting it.
    pub stream: bool,
    /// Also append the output here as it is printed, for another thread to show while
    /// the program runs (the Android app does).
    pub live: Option<Arc<Mutex<Vec<u8>>>>,
    /// Time every function call (`--profile`); the report is in `Outcome::profile`.
    pub profile: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { tmp_dir: None, max_output: 16 << 20, cancel: None, files: Vec::new(), nan_check: false, args: Vec::new(), stream: false, live: None, profile: false }
    }
}

/// The result of running a program.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    pub stdout: String,
    /// A rendered compile or runtime error.
    pub error: Option<String>,
    pub exit_code: i32,
    /// The `--profile` report.
    pub profile: Option<String>,
}

/// Type-checks and runs one in-memory program.
pub fn run_source(name: &str, text: &str, opts: &Options) -> Outcome {
    let loaded = crate::driver::load_text(name, text, &opts.files).and_then(|(mut p, mut s)| {
        crate::ad::analyze(&mut p, &mut s).map_err(|e| e.render(&s))?;
        Ok((p, s))
    });
    match loaded {
        Ok((program, sources)) => run_program(&program, &sources, opts),
        Err(e) => Outcome { stdout: String::new(), error: Some(e), exit_code: 1, profile: None },
    }
}

/// Stack of the interpreter thread: deep C// recursion becomes deep Rust recursion.
const STACK_BYTES: usize = if cfg!(target_pointer_width = "64") { 256 << 20 } else { 64 << 20 };

/// Runs a type-checked program (on its own thread with a large stack).
pub fn run_program(program: &Program, sources: &SourceMap, opts: &Options) -> Outcome {
    std::thread::scope(|s| {
        let worker = std::thread::Builder::new().stack_size(STACK_BYTES).spawn_scoped(s, || run_here(program, sources, opts));
        match worker.map(|h| h.join()) {
            Ok(Ok(outcome)) => outcome,
            _ => Outcome { stdout: String::new(), error: Some("error: internal interpreter error\n".into()), exit_code: 101, profile: None },
        }
    })
}

fn run_here(program: &Program, sources: &SourceMap, opts: &Options) -> Outcome {
    let mut it = Interp::new(program, opts);
    let result = it.block(&program.main);
    let (error, exit_code) = match result {
        Ok(_) => (None, 0),
        Err(Stop::Exit(code)) => (None, code),
        Err(Stop::Error(msg, span)) => {
            let msg = format!("runtime error: {msg}");
            let text = match span {
                Some(span) => CompileError::new(msg, span).render(sources),
                None => format!("error: {msg}\n"),
            };
            (Some(text), 101)
        }
    };
    let profile = it.prof.as_ref().map(|p| p.report(sources, it.start.elapsed().as_secs_f64()));
    Outcome { stdout: String::from_utf8_lossy(&it.out).into_owned(), error, exit_code, profile }
}

/// `--nan-check`: the first non-finite float in `v` (counting float leaves in order).
fn nan_scan(v: &Value, what: &str) -> R<()> {
    fn scan(v: &Value, k: &mut usize) -> Option<usize> {
        match v {
            Value::S(value::Scalar::F(x)) => {
                *k += 1;
                (!x.is_finite()).then_some(*k - 1)
            }
            Value::T(t) => t.to_vec().iter().find_map(|s| match s {
                value::Scalar::F(x) => {
                    *k += 1;
                    (!x.is_finite()).then_some(*k - 1)
                }
                _ => None,
            }),
            Value::Struct(fs) => fs.iter().find_map(|f| scan(f, k)),
            _ => None,
        }
    }
    match scan(v, &mut 0) {
        Some(at) if matches!(v, Value::T(_) | Value::Struct(_)) => fail(format!("NaN or infinity in {what} (element {at})")),
        Some(_) => fail(format!("NaN or infinity in {what}")),
        None => Ok(()),
    }
}

/// How a statement finished.
enum Flow {
    Next,
    Break,
    Continue,
    Return(Value),
}

/// Launch coordinates inside an emulated GPU kernel: block, thread, block size, grid size.
#[derive(Clone, Copy)]
struct KCtx {
    block: i64,
    thread: i64,
    bdim: i64,
    gdim: i64,
}

const MAX_DEPTH: usize = if cfg!(target_pointer_width = "64") { 2000 } else { 500 };

struct Interp<'p> {
    fns: HashMap<&'p str, &'p FnDecl>,
    externs: HashMap<&'p str, &'p ExternFn>,
    consts: HashMap<&'p str, &'p ConstDecl>,
    const_vals: HashMap<&'p str, Value>,
    /// Field names and types of every struct, in declaration order.
    structs: HashMap<&'p str, Vec<(&'p str, Type)>>,
    /// Visible variables; a function call only sees entries from `base` on.
    env: Vec<(&'p str, Loc)>,
    base: usize,
    depth: usize,
    current: Option<&'p FnDecl>,
    kctx: Option<KCtx>,
    mmio: Option<Buf>,
    out: Vec<u8>,
    /// Autodiff tape (`__tape_push` / `__tape_pop`).
    tape: Vec<Value>,
    /// Open sockets by handle.
    net: Vec<Option<sys::Sock>>,
    /// Bytes printed so far when streaming.
    printed: usize,
    opts: &'p Options,
    start: std::time::Instant,
    prof: Option<profile::Profiler<'p>>,
}

impl<'p> Interp<'p> {
    fn new(p: &'p Program, opts: &'p Options) -> Self {
        let structs = p
            .structs
            .iter()
            .map(|s| (s.name.as_str(), s.fields.iter().map(|f| (f.name.as_str(), f.resolved.unwrap())).collect()))
            .collect();
        Interp {
            fns: p.fns.iter().map(|f| (f.name.as_str(), f)).collect(),
            externs: p.externs.iter().map(|f| (f.name.as_str(), f)).collect(),
            consts: p.consts.iter().map(|c| (c.name.as_str(), c)).collect(),
            const_vals: HashMap::new(),
            structs,
            env: Vec::new(),
            base: 0,
            depth: 0,
            current: None,
            kctx: None,
            mmio: None,
            out: Vec::new(),
            tape: Vec::new(),
            net: Vec::new(),
            printed: 0,
            opts,
            start: std::time::Instant::now(),
            prof: opts.profile.then(profile::Profiler::default),
        }
    }

    fn lookup(&self, name: &str) -> Option<&Loc> {
        self.env[self.base..].iter().rev().find(|(n, _)| *n == name).map(|(_, l)| l)
    }

    /// Checks the cancel flag (called once per loop iteration and call).
    fn tick(&self) -> R<()> {
        match &self.opts.cancel {
            Some(c) if c.load(Ordering::Relaxed) => fail("stopped"),
            _ => Ok(()),
        }
    }

    fn emit(&mut self, text: &str) -> R<()> {
        self.emit_bytes(text.as_bytes())
    }

    fn emit_bytes(&mut self, bytes: &[u8]) -> R<()> {
        if self.opts.stream {
            use std::io::Write;
            let mut out = std::io::stdout().lock();
            let _ = out.write_all(bytes);
            let _ = out.flush();
            self.printed += bytes.len();
            return Ok(());
        }
        self.out.extend_from_slice(bytes);
        if let Some(live) = &self.opts.live {
            live.lock().unwrap().extend_from_slice(bytes);
        }
        if self.out.len() > self.opts.max_output {
            return fail("output limit reached");
        }
        Ok(())
    }

    fn block(&mut self, stmts: &'p [Stmt]) -> R<Flow> {
        let mark = self.env.len();
        let mut flow = Ok(Flow::Next);
        for s in stmts {
            flow = self.stmt(s).map_err(|e| e.at(s.span()));
            if !matches!(flow, Ok(Flow::Next)) {
                break;
            }
        }
        self.env.truncate(mark);
        flow
    }

    fn stmt(&mut self, s: &'p Stmt) -> R<Flow> {
        match s {
            Stmt::Decl { name, resolved, init, .. } => {
                let t = resolved.unwrap();
                let v = match init {
                    Some(e) => self.init_value(t, e)?,
                    None => self.zero(t),
                };
                if self.opts.nan_check && init.is_some() {
                    nan_scan(&v, &crate::ad::remap::describe(name))?;
                }
                self.env.push((name.as_str(), cell(v)));
            }
            Stmt::Assign { target, op, value, .. } => {
                self.assign(target, *op, value)?;
                if self.opts.nan_check && !matches!(target.ty().kind(), crate::types::Kind::Ptr { .. }) {
                    let v = self.eval(target)?;
                    nan_scan(&v, &crate::ad::remap::describe(&crate::ad::print::expr(target)))?;
                }
            }
            Stmt::Expr(e) => {
                self.eval(e)?;
            }
            Stmt::Print { args, .. } => {
                let mut line = String::new();
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        line.push(' ');
                    }
                    let v = self.eval(a)?;
                    match v {
                        Value::Str(s) => line.push_str(&s),
                        Value::S(s) => line.push_str(&num::format(a.ty(), s)),
                        Value::Ptr(p) => line.push_str(&format!("0x{:x}", p.address())),
                        _ => return fail("cannot print this value"),
                    }
                }
                line.push('\n');
                self.emit(&line)?;
            }
            Stmt::If { cond, then, els, .. } => {
                if self.eval_scalar(cond)?.b() {
                    return self.block(then);
                } else if let Some(els) = els {
                    return self.block(els);
                }
            }
            Stmt::While { cond, body, .. } => {
                while self.eval_scalar(cond)?.b() {
                    self.tick()?;
                    match self.block(body)? {
                        Flow::Break => break,
                        Flow::Return(v) => return Ok(Flow::Return(v)),
                        _ => {}
                    }
                }
            }
            Stmt::For(l) => {
                let t = l.var_ty.unwrap();
                let (lo, hi) = (self.eval_scalar(&l.start)?.i(), self.eval_scalar(&l.end)?.i());
                let below = |i: i64| if t.is_signed() { i < hi } else { (i as u64) < (hi as u64) };
                let mut i = lo;
                // The loop variable is immutable and cannot be borrowed, so one cell is
                // reused for every iteration.
                let var = cell(Value::S(value::Scalar::I(i)));
                let mark = self.env.len();
                self.env.push((l.var.as_str(), var.clone()));
                while below(i) {
                    self.tick()?;
                    var.write(Value::S(value::Scalar::I(i)))?;
                    let flow = self.block(&l.body);
                    if flow.is_err() {
                        self.env.truncate(mark);
                    }
                    match flow? {
                        Flow::Break if l.mode == LoopMode::Seq => break,
                        Flow::Return(v) => {
                            self.env.truncate(mark);
                            return Ok(Flow::Return(v));
                        }
                        _ => {}
                    }
                    i = num::wrap(t, i.wrapping_add(1));
                }
                self.env.truncate(mark);
            }
            Stmt::Break(_) => return Ok(Flow::Break),
            Stmt::Continue(_) => return Ok(Flow::Continue),
            Stmt::Return(v, _) => {
                let ret = self.ret_type();
                let v = match (v, ret) {
                    (Some(e), Some(t)) => self.init_value(t, e)?,
                    _ => Value::Void,
                };
                return Ok(Flow::Return(v));
            }
            Stmt::Block(b, _) => return self.block(b),
            Stmt::Launch { kernel, grid, block, args, .. } => self.launch(kernel, grid, block, args)?,
        }
        Ok(Flow::Next)
    }

    /// The declared return type of the function being executed (`None` in main).
    fn ret_type(&self) -> Option<Type> {
        self.current.and_then(|f| f.ret_resolved)
    }
}
