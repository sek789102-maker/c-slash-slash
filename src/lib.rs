//! The C// (C-Slash-Slash) compiler as a library: everything the `c2c` CLI does is
//! available here for tools, tests and fuzzers.
//!
//! Pipeline: [`lexer`] → [`parser`] → [`sema`] → [`ir`] (fusion) → [`codegen`] → host
//! compiler ([`driver`]). Developer tools: [`fmt`] (formatter), [`pkg`] (packages),
//! [`stdlib`] (embedded standard library).

pub mod ad;
pub mod ast;
pub mod bindings;
pub mod codegen;
pub mod diagnostics;
pub mod driver;
pub mod fmt;
pub mod gpubuild;
pub mod interp;
pub mod ir;
pub mod jni;
pub mod lexer;
pub mod parser;
pub mod pkg;
pub mod runtime;
pub mod sema;
pub mod source;
pub mod stdlib;
pub mod token;
pub mod types;

/// Runs lexer, parser and sema on one in-memory file (no imports). Used by fuzzers and
/// editor tooling; never panics on any input.
pub fn check_source(text: &str) -> diagnostics::Result<ast::Program> {
    let tokens = lexer::tokenize(text, 0)?;
    let module = parser::parse_module(tokens)?;
    let mut program = driver::merge(vec![module]);
    let mut sources = source::SourceMap::default();
    sources.add("<input>".into(), text.into());
    ad::analyze(&mut program, &mut sources)?;
    Ok(program)
}
