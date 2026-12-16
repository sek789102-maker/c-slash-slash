//! Compiler diagnostics: one error type with source-annotated, optionally colored output.
//!
//! ```text
//! main.c2:4:7: error: use of moved value `a`
//!    4 | print(a[0]);
//!      |       ^
//! note: `a` was moved here
//!    3 | let b = a;
//!      |         ^
//! help: borrow it with a `&T` parameter, or move a copy
//! ```

use crate::source::SourceMap;
use crate::token::Span;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

static COLOR: AtomicBool = AtomicBool::new(false);

/// Enables ANSI colors in rendered diagnostics (the CLI does this for terminals).
pub fn set_color(on: bool) {
    COLOR.store(on, Ordering::Relaxed);
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompileError {
    pub message: String,
    pub span: Span,
    /// Secondary locations, e.g. where a value was moved.
    pub notes: Vec<(String, Span)>,
    /// A suggestion shown after the error.
    pub help: Option<String>,
}

impl CompileError {
    pub fn new(message: impl Into<String>, span: Span) -> Self {
        CompileError { message: message.into(), span, notes: Vec::new(), help: None }
    }

    pub fn with_help(mut self, help: impl Into<String>) -> Self {
        self.help = Some(help.into());
        self
    }

    pub fn with_note(mut self, note: impl Into<String>, span: Span) -> Self {
        self.notes.push((note.into(), span));
        self
    }

    /// Renders `file:line:col: error: msg`, the source line with a caret under the
    /// offending token, then notes and help.
    pub fn render(&self, sources: &SourceMap) -> String {
        let c = Colors::get();
        let Span { file, line, col } = self.span;
        let path = path_of(sources, file);
        let mut out = format!("{}{path}:{line}:{col}:{} {}error:{} {}{}{}\n", c.bold, c.reset, c.red, c.reset, c.bold, self.message, c.reset);
        snippet(&mut out, sources, self.span, &c, c.red);
        for (note, span) in &self.notes {
            let p = path_of(sources, span.file);
            out.push_str(&format!("{}note:{} {note} ({p}:{}:{})\n", c.cyan, c.reset, span.line, span.col));
            snippet(&mut out, sources, *span, &c, c.cyan);
        }
        if let Some(h) = &self.help {
            out.push_str(&format!("{}help:{} {h}\n", c.green, c.reset));
        }
        out
    }
}

fn path_of(sources: &SourceMap, file: u32) -> String {
    if (file as usize) < sources.len() {
        sources.path(file).to_string()
    } else {
        "<input>".into()
    }
}

/// The source line of `span` and a caret (`^~~~`) under the token that starts there.
fn snippet(out: &mut String, sources: &SourceMap, span: Span, c: &Colors, mark: &str) {
    if (span.file as usize) >= sources.len() {
        return;
    }
    let Some(text) = sources.text(span.file).lines().nth(span.line.saturating_sub(1) as usize) else { return };
    let gutter = format!("{:>4} | ", span.line);
    out.push_str(&format!("{}{gutter}{}{text}\n", c.blue, c.reset));
    let start = (span.col as usize).saturating_sub(1);
    let rest: Vec<char> = text.chars().skip(start).collect();
    let word = rest.iter().take_while(|ch| ch.is_alphanumeric() || **ch == '_').count();
    let width = word.max(1);
    let pad: String = text.chars().take(start).map(|ch| if ch == '\t' { '\t' } else { ' ' }).collect();
    let bar = format!("{:>4} | ", "");
    out.push_str(&format!("{}{bar}{}{pad}{mark}^{}{}\n", c.blue, c.reset, "~".repeat(width - 1), c.reset));
}

struct Colors {
    bold: &'static str,
    red: &'static str,
    green: &'static str,
    cyan: &'static str,
    blue: &'static str,
    reset: &'static str,
}

impl Colors {
    fn get() -> Colors {
        if COLOR.load(Ordering::Relaxed) {
            Colors { bold: "\x1b[1m", red: "\x1b[1;31m", green: "\x1b[1;32m", cyan: "\x1b[1;36m", blue: "\x1b[34m", reset: "\x1b[0m" }
        } else {
            Colors { bold: "", red: "", green: "", cyan: "", blue: "", reset: "" }
        }
    }
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: {}", self.span.line, self.span.col, self.message)
    }
}

pub type Result<T> = std::result::Result<T, CompileError>;

/// Shorthand for an `Err(CompileError)`.
pub fn err<T>(message: impl Into<String>, span: Span) -> Result<T> {
    Err(CompileError::new(message, span))
}

/// "did you mean `x`?" — the closest candidate within a small edit distance.
pub fn suggest<'a>(name: &str, candidates: impl IntoIterator<Item = &'a str>) -> Option<String> {
    let limit = (name.chars().count() / 3).clamp(1, 3);
    candidates
        .into_iter()
        .filter(|c| *c != name && !c.is_empty())
        .map(|c| (edit_distance(name, c), c))
        .filter(|(d, _)| *d <= limit)
        .min()
        .map(|(_, c)| format!("did you mean `{c}`?"))
}

fn edit_distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            let sub = prev[j - 1] + usize::from(a[i - 1] != b[j - 1]);
            cur[j] = sub.min(prev[j] + 1).min(cur[j - 1] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suggestions_pick_the_closest_name() {
        assert_eq!(suggest("lenght", ["length", "width"]), Some("did you mean `length`?".into()));
        assert_eq!(suggest("x", ["abc"]), None);
        assert_eq!(edit_distance("kitten", "sitting"), 3);
    }

    #[test]
    fn render_underlines_the_token_and_shows_help() {
        let mut sources = SourceMap::default();
        let f = sources.add("a.c2".into(), "let total = cout + 1;\n".into());
        let e = CompileError::new("undeclared variable `cout`", Span { file: f, line: 1, col: 13 }).with_help("did you mean `count`?");
        let text = e.render(&sources);
        assert!(text.starts_with("a.c2:1:13: error: undeclared variable `cout`\n"), "{text}");
        assert!(text.contains("     |             ^~~~\n"), "{text}");
        assert!(text.ends_with("help: did you mean `count`?\n"), "{text}");
    }
}
