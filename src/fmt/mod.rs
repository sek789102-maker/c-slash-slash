//! `c2c fmt` — the canonical C// formatter.
//!
//! The formatter is conservative: it keeps the author's line structure (where lines
//! break, one-line `if x { y; }` blocks, aligned trailing comments) and normalizes
//! everything inside it:
//!
//! * 4-space indentation from brace / parenthesis nesting (continuation lines +4),
//! * canonical spacing around operators, commas, colons, generics and attributes,
//! * at most one blank line, none right after `{` or before `}`,
//! * two statements on one line of a multi-line block are split,
//! * no trailing whitespace, exactly one final newline.
//!
//! It never changes the token stream, so formatted code means exactly the same thing.

mod roles;
mod space;
#[cfg(test)]
mod tests;

use crate::diagnostics::Result;
use crate::lexer::{tokenize_raw, RawToken, Trivia};
use crate::token::{Sym, TokenKind};
use roles::Role;

const INDENT: usize = 4;

/// Formats one C// source file.
pub fn format_source(src: &str) -> Result<String> {
    let toks = tokenize_raw(src)?;
    let roles = roles::classify(&toks);
    let mut p = Printer::default();
    for (i, tok) in toks.iter().enumerate() {
        p.trivia(&tok.leading);
        if tok.token.kind == TokenKind::Eof {
            break;
        }
        p.split_statements(&toks, &roles, i);
        p.token(&toks, &roles, i);
    }
    Ok(p.finish())
}

#[derive(Clone, Copy)]
struct Group {
    /// Indentation of the line holding the opening bracket.
    base: usize,
    /// Output line the group was opened on.
    line: usize,
    brace: bool,
}

#[derive(Default)]
struct Printer {
    lines: Vec<String>,
    cur: String,
    cur_indent: usize,
    groups: Vec<Group>,
    pending_blank: bool,
    /// Index of the last code token printed.
    last: Option<usize>,
    /// A block comment ended the current line's text: separate the next token.
    after_comment: bool,
    /// Tokens printed back to back since the last space (checked for re-lexing).
    glued: Vec<usize>,
}

impl Printer {
    fn line_no(&self) -> usize {
        self.lines.len()
    }

    fn end_line(&mut self) {
        if !self.cur.is_empty() {
            let line = std::mem::take(&mut self.cur);
            self.lines.push(line.trim_end().to_string());
        }
        self.after_comment = false;
    }

    fn content_indent(&self) -> usize {
        self.groups.last().map_or(0, |g| g.base + INDENT)
    }

    /// Starts a new output line at `indent` (emitting a pending blank line first).
    fn start_line(&mut self, indent: usize, closer: bool) {
        let after_open = self.lines.last().is_none_or(|l| l.ends_with('{'));
        if self.pending_blank && !after_open && !closer {
            self.lines.push(String::new());
        }
        self.pending_blank = false;
        self.cur_indent = indent;
        self.cur = " ".repeat(indent);
    }

    fn trivia(&mut self, leading: &[Trivia]) {
        for t in leading {
            match t {
                Trivia::Newlines(n) => {
                    self.end_line();
                    self.pending_blank |= *n >= 2 && !self.lines.is_empty();
                }
                Trivia::Comment { text, gap } => {
                    if self.cur.is_empty() {
                        self.start_line(self.content_indent(), false);
                        self.cur.push_str(text);
                    } else {
                        self.cur.push_str(&" ".repeat((*gap).max(1)));
                        self.cur.push_str(text);
                    }
                    self.after_comment = true;
                }
            }
        }
    }

    /// `a = 1; b = 2;` inside a multi-line block becomes two lines, and the `}` of a
    /// multi-line block gets its own line.
    fn split_statements(&mut self, toks: &[RawToken], roles: &[Role], i: usize) {
        let Some(last) = self.last else { return };
        let open_elsewhere = self.groups.last().is_some_and(|g| g.brace && g.line != self.line_no());
        if matches!(roles[i], Role::BlockClose | Role::StructClose) && open_elsewhere && !self.cur.trim().is_empty() {
            self.end_line();
            return;
        }
        let after_semi = matches!(toks[last].token.kind, TokenKind::Sym(Sym::Semi));
        let closes = matches!(roles[i], Role::BlockClose | Role::StructClose | Role::LiteralClose);
        let multi_line_block = self.groups.last().is_none_or(|g| g.brace && g.line != self.line_no());
        if after_semi && !closes && !self.cur.is_empty() && multi_line_block && !self.after_comment {
            self.end_line();
        }
    }

    fn token(&mut self, toks: &[RawToken], roles: &[Role], i: usize) {
        let kind = &toks[i].token.kind;
        let role = roles[i];
        let closer = matches!(kind, TokenKind::Sym(Sym::RParen | Sym::RBracket | Sym::RBrace));
        if self.cur.is_empty() {
            let indent = if closer {
                self.groups.last().map_or(0, |g| g.base)
            } else {
                self.content_indent() + if self.continues(toks, roles) { INDENT } else { 0 }
            };
            self.start_line(indent, closer);
            self.glued.clear();
        } else if self.after_comment
            || self.last.is_some_and(|l| space::between(&toks[l], roles[l], &toks[i], role))
            || space::would_fuse(toks, &self.glued, i)
        {
            self.cur.push(' ');
            self.glued.clear();
        }
        self.glued.push(i);
        self.after_comment = false;
        self.cur.push_str(&toks[i].text);
        self.last = Some(i);
        match kind {
            TokenKind::Sym(Sym::LParen | Sym::LBracket | Sym::LBrace) => {
                let brace = matches!(kind, TokenKind::Sym(Sym::LBrace)) && role != Role::LiteralOpen;
                self.groups.push(Group { base: self.cur_indent, line: self.line_no(), brace });
            }
            _ if closer => {
                self.groups.pop();
            }
            _ => {}
        }
    }

    /// Does a new line continue an unfinished statement (`let x = a +⏎ b;`)?
    fn continues(&self, toks: &[RawToken], roles: &[Role]) -> bool {
        let Some(last) = self.last else { return false };
        if !self.groups.last().is_none_or(|g| g.brace) {
            return false;
        }
        let ends_item = matches!(toks[last].token.kind, TokenKind::Sym(Sym::Semi | Sym::LBrace | Sym::RBrace | Sym::Comma));
        let after_attr = last > 0 && roles[last - 1] == Role::Attr;
        !ends_item && !after_attr
    }

    fn finish(mut self) -> String {
        self.end_line();
        while self.lines.last().is_some_and(|l| l.is_empty()) {
            self.lines.pop();
        }
        let mut out = self.lines.join("\n");
        out.push('\n');
        out
    }
}
