//! Lossless tokenization for tools (formatter): every token keeps its exact source text
//! and the comments / line breaks that precede it.

use super::Lexer;
use crate::diagnostics::Result;
use crate::token::{Token, TokenKind};

/// Something between two tokens that a formatter must not lose.
#[derive(Debug, Clone, PartialEq)]
pub enum Trivia {
    /// `n` line breaks in a row.
    Newlines(usize),
    /// A `// line` or `/* block */` comment, verbatim; `gap` is the number of blanks
    /// before it on its line (kept for aligned trailing comments).
    Comment { text: String, gap: usize },
}

#[derive(Debug, Clone, PartialEq)]
pub struct RawToken {
    pub token: Token,
    /// Exact source text (`0xFF_FF` stays `0xFF_FF`).
    pub text: String,
    pub leading: Vec<Trivia>,
}

/// Tokenizes `src` keeping text and trivia. The last token is `Eof` (its `leading`
/// holds trailing comments).
pub fn tokenize_raw(src: &str) -> Result<Vec<RawToken>> {
    let mut lx = Lexer { chars: src.chars().collect(), pos: 0, file: 0, line: 1, col: 1 };
    let mut out = Vec::new();
    loop {
        let before = lx.pos;
        lx.skip_trivia()?;
        let leading = trivia(&lx.chars[before..lx.pos]);
        let span = lx.span();
        let start = lx.pos;
        let Some(c) = lx.peek() else {
            out.push(RawToken { token: Token { kind: TokenKind::Eof, span }, text: String::new(), leading });
            return Ok(out);
        };
        let kind = if c.is_ascii_digit() {
            lx.number(span)?
        } else if c.is_alphabetic() || c == '_' {
            lx.ident()
        } else if c == '"' {
            lx.string(span)?
        } else {
            lx.symbol(span)?
        };
        let text: String = lx.chars[start..lx.pos].iter().collect();
        out.push(RawToken { token: Token { kind, span }, text, leading });
    }
}

fn trivia(chars: &[char]) -> Vec<Trivia> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        match (chars[i], chars.get(i + 1)) {
            ('\n', _) => {
                match out.last_mut() {
                    Some(Trivia::Newlines(n)) => *n += 1,
                    _ => out.push(Trivia::Newlines(1)),
                }
                i += 1;
            }
            ('/', Some('/')) => {
                let gap = blanks_before(chars, i);
                let end = chars[i..].iter().position(|c| *c == '\n').map_or(chars.len(), |p| i + p);
                let text = chars[i..end].iter().collect::<String>().trim_end().to_string();
                out.push(Trivia::Comment { text, gap });
                i = end;
            }
            ('/', Some('*')) => {
                let gap = blanks_before(chars, i);
                let end = (i + 2..chars.len().saturating_sub(1))
                    .find(|&k| chars[k] == '*' && chars[k + 1] == '/')
                    .map_or(chars.len(), |k| k + 2);
                out.push(Trivia::Comment { text: chars[i..end].iter().collect(), gap });
                i = end;
            }
            _ => i += 1,
        }
    }
    out
}

fn blanks_before(chars: &[char], i: usize) -> usize {
    chars[..i].iter().rev().take_while(|c| **c == ' ' || **c == '\t').count()
}
