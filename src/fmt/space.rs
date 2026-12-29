//! Horizontal spacing: should one space separate two adjacent tokens on a line?

use super::roles::Role;
use crate::lexer::RawToken;
use crate::token::{Kw, Sym, TokenKind};

fn sym(t: &RawToken) -> Option<Sym> {
    match t.token.kind {
        TokenKind::Sym(s) => Some(s),
        _ => None,
    }
}

/// Ends an operand, so a following `(` / `[` attaches to it.
fn operand_end(t: &RawToken, role: Role) -> bool {
    match &t.token.kind {
        TokenKind::Ident(_) | TokenKind::Int(_) | TokenKind::Float(_) | TokenKind::Str(_) => true,
        TokenKind::Kw(k) => matches!(k, Kw::True | Kw::False),
        TokenKind::Sym(s) => {
            matches!(s, Sym::RParen | Sym::RBracket | Sym::Question)
                || matches!(role, Role::AngleClose | Role::AngleClose2 | Role::LiteralClose)
        }
        TokenKind::Eof => false,
    }
}

pub fn between(a: &RawToken, ra: Role, b: &RawToken, rb: Role) -> bool {
    let (sa, sb) = (sym(a), sym(b));
    // A whole-axis slice after a comma: `x[i, ..]`, `w[e, .., ..]`.
    if sa == Some(Sym::Comma) && sb == Some(Sym::DotDot) {
        return true;
    }
    if matches!(sb, Some(Sym::Comma | Sym::Semi | Sym::RParen | Sym::RBracket | Sym::Dot | Sym::DotDot)) {
        return false;
    }
    if matches!(sa, Some(Sym::LParen | Sym::LBracket | Sym::Dot | Sym::DotDot)) {
        return false;
    }
    if matches!(ra, Role::Unary | Role::Attr | Role::AngleOpen) {
        return false;
    }
    if matches!(rb, Role::AngleOpen | Role::AngleClose | Role::AngleClose2) {
        return false;
    }
    match sb {
        Some(Sym::LParen | Sym::LBracket) => !operand_end(a, ra) || matches!(a.token.kind, TokenKind::Str(_)),
        Some(Sym::Colon) => sa == Some(Sym::Comma),
        Some(Sym::RBrace) => sa != Some(Sym::LBrace),
        _ => true,
    }
}

/// Would printing token `next` right after the back-to-back tokens `glued` lex
/// differently (`- >` → `->`, `2 . 0` → `2.0`, `a b` → `ab`)?
pub fn would_fuse(toks: &[RawToken], glued: &[usize], next: usize) -> bool {
    let joined: String = glued.iter().chain([&next]).map(|&k| toks[k].text.as_str()).collect();
    match crate::lexer::tokenize_raw(&joined) {
        Ok(t) => {
            t.len() != glued.len() + 2 || glued.iter().chain([&next]).zip(&t).any(|(&k, r)| r.token.kind != toks[k].token.kind)
        }
        Err(_) => true,
    }
}
