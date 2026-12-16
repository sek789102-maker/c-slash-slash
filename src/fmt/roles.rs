//! Pre-pass of the formatter: classifies every token by its syntactic role, which the
//! spacing rules depend on (unary vs binary operators, generic angle brackets, block vs
//! struct-literal braces, `@` attributes).

use crate::lexer::RawToken;
use crate::token::{Kw, Sym, TokenKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Normal,
    /// Prefix `- ! ~ & *`.
    Unary,
    AngleOpen,
    AngleClose,
    /// `>>` closing two generic lists.
    AngleClose2,
    /// `@` of `@kernel`.
    Attr,
    BlockOpen,
    BlockClose,
    /// `{` / `}` of a `struct` declaration body (one field per line).
    StructOpen,
    StructClose,
    /// `{` / `}` of a struct literal `P { x: 1 }` (stays inline).
    LiteralOpen,
    LiteralClose,
}

const GENERIC_TYPES: &[&str] = &["tensor", "vec", "atomic", "device"];

pub fn classify(toks: &[RawToken]) -> Vec<Role> {
    let mut roles = vec![Role::Normal; toks.len()];
    let mut angles = 0usize;
    let mut braces: Vec<Role> = Vec::new();
    for i in 0..toks.len() {
        let kind = &toks[i].token.kind;
        let prev = i.checked_sub(1).map(|p| (&toks[p].token.kind, roles[p]));
        let sym = |k: &TokenKind| match k {
            TokenKind::Sym(s) => Some(*s),
            _ => None,
        };
        roles[i] = match sym(kind) {
            Some(Sym::Lt) if matches!(prev, Some((TokenKind::Ident(n), _)) if GENERIC_TYPES.contains(&n.as_str())) => {
                angles += 1;
                Role::AngleOpen
            }
            Some(Sym::Gt) if angles > 0 => {
                angles -= 1;
                Role::AngleClose
            }
            // `vec<f32>= x` lexes as `>=`: the generic still closes there.
            Some(Sym::GtEq) if angles > 0 => {
                angles -= 1;
                Role::AngleClose
            }
            Some(Sym::Shr | Sym::ShrEq) if angles >= 2 => {
                angles -= 2;
                Role::AngleClose2
            }
            Some(Sym::At) if prev.is_none_or(|(k, r)| starts_item(k, r)) => Role::Attr,
            Some(Sym::Minus | Sym::Bang | Sym::Tilde | Sym::Amp | Sym::Star) if !prev.is_some_and(|(k, r)| ends_operand(k, r)) => {
                Role::Unary
            }
            Some(Sym::LBrace) => {
                let role = brace_kind(toks, i);
                braces.push(role);
                role
            }
            Some(Sym::RBrace) => match braces.pop() {
                Some(Role::LiteralOpen) => Role::LiteralClose,
                Some(Role::StructOpen) => Role::StructClose,
                _ => Role::BlockClose,
            },
            _ => Role::Normal,
        };
    }
    roles
}

fn starts_item(k: &TokenKind, r: Role) -> bool {
    matches!(k, TokenKind::Sym(Sym::Semi)) || matches!(r, Role::BlockClose | Role::StructClose | Role::BlockOpen)
}

/// Can the token end an operand (so a following `-` / `*` / `&` is binary)?
fn ends_operand(k: &TokenKind, r: Role) -> bool {
    match k {
        TokenKind::Ident(_) | TokenKind::Int(_) | TokenKind::Float(_) | TokenKind::Str(_) => true,
        TokenKind::Kw(kw) => matches!(kw, Kw::True | Kw::False),
        TokenKind::Sym(s) => matches!(s, Sym::RParen | Sym::RBracket | Sym::Question) || r == Role::LiteralClose,
        TokenKind::Eof => false,
    }
}

/// `Name {` followed by `}` or `field:` is a struct literal; `struct Name {` a declaration
/// body; anything else a block.
fn brace_kind(toks: &[RawToken], i: usize) -> Role {
    let kind = |k: usize| toks.get(k).map(|t| &t.token.kind);
    let prev_ident = i > 0 && matches!(kind(i - 1), Some(TokenKind::Ident(_)));
    if prev_ident && i > 1 && matches!(kind(i - 2), Some(TokenKind::Kw(Kw::Struct))) {
        return Role::StructOpen;
    }
    let next_is_field = matches!(kind(i + 1), Some(TokenKind::Ident(_))) && matches!(kind(i + 2), Some(TokenKind::Sym(Sym::Colon)));
    let next_closes = matches!(kind(i + 1), Some(TokenKind::Sym(Sym::RBrace)));
    if prev_ident && (next_is_field || next_closes) {
        Role::LiteralOpen
    } else {
        Role::BlockOpen
    }
}
