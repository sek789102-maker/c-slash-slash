//! Fuzz tests (no external crates; deterministic seeds, so failures reproduce).
//!
//! 1. Robustness: random and mutated programs must never panic the lexer, parser,
//!    type checker, code generator or formatter; the formatter must stay idempotent and
//!    token-preserving on everything it accepts.
//! 2. Differential: random integer expressions compiled by c2c and run natively must
//!    print exactly what a reference evaluator in Rust computes.
//!
//! `C2_FUZZ_ITERS=<n>` scales the work (default 1 = quick CI run); `C2_FUZZ_SEED`
//! picks another seed.

mod common;
use common::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// xorshift64* — small, deterministic PRNG.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

fn env_num(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn seed() -> u64 {
    env_num("C2_FUZZ_SEED", 0x9E3779B97F4A7C15) | 1
}

const FRAGMENTS: &[&str] = &[
    "fn", "let", "var", "struct", "for", "in", "parallel", "simd", "reduce", "if", "else", "while", "return", "@", "kernel",
    "launch", "tensor<f32, [?, ?]>", "vec<f32, 8>", "atomic<i64>", "&mut", "*volatile u32", "x", "y", "0..n", "1e9", "0xFF",
    "\"s\"", "(", ")", "[", "]", "{", "}", ",", ";", ":", "=", "+=", "->", ".", "..", "<", ">", ">>", "<<", "@", "?", "-", "!",
    "~", "&", "*", "/", "%", "as", "f16", "import \"x.c2\";", "print(", "zeros(3, 3)", "softmax(", "transpose(", "/* c */",
    "// c\n", "\n", " ",
];

fn examples() -> Vec<String> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let mut out: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "c2"))
        .map(|p| std::fs::read_to_string(p).unwrap())
        .collect();
    out.sort();
    out
}

fn mutate(rng: &mut Rng, src: &str) -> String {
    let mut chars: Vec<char> = src.chars().collect();
    for _ in 0..1 + rng.below(4) {
        let at = rng.below(chars.len() + 1);
        match rng.below(4) {
            0 => {
                let end = (at + rng.below(12)).min(chars.len());
                chars.drain(at..end);
            }
            1 => chars.splice(at..at, rng.pick(FRAGMENTS).chars()).for_each(drop),
            2 if at + 1 < chars.len() => chars.swap(at, at + 1),
            _ => {
                let end = (at + rng.below(30)).min(chars.len());
                let copy: Vec<char> = chars[at..end].to_vec();
                chars.splice(at..at, copy).for_each(drop);
            }
        }
    }
    chars.into_iter().collect()
}

/// Runs every front-end stage on `src`; a panic anywhere is a bug.
fn exercise(src: &str) {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let _ = c2c::lexer::tokenize(src, 0);
        if let Ok(program) = c2c::check_source(src) {
            let mut sources = c2c::source::SourceMap::default();
            sources.add("fuzz.c2".into(), src.into());
            let _ = c2c::codegen::generate(&program, &sources, &Default::default());
        }
        if let Ok(formatted) = c2c::fmt::format_source(src) {
            let kinds = |s: &str| c2c::lexer::tokenize_raw(s).map(|t| t.into_iter().map(|t| t.token.kind).collect::<Vec<_>>());
            let (a, b) = (kinds(src).unwrap_or_default(), kinds(&formatted).unwrap_or_default());
            if let Some(k) = (0..a.len().max(b.len())).find(|&k| a.get(k) != b.get(k)) {
                let lo = k.saturating_sub(3);
                panic!("formatter changed token {k}: {:?} became {:?}\nformatted:\n{formatted}", &a[lo..(k + 3).min(a.len())], &b[lo..(k + 3).min(b.len())]);
            }
            assert_eq!(c2c::fmt::format_source(&formatted).ok().as_deref(), Some(formatted.as_str()), "formatter not idempotent");
        }
    }));
    if let Err(e) = result {
        let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
        panic!("front end panicked ({}) on input:\n-----\n{src}\n-----", msg.unwrap_or_default());
    }
}

#[test]
fn front_end_never_panics_on_mutated_programs() {
    let mut rng = Rng(seed());
    let corpus = examples();
    for _ in 0..400 * env_num("C2_FUZZ_ITERS", 1) {
        let base = rng.pick(&corpus).clone();
        exercise(&mutate(&mut rng, &base));
    }
}

#[test]
fn front_end_never_panics_on_token_soup() {
    let mut rng = Rng(seed() ^ 0xABCDEF);
    for _ in 0..800 * env_num("C2_FUZZ_ITERS", 1) {
        let n = 1 + rng.below(40);
        let src: String = (0..n).map(|_| format!("{} ", rng.pick(FRAGMENTS))).collect();
        exercise(&src);
        let bytes: String = (0..rng.below(60)).map(|_| char::from_u32(rng.below(0x3000) as u32).unwrap_or('?')).collect();
        exercise(&bytes);
    }
}

#[path = "fuzz/differential.rs"]
mod differential;
