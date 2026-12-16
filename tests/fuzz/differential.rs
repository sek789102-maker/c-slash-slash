//! Differential fuzzing of integer arithmetic: c2c-compiled code vs a Rust reference.

use super::*;

/// Expression over `u64` (wrapping) or bounded `i64` variables.
enum E {
    Var(usize),
    Lit(i128),
    Un(&'static str, Box<E>),
    Bin(&'static str, Box<E>, Box<E>),
}

/// Binding strength, as in the C// parser (and Rust).
fn prec(op: &str) -> u8 {
    match op {
        "|" => 3,
        "^" => 4,
        "&" => 5,
        "<<" | ">>" => 6,
        "+" | "-" => 7,
        _ => 8,
    }
}

const U_OPS: &[&str] = &["+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"];
const I_OPS: &[&str] = &["+", "-", "*", "/", "%"];

fn gen(rng: &mut Rng, depth: u32, unsigned: bool, vars: usize) -> E {
    if depth == 0 || rng.below(4) == 0 {
        return if rng.below(3) == 0 {
            E::Lit(if unsigned { rng.next() as i128 >> rng.below(64) } else { rng.below(2001) as i128 - 1000 })
        } else {
            E::Var(rng.below(vars))
        };
    }
    if rng.below(8) == 0 {
        return E::Un(if unsigned { "~" } else { "-" }, Box::new(gen(rng, depth - 1, unsigned, vars)));
    }
    let op = *rng.pick(if unsigned { U_OPS } else { I_OPS });
    let lhs = gen(rng, depth - 1, unsigned, vars);
    let rhs = match op {
        "<<" | ">>" => E::Lit(rng.below(64) as i128),
        "/" | "%" if unsigned => E::Bin("|", Box::new(gen(rng, depth - 1, true, vars)), Box::new(E::Lit(1))),
        "/" | "%" => E::Lit(*rng.pick(&[1, 2, 3, 7, 10, -1, -3, -8])),
        _ => gen(rng, depth - 1, unsigned, vars),
    };
    E::Bin(op, Box::new(lhs), Box::new(rhs))
}

/// Prints with only the parentheses precedence needs (plus some redundant ones).
fn show(e: &E, rng: &mut Rng, names: &[String], unsigned: bool) -> String {
    match e {
        E::Var(i) => names[*i].clone(),
        // Untyped literals are i64; literal-only subtrees must not do i64 arithmetic.
        E::Lit(v) if unsigned => format!("{v} as u64"),
        E::Lit(v) if *v < 0 => format!("({v})"),
        E::Lit(v) => v.to_string(),
        E::Un(op, x) => format!("{op}({})", show(x, rng, names, unsigned)),
        E::Bin(op, l, r) => {
            let side = |x: &E, right: bool, rng: &mut Rng| {
                let s = show(x, rng, names, unsigned);
                let needs = matches!(x, E::Bin(o, ..) if prec(o) < prec(op) || (right && prec(o) == prec(op)));
                if needs || rng.below(6) == 0 { format!("({s})") } else { s }
            };
            let (a, b) = (side(l, false, rng), side(r, true, rng));
            format!("{a} {op} {b}")
        }
    }
}

/// Wrapping u64 semantics.
fn eval_u(e: &E, vars: &[u64]) -> u64 {
    match e {
        E::Var(i) => vars[*i],
        E::Lit(v) => *v as u64,
        E::Un(_, x) => !eval_u(x, vars),
        E::Bin(op, l, r) => {
            let (a, b) = (eval_u(l, vars), eval_u(r, vars));
            match *op {
                "+" => a.wrapping_add(b),
                "-" => a.wrapping_sub(b),
                "*" => a.wrapping_mul(b),
                "/" => a / b,
                "%" => a % b,
                "&" => a & b,
                "|" => a | b,
                "^" => a ^ b,
                "<<" => a << b,
                _ => a >> b,
            }
        }
    }
}

/// i64 semantics; `None` if any intermediate would overflow (the case is skipped:
/// signed overflow is undefined behaviour in C//, as in C++).
fn eval_i(e: &E, vars: &[i64]) -> Option<i64> {
    Some(match e {
        E::Var(i) => vars[*i],
        E::Lit(v) => *v as i64,
        E::Un(_, x) => eval_i(x, vars)?.checked_neg()?,
        E::Bin(op, l, r) => {
            let (a, b) = (eval_i(l, vars)?, eval_i(r, vars)?);
            match *op {
                "+" => a.checked_add(b)?,
                "-" => a.checked_sub(b)?,
                "*" => a.checked_mul(b)?,
                "/" => a.checked_div(b)?,
                _ => a.checked_rem(b)?,
            }
        }
    })
}

#[test]
fn integer_arithmetic_matches_reference() {
    let mut rng = Rng(seed() ^ 0x5151);
    for round in 0..env_num("C2_FUZZ_ITERS", 1) {
        let uvars: Vec<u64> = (0..4).map(|_| rng.next() >> rng.below(64)).collect();
        let ivars: Vec<i64> = (0..4).map(|_| rng.below(20001) as i64 - 10000).collect();
        let unames: Vec<String> = (0..4).map(|i| format!("u{i}")).collect();
        let inames: Vec<String> = (0..4).map(|i| format!("i{i}")).collect();
        let mut src = String::new();
        for i in 0..4 {
            src.push_str(&format!("let u{i}: u64 = {};\nlet i{i}: i64 = {};\n", uvars[i], ivars[i]));
        }
        let mut expected = String::new();
        let mut count = 0;
        while count < 60 {
            if rng.below(2) == 0 {
                let e = gen(&mut rng, 4, true, 4);
                src.push_str(&format!("print({});\n", show(&e, &mut rng, &unames, true)));
                expected.push_str(&format!("{}\n", eval_u(&e, &uvars)));
            } else {
                let e = gen(&mut rng, 4, false, 4);
                let Some(v) = eval_i(&e, &ivars) else { continue };
                let shown = show(&e, &mut rng, &inames, false);
                let k = rng.below(2001) as i64 - 1000;
                src.push_str(&format!("print({shown}, {shown} < {k});\n").replace("< -", "< 0 - "));
                expected.push_str(&format!("{v} {}\n", v < k));
            }
            count += 1;
        }
        let out = run_source(&format!("fuzz_diff_{round}.c2"), &src);
        assert!(out.status.success(), "compile/run failed:\n{}\n{src}", stderr(&out));
        let got = stdout(&out);
        for (n, (g, w)) in got.lines().zip(expected.lines()).enumerate() {
            let line = src.lines().nth(8 + n).unwrap_or("");
            assert_eq!(g, w, "mismatch for `{line}`");
        }
        assert_eq!(got.lines().count(), expected.lines().count());
        // The interpreter must agree with the reference too.
        let interp = c2c::interp::run_source("fuzz.c2", &src, &c2c::interp::Options::default());
        assert_eq!((interp.stdout.as_str(), interp.error), (expected.as_str(), None), "interpreter:\n{src}");
    }
}
