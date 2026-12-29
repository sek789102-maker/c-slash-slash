//! Scalar semantics of the interpreter, matching the generated C++: integers wrap at
//! their width, `f32` is IEEE single, `f16`/`bf16` are computed in `f32` and rounded back,
//! and `print` formats numbers exactly like `std::to_chars`.

use super::value::Scalar;
use super::{fail, R};
use crate::ast::BinOp;
use crate::types::Type;

/// Wraps an integer to the width of `t` (sign- or zero-extended into an `i64`).
pub fn wrap(t: Type, v: i64) -> i64 {
    match t {
        Type::I8 => v as i8 as i64,
        Type::I16 => v as i16 as i64,
        Type::I32 => v as i32 as i64,
        Type::U8 => v as u8 as i64,
        Type::U16 => v as u16 as i64,
        Type::U32 => v as u32 as i64,
        _ => v,
    }
}

/// Rounds `x` to a binary format with `mant` fraction bits, minimum normal exponent
/// `emin` and largest finite value `max` (round to nearest, ties to even).
fn round_format(x: f64, mant: i32, emin: i32, max: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let e = (((x.to_bits() >> 52) & 0x7ff) as i32 - 1023).max(emin);
    let q = 2f64.powi(e - mant);
    let r = (x / q).round_ties_even() * q;
    if r.abs() > max {
        f64::INFINITY.copysign(x)
    } else {
        r
    }
}

pub fn to_f16(x: f64) -> f64 {
    round_format(x, 10, -14, 65504.0)
}

pub fn to_bf16(x: f64) -> f64 {
    round_format(x, 7, -126, 3.3895313892515355e38)
}

/// Rounds a float to the precision of type `t`.
pub fn round_f(t: Type, x: f64) -> f64 {
    match t {
        Type::F32 => x as f32 as f64,
        Type::F16 => to_f16(x),
        Type::BF16 => to_bf16(x),
        _ => x,
    }
}

/// Normalizes a scalar to its type (used for literals and stored values).
pub fn norm(t: Type, s: Scalar) -> Scalar {
    if t.is_float() {
        Scalar::F(round_f(t, s.f()))
    } else if t.is_int() {
        Scalar::I(wrap(t, s.i()))
    } else {
        s
    }
}

/// `lhs op rhs` for operands of type `t` (comparisons return a bool).
pub fn binop(op: BinOp, t: Type, a: Scalar, b: Scalar) -> R<Scalar> {
    if t.is_float() {
        let (x, y) = (a.f(), b.f());
        if op.is_comparison() {
            return Ok(Scalar::B(compare(op, x.partial_cmp(&y))));
        }
        let r = if t == Type::F64 {
            arith_f64(op, x, y)
        } else {
            arith_f32(op, x as f32, y as f32) as f64
        };
        return Ok(Scalar::F(round_f(t, r)));
    }
    if t == Type::BOOL {
        let (x, y) = (a.b(), b.b());
        return Ok(Scalar::B(match op {
            BinOp::Eq => x == y,
            BinOp::Ne => x != y,
            BinOp::And => x && y,
            BinOp::Or => x || y,
            _ => return fail(format!("operator `{}` is not defined for bool", op.symbol())),
        }));
    }
    let (x, y) = (a.i(), b.i());
    let signed = t.is_signed();
    if op.is_comparison() {
        let ord = if signed { x.partial_cmp(&y) } else { (x as u64).partial_cmp(&(y as u64)) };
        return Ok(Scalar::B(compare(op, ord)));
    }
    let r = match op {
        BinOp::Add => x.wrapping_add(y),
        BinOp::Sub => x.wrapping_sub(y),
        BinOp::Mul => x.wrapping_mul(y),
        BinOp::Div | BinOp::Rem if y == 0 => return fail("integer division by zero"),
        BinOp::Div if signed => x.wrapping_div(y),
        BinOp::Div => ((x as u64) / (y as u64)) as i64,
        BinOp::Rem if signed => x.wrapping_rem(y),
        BinOp::Rem => ((x as u64) % (y as u64)) as i64,
        BinOp::BitAnd => x & y,
        BinOp::BitOr => x | y,
        BinOp::BitXor => x ^ y,
        BinOp::Shl => x.wrapping_shl(y as u32 & 63),
        BinOp::Shr if signed => x >> (y as u32 & 63),
        BinOp::Shr => ((x as u64) >> (y as u32 & 63)) as i64,
        _ => return fail(format!("operator `{}` is not defined for integers", op.symbol())),
    };
    Ok(Scalar::I(wrap(t, r)))
}

fn compare(op: BinOp, ord: Option<std::cmp::Ordering>) -> bool {
    use std::cmp::Ordering::*;
    match (op, ord) {
        (BinOp::Ne, None) => true,
        (_, None) => false,
        (BinOp::Eq, Some(o)) => o == Equal,
        (BinOp::Ne, Some(o)) => o != Equal,
        (BinOp::Lt, Some(o)) => o == Less,
        (BinOp::Le, Some(o)) => o != Greater,
        (BinOp::Gt, Some(o)) => o == Greater,
        (_, Some(o)) => o != Less,
    }
}

fn arith_f64(op: BinOp, x: f64, y: f64) -> f64 {
    match op {
        BinOp::Add => x + y,
        BinOp::Sub => x - y,
        BinOp::Mul => x * y,
        BinOp::Div => x / y,
        _ => x % y,
    }
}

fn arith_f32(op: BinOp, x: f32, y: f32) -> f32 {
    match op {
        BinOp::Add => x + y,
        BinOp::Sub => x - y,
        BinOp::Mul => x * y,
        BinOp::Div => x / y,
        _ => x % y,
    }
}

pub fn neg(t: Type, s: Scalar) -> Scalar {
    match s {
        Scalar::F(v) => Scalar::F(-v),
        Scalar::I(v) => Scalar::I(wrap(t, v.wrapping_neg())),
        Scalar::B(b) => Scalar::B(b),
    }
}

/// `x as to` between numeric types (and from bool).
pub fn cast(from: Type, to: Type, s: Scalar) -> Scalar {
    if to.is_float() {
        let x = match s {
            Scalar::I(v) if !from.is_signed() && to == Type::F32 => (v as u64) as f32 as f64,
            Scalar::I(v) if !from.is_signed() => (v as u64) as f64,
            Scalar::I(v) if to == Type::F32 => v as f32 as f64,
            other => other.f(),
        };
        return Scalar::F(round_f(to, x));
    }
    if to.is_int() {
        let v = match s {
            Scalar::F(x) if to == Type::U64 && x >= 0.0 => x as u64 as i64,
            Scalar::F(x) => x as i64,
            other => other.i(),
        };
        return Scalar::I(wrap(to, v));
    }
    s
}

/// exp(x) as the runtime's vectorizable `fast_exp` computes it (f32). The constants are
/// spelled exactly as in the C++ runtime so both round to the same `f32` values.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
pub fn fast_exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let t = x * 1.4426950408889634_f32;
    let fi = (t + 0.5).floor();
    let f = t - fi;
    let mut p = 1.5403530e-4_f32;
    for c in [1.3333558e-3_f32, 9.6181291e-3, 5.5504109e-2, 2.4022651e-1, 6.9314718e-1, 1.0] {
        p = p.mul_add(f, c); // the native build contracts `p * f + c` into an FMA
    }
    p * f32::from_bits(((fi as i32 + 127) << 23) as u32)
}

#[allow(clippy::excessive_precision)]
fn fast_tanh(x: f32) -> f32 {
    1.0 - 2.0 / (fast_exp(2.0 * x) + 1.0)
}

/// A unary math builtin on a scalar of float type `t`.
#[allow(clippy::excessive_precision)]
pub fn math(name: &str, t: Type, x: f64) -> f64 {
    if t == Type::F64 {
        return match name {
            "sqrt" => x.sqrt(),
            "exp" => x.exp(),
            "log" => x.ln(),
            "tanh" => x.tanh(),
            "sin" => x.sin(),
            "cos" => x.cos(),
            "round" => x.round(),
            "floor" => x.floor(),
            "ceil" => x.ceil(),
            "sigmoid" => 1.0 / (1.0 + (-x).exp()),
            "gelu" => 0.5 * x * (1.0 + (0.7978845608028654 * (x + 0.044715 * x * x * x)).tanh()),
            "step" => step(x),
            "sign" => sign(x),
            "gelu_grad" => {
                let t = (0.7978845608028654 * (x + 0.044715 * x * x * x)).tanh();
                0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * 0.7978845608028654 * (1.0 + 0.134145 * x * x)
            }
            _ => relu(x),
        };
    }
    let v = x as f32;
    let r = match name {
        "sqrt" => v.sqrt(),
        "exp" => v.exp(),
        "log" => v.ln(),
        "tanh" => v.tanh(),
        "sin" => v.sin(),
        "cos" => v.cos(),
        "round" => v.round(),
        "floor" => v.floor(),
        "ceil" => v.ceil(),
        "sigmoid" => 1.0 / (1.0 + fast_exp(-v)),
        "gelu" => 0.5 * v * (1.0 + fast_tanh(0.7978845608_f32 * (v + 0.044715 * v * v * v))),
        "step" => step(x) as f32,
        "sign" => sign(x) as f32,
        "gelu_grad" => {
            let t = fast_tanh(0.7978845608_f32 * (v + 0.044715 * v * v * v));
            0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * 0.7978845608_f32 * (1.0 + 0.134145 * v * v)
        }
        _ => return relu(x),
    };
    round_f(t, r as f64)
}

fn step(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else {
        0.0
    }
}

fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

fn relu(x: f64) -> f64 {
    if x > 0.0 {
        x
    } else {
        0.0
    }
}

/// `fma(a, b, c)` for type `t`.
pub fn fma(t: Type, a: Scalar, b: Scalar, c: Scalar) -> Scalar {
    match t {
        Type::F64 => Scalar::F(a.f().mul_add(b.f(), c.f())),
        t if t.is_float() => Scalar::F(round_f(t, (a.f() as f32).mul_add(b.f() as f32, c.f() as f32) as f64)),
        t => Scalar::I(wrap(t, a.i().wrapping_mul(b.i()).wrapping_add(c.i()))),
    }
}

/// Formats a scalar of type `t` the way the compiled program prints it.
pub fn format(t: Type, s: Scalar) -> String {
    match s {
        Scalar::B(b) => b.to_string(),
        Scalar::I(v) if t.is_signed() => v.to_string(),
        Scalar::I(v) => (v as u64).to_string(),
        Scalar::F(v) => format_float(v, t != Type::F64),
    }
}

/// `std::to_chars(value)` (shortest round trip, fixed or scientific, whichever is
/// shorter) plus `.0` when the text would look like an integer.
pub fn format_float(v: f64, single: bool) -> String {
    let mut s = if v.is_nan() {
        if v.is_sign_negative() { "-nan" } else { "nan" }.to_string()
    } else if v.is_infinite() {
        if v < 0.0 { "-inf" } else { "inf" }.to_string()
    } else {
        let sci = if single { format!("{:e}", v as f32) } else { format!("{v:e}") };
        shortest(&sci)
    };
    if !s.contains(['.', 'e', 'n', 'i']) {
        s.push_str(".0");
    }
    s
}

/// Picks C's fixed or scientific spelling of Rust's shortest `{:e}` digits.
fn shortest(sci: &str) -> String {
    let (mant, exp) = sci.split_once('e').unwrap_or((sci, "0"));
    let exp: i64 = exp.parse().unwrap_or(0);
    let (sign, mant) = mant.strip_prefix('-').map_or(("", mant), |m| ("-", m));
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let n = digits.len() as i64;
    let fixed = if exp >= 0 {
        if exp + 1 >= n {
            format!("{digits}{}", "0".repeat((exp + 1 - n) as usize))
        } else {
            format!("{}.{}", &digits[..(exp + 1) as usize], &digits[(exp + 1) as usize..])
        }
    } else {
        format!("0.{}{digits}", "0".repeat((-exp - 1) as usize))
    };
    let frac = if n > 1 { format!(".{}", &digits[1..]) } else { String::new() };
    let e = format!("{}{}e{}{:02}", &digits[..1], frac, if exp < 0 { '-' } else { '+' }, exp.abs());
    if fixed.len() <= e.len() {
        format!("{sign}{fixed}")
    } else {
        format!("{sign}{e}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_print_like_to_chars() {
        assert_eq!(format_float(3.0, false), "3.0");
        assert_eq!(format_float(-0.0, false), "-0.0");
        assert_eq!(format_float(1e-9, false), "1e-09");
        assert_eq!(format_float(1e20, false), "1e+20");
        assert_eq!(format_float(100.0, false), "100.0");
        assert_eq!(format_float(0.1f32 as f64, true), "0.1");
        assert_eq!(format_float(to_f16(0.1), true), "0.099975586");
        assert_eq!(format_float(1.25e-3, false), "0.00125");
        assert_eq!(format_float(123456789.0, true), "123456790.0");
    }

    #[test]
    fn half_rounding() {
        assert_eq!(to_f16(65520.0), f64::INFINITY);
        assert_eq!(to_f16(65504.0), 65504.0);
        assert_eq!(to_f16(1.0 + 1.0 / 2048.0), 1.0); // tie to even
        assert_eq!(to_bf16(3.0 * 3.0), 9.0);
        assert_eq!(to_f16(1e-8), 0.0);
    }

    #[test]
    fn integers_wrap() {
        let s = binop(BinOp::Add, Type::U8, Scalar::I(250), Scalar::I(10)).unwrap();
        assert_eq!(s, Scalar::I(4));
        assert_eq!(binop(BinOp::Div, Type::I64, Scalar::I(-7), Scalar::I(2)).unwrap(), Scalar::I(-3));
        assert_eq!(binop(BinOp::Shr, Type::U64, Scalar::I(-1), Scalar::I(60)).unwrap(), Scalar::I(15));
        assert!(binop(BinOp::Lt, Type::U64, Scalar::I(1), Scalar::I(-1)).unwrap().b());
        assert_eq!(cast(Type::I64, Type::U8, Scalar::I(-1)), Scalar::I(255));
    }
}
