//! Layer normalization, reductions and the binary tensor file format of `save`/`load`
//! ("C2T1" header, element size, rank, dims, raw little-endian data), compatible with
//! files written by compiled programs.

use super::num;
use super::value::{Scalar, Tensor};
use super::{fail, R};
use crate::ast::BinOp;
use crate::types::Type;
use std::path::Path;

/// Row-wise layer normalization over the last axis.
pub fn layernorm(x: &Tensor, g: &Tensor, be: &Tensor, eps: f32, elem: Type) -> R<Tensor> {
    let len = *x.dims.last().unwrap_or(&1);
    if g.numel() != len || be.numel() != len {
        return fail(format!("layernorm parameter size mismatch ({} vs {len})", g.numel()));
    }
    let (gv, bv) = (g.to_vec(), be.to_vec());
    let data = x.to_vec();
    let mut out = Vec::with_capacity(data.len());
    for row in data.chunks(len.max(1)) {
        if elem == Type::F64 {
            let n = row.len() as f64;
            let mean = row.iter().map(|s| s.f()).sum::<f64>() / n;
            let var = row.iter().fold(0.0, |acc: f64, s| (s.f() - mean).mul_add(s.f() - mean, acc));
            let rstd = 1.0 / (var / n + eps as f64).sqrt();
            for (j, s) in row.iter().enumerate() {
                out.push(Scalar::F(((s.f() - mean) * rstd).mul_add(gv[j].f(), bv[j].f())));
            }
        } else {
            let n = row.len() as f32;
            let mean = row.iter().fold(0.0f32, |a, s| a + s.f() as f32) / n;
            let var = row.iter().fold(0.0f32, |acc, s| (s.f() as f32 - mean).mul_add(s.f() as f32 - mean, acc));
            let rstd = 1.0 / (var / n + eps).sqrt();
            for (j, s) in row.iter().enumerate() {
                let v = ((s.f() as f32 - mean) * rstd).mul_add(gv[j].f() as f32, bv[j].f() as f32);
                out.push(Scalar::F(num::round_f(elem, v as f64)));
            }
        }
    }
    Ok(Tensor::from_vec(x.dims.clone(), out))
}

/// `sum(x)`: rows are summed first, then the row sums (the runtime's order).
pub fn sum_all(x: &Tensor, from: Type, acc: Type) -> R<Scalar> {
    let mut s = Scalar::zero(acc);
    match x.dims.len() {
        0 => return Ok(num::cast(from, acc, x.get(x.off))),
        1 => {
            for pos in x.offsets() {
                s = num::binop(BinOp::Add, acc, s, num::cast(from, acc, x.get(pos)))?;
            }
        }
        _ => {
            for i in 0..x.dims[0] {
                let sub = Tensor {
                    buf: x.buf.clone(),
                    off: x.off + i * x.strides[0],
                    dims: x.dims[1..].to_vec(),
                    strides: x.strides[1..].to_vec(),
                };
                s = num::binop(BinOp::Add, acc, s, sum_all(&sub, from, acc)?)?;
            }
        }
    }
    Ok(s)
}

/// `sum(x, axis)`: removes one axis.
pub fn sum_axis(x: &Tensor, axis: usize, from: Type, acc: Type) -> R<Tensor> {
    let mut rest = x.clone();
    rest.dims.remove(axis);
    rest.strides.remove(axis);
    let (n, step) = (x.dims[axis], x.strides[axis]);
    let mut out = Vec::with_capacity(rest.numel());
    for base in rest.offsets() {
        let mut s = Scalar::zero(acc);
        for j in 0..n {
            s = num::binop(BinOp::Add, acc, s, num::cast(from, acc, x.get(base + j * step)))?;
        }
        out.push(s);
    }
    Ok(Tensor::from_vec(rest.dims, out))
}

pub(super) fn f16_bits(x: f64) -> u16 {
    let (sign, a) = (if x.is_sign_negative() { 0x8000u16 } else { 0 }, x.abs());
    if a.is_nan() {
        return 0x7e00;
    }
    if a.is_infinite() || a > 65504.0 {
        return sign | 0x7c00;
    }
    if a < 6.103515625e-5 {
        return sign | (a / 5.960464477539063e-8).round() as u16; // subnormal
    }
    let e = ((a.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let m = ((a / 2f64.powi(e) - 1.0) * 1024.0).round() as u16;
    sign | (((e + 15) as u16) << 10) | m
}

pub(super) fn f16_value(b: u16) -> f64 {
    let sign = if b & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (((b >> 10) & 0x1f) as i32, (b & 0x3ff) as f64);
    sign * match e {
        0 => m * 5.960464477539063e-8,
        31 if m == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1.0 + m / 1024.0) * 2f64.powi(e - 15),
    }
}

pub(super) fn encode(elem: Type, s: Scalar, out: &mut Vec<u8>) {
    match elem {
        Type::F64 => out.extend(s.f().to_le_bytes()),
        Type::F32 => out.extend((s.f() as f32).to_le_bytes()),
        Type::F16 => out.extend(f16_bits(s.f()).to_le_bytes()),
        Type::BF16 => out.extend((((s.f() as f32).to_bits() >> 16) as u16).to_le_bytes()),
        t => {
            let n = t.scalar_size().unwrap_or(1) as usize;
            out.extend(&s.i().to_le_bytes()[..n]);
        }
    }
}

pub(super) fn decode(elem: Type, b: &[u8]) -> Scalar {
    let mut w = [0u8; 8];
    w[..b.len()].copy_from_slice(b);
    let raw = u64::from_le_bytes(w);
    match elem {
        Type::F64 => Scalar::F(f64::from_bits(raw)),
        Type::F32 => Scalar::F(f32::from_bits(raw as u32) as f64),
        Type::F16 => Scalar::F(f16_value(raw as u16)),
        Type::BF16 => Scalar::F(f32::from_bits((raw as u32) << 16) as f64),
        Type::BOOL => Scalar::B(raw != 0),
        t => Scalar::I(num::wrap(t, raw as i64)),
    }
}

pub fn save(path: &Path, x: &Tensor, elem: Type) -> bool {
    let size = elem.scalar_size().unwrap_or(1);
    let mut out = Vec::new();
    for v in [0x3154_3243, size as i32, x.dims.len() as i32] {
        out.extend(v.to_le_bytes());
    }
    for d in &x.dims {
        out.extend((*d as i64).to_le_bytes());
    }
    for s in x.to_vec() {
        encode(elem, s, &mut out);
    }
    std::fs::write(path, out).is_ok()
}

/// Loads into an existing tensor; the file's element size and shape must match.
pub fn load(path: &Path, x: &Tensor, elem: Type) -> bool {
    let Ok(bytes) = std::fs::read(path) else { return false };
    let size = elem.scalar_size().unwrap_or(1) as usize;
    let rank = x.dims.len();
    let word = |i: usize| bytes.get(i * 4..i * 4 + 4).map(|b| i32::from_le_bytes(b.try_into().unwrap()));
    if word(0) != Some(0x3154_3243) || word(1) != Some(size as i32) || word(2) != Some(rank as i32) {
        return false;
    }
    for (k, d) in x.dims.iter().enumerate() {
        let at = 12 + 8 * k;
        match bytes.get(at..at + 8) {
            Some(b) if i64::from_le_bytes(b.try_into().unwrap()) == *d as i64 => {}
            _ => return false,
        }
    }
    let data = &bytes[12 + 8 * rank..];
    if data.len() < x.numel() * size {
        return false;
    }
    let mut b = x.buf.borrow_mut();
    for (k, pos) in x.offsets().into_iter().enumerate() {
        b[pos] = decode(elem, &data[k * size..(k + 1) * size]);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_bits_round_trip() {
        for x in [0.0, 1.0, -2.5, 0.099975586, 65504.0, 6.0e-8, 1e-5] {
            let h = num::to_f16(x);
            assert_eq!(f16_value(f16_bits(h)), h, "{x}");
        }
        assert_eq!(f16_bits(1.0), 0x3c00);
    }
}
