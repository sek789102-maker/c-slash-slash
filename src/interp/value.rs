//! Run-time values of the interpreter: scalars, strings, pointers, strided tensors,
//! SIMD vectors, structs and device buffers, plus the locations (`Loc`) that places,
//! references and pointers refer to.

use super::{fail, R};
use crate::types::{Dim, Type};
use std::cell::RefCell;
use std::rc::Rc;

/// One scalar. Integers of every width are stored sign- or zero-extended in an `i64`
/// (a `u64` keeps its bit pattern); floats are kept rounded to their type.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scalar {
    I(i64),
    F(f64),
    B(bool),
}

impl Scalar {
    pub fn i(self) -> i64 {
        match self {
            Scalar::I(v) => v,
            Scalar::F(v) => v as i64,
            Scalar::B(b) => b as i64,
        }
    }

    pub fn f(self) -> f64 {
        match self {
            Scalar::F(v) => v,
            Scalar::I(v) => v as f64,
            Scalar::B(b) => b as u8 as f64,
        }
    }

    pub fn b(self) -> bool {
        match self {
            Scalar::B(b) => b,
            Scalar::I(v) => v != 0,
            Scalar::F(v) => v != 0.0,
        }
    }

    /// The zero of a scalar type.
    pub fn zero(t: Type) -> Scalar {
        if t.is_float() {
            Scalar::F(0.0)
        } else if t == Type::BOOL {
            Scalar::B(false)
        } else {
            Scalar::I(0)
        }
    }
}

pub type Buf = Rc<RefCell<Vec<Scalar>>>;

pub fn buf(data: Vec<Scalar>) -> Buf {
    Rc::new(RefCell::new(data))
}

/// A strided n-d window into a buffer (owned tensors are contiguous windows).
#[derive(Debug, Clone)]
pub struct Tensor {
    pub buf: Buf,
    pub off: usize,
    pub dims: Vec<usize>,
    pub strides: Vec<usize>,
}

pub fn contiguous_strides(dims: &[usize]) -> Vec<usize> {
    let mut s = vec![1; dims.len()];
    for k in (0..dims.len().saturating_sub(1)).rev() {
        s[k] = s[k + 1] * dims[k + 1];
    }
    s
}

impl Tensor {
    pub fn from_vec(dims: Vec<usize>, data: Vec<Scalar>) -> Tensor {
        let strides = contiguous_strides(&dims);
        Tensor { buf: buf(data), off: 0, dims, strides }
    }

    pub fn filled(dims: Vec<usize>, x: Scalar) -> Tensor {
        let n = dims.iter().product();
        Tensor::from_vec(dims, vec![x; n])
    }

    pub fn numel(&self) -> usize {
        self.dims.iter().product()
    }

    /// Buffer offsets of all elements in row-major order.
    pub fn offsets(&self) -> Vec<usize> {
        let n = self.numel();
        let mut out = Vec::with_capacity(n);
        if n == 0 {
            return out;
        }
        let rank = self.dims.len();
        let mut idx = vec![0usize; rank];
        let mut pos = self.off;
        for _ in 0..n {
            out.push(pos);
            for k in (0..rank).rev() {
                idx[k] += 1;
                pos += self.strides[k];
                if idx[k] < self.dims[k] {
                    break;
                }
                pos -= self.strides[k] * idx[k];
                idx[k] = 0;
            }
        }
        out
    }

    /// Elements in row-major order.
    pub fn to_vec(&self) -> Vec<Scalar> {
        let b = self.buf.borrow();
        self.offsets().into_iter().map(|o| b[o]).collect()
    }

    /// A contiguous copy with its own buffer.
    pub fn copy(&self) -> Tensor {
        Tensor::from_vec(self.dims.clone(), self.to_vec())
    }

    pub fn is_contiguous(&self) -> bool {
        let want = contiguous_strides(&self.dims);
        self.dims.iter().zip(self.strides.iter().zip(&want)).all(|(d, (s, w))| *d == 1 || s == w)
    }

    /// Buffer offset of one element; indices are bounds-checked.
    pub fn offset_of(&self, idx: &[i64]) -> R<usize> {
        let mut pos = self.off;
        for (k, &i) in idx.iter().enumerate() {
            let n = self.dims[k];
            if i < 0 || i as usize >= n {
                return fail(format!("index {i} is out of bounds for size {n}"));
            }
            pos += i as usize * self.strides[k];
        }
        Ok(pos)
    }

    pub fn get(&self, pos: usize) -> Scalar {
        self.buf.borrow()[pos]
    }

    /// Reshapes the view to rank `rank` with the shape `out` by NumPy broadcasting
    /// (stretched axes get stride 0).
    pub fn broadcast_to(&self, out: &[usize]) -> R<Tensor> {
        let (ro, r) = (out.len(), self.dims.len());
        if r > ro {
            return fail("shapes cannot be broadcast together");
        }
        let mut dims = Vec::with_capacity(ro);
        let mut strides = Vec::with_capacity(ro);
        for (k, &o) in out.iter().enumerate() {
            match k.checked_sub(ro - r) {
                None => (dims.push(o), strides.push(0)),
                Some(src) if self.dims[src] == o => (dims.push(o), strides.push(self.strides[src])),
                Some(src) if self.dims[src] == 1 => (dims.push(o), strides.push(0)),
                Some(src) => {
                    return fail(format!("shape mismatch in tensor expression ({} vs {o})", self.dims[src]));
                }
            };
        }
        Ok(Tensor { buf: self.buf.clone(), off: self.off, dims, strides })
    }
}

/// Result shape of broadcasting two run-time shapes.
pub fn broadcast_shape(a: &[usize], b: &[usize]) -> R<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut out = vec![1; n];
    for (i, slot) in out.iter_mut().enumerate() {
        let da = (i + a.len()).checked_sub(n).map(|k| a[k]).unwrap_or(1);
        let db = (i + b.len()).checked_sub(n).map(|k| b[k]).unwrap_or(1);
        *slot = match (da, db) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            (x, y) => return fail(format!("shapes cannot be broadcast together ({x} vs {y})")),
        };
    }
    Ok(out)
}

/// Where a place lives: inside a variable (following a path of struct fields / vector
/// lanes) or at an element of a buffer (tensors, device memory, pointer targets).
#[derive(Debug, Clone)]
pub enum Loc {
    Cell(Rc<RefCell<Value>>, Vec<usize>),
    Elem(Buf, usize),
}

/// A pointer: a location plus an element offset, or a raw (unmapped) address.
#[derive(Debug, Clone)]
pub enum Ptr {
    Addr(u64),
    At(Loc, i64),
}

impl Ptr {
    /// The location `offset` elements past this pointer.
    pub fn target(&self, offset: i64) -> R<Loc> {
        match self {
            Ptr::Addr(0) => fail("null pointer dereference"),
            Ptr::Addr(a) => fail(format!(
                "address 0x{a:x} is real hardware memory, which the interpreter cannot access (use mmio_sim to simulate registers)"
            )),
            Ptr::At(Loc::Elem(b, base), d) => {
                let pos = *base as i64 + d + offset;
                if pos < 0 || pos as usize >= b.borrow().len() {
                    return fail("pointer access out of bounds");
                }
                Ok(Loc::Elem(b.clone(), pos as usize))
            }
            Ptr::At(loc, d) if d + offset == 0 => Ok(loc.clone()),
            Ptr::At(..) => fail("pointer arithmetic outside of an array"),
        }
    }

    /// A stable fake address, for printing and `as u64`.
    pub fn address(&self) -> u64 {
        match self {
            Ptr::Addr(a) => *a,
            Ptr::At(Loc::Elem(b, o), d) => (Rc::as_ptr(b) as u64).wrapping_add(((*o as i64 + d) * 8) as u64),
            Ptr::At(Loc::Cell(c, path), d) => {
                let p = path.iter().fold(0u64, |acc, s| acc * 31 + *s as u64 + 1);
                (Rc::as_ptr(c) as u64).wrapping_add(p * 8).wrapping_add((*d * 8) as u64)
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum Value {
    Void,
    S(Scalar),
    Str(Rc<str>),
    Ptr(Ptr),
    T(Tensor),
    Vector(Vec<Scalar>),
    Struct(Vec<Value>),
    Dev(Buf),
}

impl Value {
    pub fn scalar(&self) -> R<Scalar> {
        match self {
            Value::S(s) => Ok(*s),
            _ => fail("internal error: expected a scalar"),
        }
    }

    pub fn tensor(self) -> R<Tensor> {
        match self {
            Value::T(t) => Ok(t),
            _ => fail("internal error: expected a tensor"),
        }
    }
}

pub fn cell(v: Value) -> Loc {
    Loc::Cell(Rc::new(RefCell::new(v)), Vec::new())
}

fn sub<'a>(mut v: &'a Value, path: &[usize]) -> R<&'a Value> {
    for &seg in path {
        v = match v {
            Value::Struct(fields) => &fields[seg],
            _ => return fail("internal error: bad field path"),
        };
    }
    Ok(v)
}

impl Loc {
    pub fn read(&self) -> R<Value> {
        match self {
            Loc::Elem(b, i) => Ok(Value::S(b.borrow()[*i])),
            Loc::Cell(c, path) => {
                let v = c.borrow();
                match (path.split_last(), &*v) {
                    (None, v) => Ok(v.clone()),
                    (Some((last, init)), _) => match sub(&v, init)? {
                        Value::Vector(lanes) => Ok(Value::S(lanes[*last])),
                        v => Ok(sub(v, &[*last])?.clone()),
                    },
                }
            }
        }
    }

    pub fn write(&self, value: Value) -> R<()> {
        match self {
            Loc::Elem(b, i) => {
                b.borrow_mut()[*i] = value.scalar()?;
                Ok(())
            }
            Loc::Cell(c, path) => {
                let mut v = c.borrow_mut();
                let mut cur: &mut Value = &mut v;
                for (k, &seg) in path.iter().enumerate() {
                    cur = match cur {
                        Value::Struct(fields) => &mut fields[seg],
                        Value::Vector(lanes) if k + 1 == path.len() => {
                            lanes[seg] = value.scalar()?;
                            return Ok(());
                        }
                        _ => return fail("internal error: bad field path"),
                    };
                }
                *cur = value;
                Ok(())
            }
        }
    }

    pub fn field(&self, index: usize) -> R<Loc> {
        match self {
            Loc::Cell(c, path) => {
                let mut p = path.clone();
                p.push(index);
                Ok(Loc::Cell(c.clone(), p))
            }
            Loc::Elem(..) => fail("internal error: field of a scalar element"),
        }
    }
}

/// The run-time size of a dimension declared in a type (dynamic dims start empty).
pub fn dim_size(d: &Dim) -> usize {
    match d {
        Dim::Fixed(n) => *n as usize,
        Dim::Dyn => 0,
    }
}
