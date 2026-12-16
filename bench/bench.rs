// bench/bench.rs — Rust side of the cross-language benchmark (see bench/README.md).
// Built with: rustc -C opt-level=3 -C target-cpu=native (std only, idiomatic safe code).
use std::time::Instant;

const N: usize = 512;
const V: usize = 1_000_000;
const REPS: usize = 10;
const ROWS: usize = 1024;
const COLS: usize = 1024;

/// 64-byte aligned f32 storage, like C// tensors (same memory conditions for every
/// language). A `Vec` of cache-line-sized blocks, viewed as one `[f32]`.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([f32; 16]);

struct Buf {
    lines: Vec<Line>,
    len: usize,
}

impl Buf {
    fn new(len: usize) -> Buf {
        Buf { lines: vec![Line([0.0; 16]); len.div_ceil(16)], len }
    }
    fn from_fn(len: usize, f: impl Fn(usize) -> f32) -> Buf {
        let mut b = Buf::new(len);
        b.iter_mut().enumerate().for_each(|(k, v)| *v = f(k));
        b
    }
}

impl std::ops::Deref for Buf {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        // SAFETY: `Line` is 16 contiguous f32 with no padding (repr(C), size 64).
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast(), self.len) }
    }
}

impl std::ops::DerefMut for Buf {
    fn deref_mut(&mut self) -> &mut [f32] {
        // SAFETY: as above; the borrow of `self` is exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast(), self.len) }
    }
}

fn fib(n: i64) -> i64 {
    if n < 2 { n } else { fib(n - 1) + fib(n - 2) }
}

fn matrix(seed: usize, m: usize) -> Buf {
    Buf::from_fn(N * N, |k| ((k + seed) % m) as f32 * 0.1 - 0.5)
}

fn checksum(c: &[f32]) -> f64 {
    c.iter().map(|&v| v as f64).sum()
}

/// `c` holds rows `lo..` of the result.
fn matmul_rows(a: &[f32], b: &[f32], c: &mut [f32], lo: usize) {
    for (r, crow) in c.chunks_mut(N).enumerate() {
        let arow = &a[(lo + r) * N..(lo + r + 1) * N];
        for (k, &aik) in arow.iter().enumerate() {
            for (cj, &bj) in crow.iter_mut().zip(&b[k * N..(k + 1) * N]) {
                *cj += aik * bj;
            }
        }
    }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn main() {
    let t = Instant::now();
    let f = fib(std::hint::black_box(32));
    println!("RESULT fib {:.6} {f}", ms(t));

    let x = Buf::from_fn(V, |i| (i % 17) as f32 * 0.25 - 2.0);
    let mut y = Buf::new(V);
    let t = Instant::now();
    for _ in 0..REPS {
        for (yi, &xi) in y.iter_mut().zip(x.iter()) {
            *yi = (0.5 * *yi + 1.5 * xi).max(0.0);
        }
    }
    let el = ms(t);
    println!("RESULT saxpy_relu {el:.6} {}", y.iter().map(|&v| v as f64).sum::<f64>());

    let (a, b) = (matrix(0, 13), matrix(5, 7));
    let mut c1 = Buf::new(N * N);
    let t = Instant::now();
    matmul_rows(&a, &b, &mut c1, 0);
    println!("RESULT matmul_1t {:.6} {}", ms(t), checksum(&c1));

    let nt = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut c2 = Buf::new(N * N);
    let t = Instant::now();
    std::thread::scope(|sc| {
        let mut rest: &mut [f32] = &mut c2;
        for w in 0..nt {
            let (lo, hi) = (N * w / nt, N * (w + 1) / nt);
            let (mine, tail) = rest.split_at_mut((hi - lo) * N);
            rest = tail;
            let (a, b): (&[f32], &[f32]) = (&a, &b);
            sc.spawn(move || matmul_rows(a, b, mine, lo));
        }
    });
    println!("RESULT matmul_mt {:.6} {}", ms(t), checksum(&c2));

    let mut s = Buf::from_fn(ROWS * COLS, |k| ((k / COLS * 31 + k % COLS * 17) % 101) as f32 * 0.05 - 2.5);
    let t = Instant::now();
    for row in s.chunks_mut(COLS) {
        let m = row.iter().fold(row[0], |m, &v| m.max(v));
        let mut z = 0.0f32;
        for v in row.iter_mut() {
            *v = (*v - m).exp();
            z += *v;
        }
        let inv = 1.0 / z;
        row.iter_mut().for_each(|v| *v *= inv);
    }
    let el = ms(t);
    let ss: f64 = s.iter().enumerate().map(|(k, &v)| v as f64 * (k % COLS % 10) as f64).sum();
    println!("RESULT softmax {el:.6} {ss}");
}
