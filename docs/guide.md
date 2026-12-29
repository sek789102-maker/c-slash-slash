# A tour of C//

## 1. Install and run

You need Rust (stable) and a C++20 compiler (`clang++` or `g++`).

```sh
git clone https://github.com/sek789102-maker/c-slash-slash && cd c-slash-slash
cargo build --release
export PATH="$PWD/target/release:$PATH"
c2c new hello && cd hello && c2c run
```

`c2c new` creates a package (see [packages.md](packages.md)). A single file works too:
`c2c run file.c2`.

## 2. Values and functions

```c2
let a = 42;               // immutable, i64 by default
var total: f64 = 0.0;     // mutable, explicit type
let big: u64 = 18446744073709551615;

fn mean(x: f64, y: f64) -> f64 {
    return (x + y) / 2.0;
}

total += mean(a as f64, 8.0);   // no implicit conversions: use `as`
print("total =", total);
```

Literals adapt to the type the context expects; between variables, conversions are
always explicit.

## 3. Control flow

```c2
for i in 0..10 {
    if i % 2 == 0 { continue; }
    if i > 7 { break; }
    print(i);
}
var n = 27;
while n != 1 {
    if n % 2 == 0 { n = n / 2; } else { n = 3 * n + 1; }
}
```

## 4. Structs and references

```c2
struct Vec2 {
    x: f64,
    y: f64,
}

fn scale(v: &mut Vec2, k: f64) {   // &mut T: mutable borrow
    v.x *= k;
    v.y *= k;
}

fn length(v: &Vec2) -> f64 {        // &T: shared borrow
    return sqrt(v.x * v.x + v.y * v.y);
}

var v = Vec2 { x: 3.0, y: 4.0 };
scale(v, 2.0);
print(length(v));                   // 10.0
```

## 5. Ownership

Heap values (dynamic tensors, device buffers, structs holding them) have one owner and
are freed automatically (RAII; no garbage collector). Assigning or passing by value
*moves* them, and using a moved value is a compile error that shows where the move
happened:

```c2
let a: tensor<f32, [?]> = zeros(4);
let b = a;
print(a[0], b[0]);
```

```text
main.c2:3:7: error: use of moved value `a`
   3 | print(a[0], b[0]);
     |       ^
note: `a` was moved here (main.c2:2:9)
   2 | let b = a;
     |         ^
help: pass it to a `&T` parameter to borrow it, or re-assign it before use
```

## 6. Tensors

```c2
let w: tensor<f32, [2, 3]> = [1, 2, 3, 4, 5, 6];   // static shape: inline storage
var x: tensor<f32, [?, ?]> = zeros(128, 2);         // dynamic shape: heap
let b: tensor<f32, [3]> = [0.5, -0.5, 1.0];

let y = relu(x @ w + b);        // ONE fused kernel: GEMM + bias + ReLU in registers
let first_rows = y[0..16, :];   // zero-copy view
let p = softmax(y);
print(shape(y, 0), "x", shape(y, 1), sum(p));
```

`c2c emit --ir file.c2` prints the fusion plan of every tensor expression.

## 7. Parallel and SIMD loops

```c2
let n = 1000;
let m = 64;
var data: tensor<f32, [?, ?]> = zeros(n, m);
for i in 0..n {
    for j in 0..m { data[i, j] = (i % 3) as f32; }
}
var total: f64 = 0.0;
parallel for i in 0..n reduce(+: total) {     // all cores, thread pool
    simd for j in 0..m reduce(+: total) {     // vector lanes
        total += data[i, j] as f64;
    }
}
print(total);     // 63936.0
```

Writing a shared scalar inside a parallel loop without `reduce` (or an `atomic<T>`) is a
compile error, so these loops are race-free by construction.

## 8. GPU kernels

```c2
@kernel fn saxpy(x: device<f32>, y: device<f32>, a: f32, n: i64) {
    let i = global_id();
    if i < n { y[i] = a * x[i] + y[i]; }
}

let n = 1000;
let hx: tensor<f32, [?]> = full(1.0, n);
var hy: tensor<f32, [?]> = zeros(n);
let dx: device<f32> = device_alloc(n);
let dy: device<f32> = device_alloc(n);
to_device(dx, hx);
to_device(dy, hy);
launch saxpy[(n + 255) / 256, 256](dx, dy, 2.0, n);
to_host(hy, dy);
print(hy[0], hy[999]);   // 2.0 2.0
```

By default the grid runs on the CPU thread pool; `--target cuda`, `hip`, `vulkan` or
`metal` runs it on NVIDIA, AMD, any-vendor or Apple GPUs ([gpu.md](gpu.md)). See
`examples/gpu_saxpy.c2` and `std/gpu` (matmul, RMSNorm, softmax, RoPE, ... as kernels).

## 9. Hardware control

```c2
import "std/bits.c2";

// On a real device: let regs = 0x4000_0000 as *volatile u32;
let regs = mmio_sim(16);                   // simulated register file
regs[1] = 0x1;                             // (the device would set STATUS.ready)
reg_write_field(regs, 0, 4, 4, 0x3);       // CTRL.mode = 3 (bits 4..7)
if reg_wait_bit(regs, 1, 0, 100000) { print("device ready, CTRL =", regs[0]); }
```

`*volatile` accesses are never reordered or removed by the optimizer. `extern "C"`
declares C functions (`extern "C" fn usleep(us: u32) -> i32;`, link with `-l`).

## 10. Errors that help

Every error has the file, line and column, the source line with a caret, and where
possible a hint:

```text
main.c2:2:7: error: undeclared variable `cout`
   2 | print(cout);
     |       ^~~~
help: did you mean `count`?
```

## 11. Gradients

`grad(f, x, ...)` differentiates a whole C// function, loops and branches included, with
respect to its first argument; `hvp` gives second derivatives. Details:
[autodiff.md](autodiff.md).

```c2
fn f(x: f32) -> f32 {
    var y: f32 = x;
    for i in 0..3 {
        y = y * x;      // y = x^4
    }
    return y;
}
print(grad(f, 2.0), hvp(f, 2.0, 1.0));   // 32.0 48.0
```

## 12. Tools

* `c2c fmt` formats code (`--check` for CI).
* `c2c emit` shows the generated C++ (`--ir`: fusion plan, `--target cuda`: CUDA).
* `c2c build --debug` adds bounds checks on every tensor index with `.c2` line numbers.
* `c2c run --nan-check` stops at the first NaN or infinity and names its line.
* Editor support: [editors.md](editors.md).

Next: [reference.md](reference.md) for the full language, [stdlib.md](stdlib.md) for the
library.
