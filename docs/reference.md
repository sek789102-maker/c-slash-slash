# C// language reference (v0.3)

## Lexical structure

* Comments: `// line` and `/* block */`.
* Identifiers: letters, digits, `_` (not starting with a digit).
* Integer literals: `42`, `0xFF`, `0b1010`, `1_000_000`. Float literals: `3.14`, `1e-9`.
  Untyped literals take the type their context expects; with no context, integers are
  `i64` and floats `f64`.
* Strings: `"text"` with `\n \t \r \0 \" \\` escapes (type `str`).
* Keywords: `let var fn struct const import extern inline if else while for in break
  continue return as true false`. Contextual words: `mut parallel simd reduce launch
  kernel volatile tensor vec atomic device print`.

## Types

| Type | Meaning |
|---|---|
| `i8 i16 i32 i64`, `u8 u16 u32 u64` | integers (`int8` = `i8`); small types wrap at their width |
| `f16 bf16 f32 f64` | floats (`f16`/`bf16` computed in f32, rounded back after every op) |
| `bool`, `str` | booleans, read-only strings |
| `tensor<T, [d0, d1, ...]>` | n-d array; each dim is a constant, `?` (dynamic) or a name (see below). All-static: inline storage. Otherwise owned heap storage (move-only, RAII) |
| `vec<T, N>` | explicit SIMD vector of `N` lanes |
| `atomic<T>` | atomic integer, usable from parallel loops |
| `device<T>` | GPU (or emulated) buffer, move-only |
| `*T`, `*volatile T` | raw pointers; volatile accesses are never merged, reordered or removed |
| `&T`, `&mut T` | borrowed parameters (shared / exclusive) |
| `struct Name { field: T, ... }` | records; owning if a field owns heap memory |

There are no implicit conversions between variables: use `expr as T`.

### Named dimensions

A dimension in a function's signature can be a name that is not a constant: `B`, `D`,
`heads`. The name stands for one size, the same everywhere the signature and body use it.
It is dynamic (heap storage) but checked:

- **at compile time**, wherever the sizes are known: `@`, broadcasting, assignments and
  returns reject two different names (`D` vs `H`) and two different numbers;
- **at each call**: the arguments bind the callee's names (to numbers or to the caller's
  own names), a name bound twice to different sizes is an error at the argument, and the
  result type carries the caller's sizes;
- **when the function starts**, for sizes only known at run time: parameters sharing a
  name must agree, or the program stops with `file:line: runtime error: dimension `D`
  differs between `x` and `w` (3 vs 4)`. Both backends check; the cost is one comparison
  per shared name per call.

```c2
fn linear(x: &tensor<f32, [B, I]>, w: &tensor<f32, [I, O]>, b: &tensor<f32, [O]>) -> tensor<f32, [B, O]> {
    return x @ w + b;
}

fn mlp(x: &tensor<f32, [N, D]>, w1: &tensor<f32, [D, H]>, b1: &tensor<f32, [H]>, w2: &tensor<f32, [H, C]>, b2: &tensor<f32, [C]>) -> tensor<f32, [N, C]> {
    let h: tensor<f32, [N, H]> = relu(linear(x, w1, b1));
    return linear(h, w2, b2); // linear(x, w2, b2) is a compile error: `I` is `D`, then `H`
}

let x: tensor<f32, [?, ?]> = full(1.0, 5, 4);
let w1: tensor<f32, [4, 8]> = full(0.5, 4, 8);
let b1: tensor<f32, [?]> = full(0.1, 8);
let w2: tensor<f32, [?, ?]> = full(0.25, 8, 3);
let b2: tensor<f32, [3]> = full(0.0, 3);
let y = mlp(x, w1, b1, w2, b2); // tensor<f32, [?, 3]>: C bound to 3
print(shape(y, 0), shape(y, 1));
```

Names are declared by the signature (parameters or result) and usable in the body; a
name that is neither a constant nor in the signature is an error. A local declaration
with a name (`let h: tensor<f32, [N, H]>`) is checked at compile time only. `grad`,
`vmap` and `@export` accept functions with named dimensions; exported ones see them as
unknown sizes (`None` in the Python stubs).

## Operators (lowest to highest precedence)

| Level | Operators |
|---|---|
| 0 | `\|\|` |
| 1 | `&&` |
| 2 | `== != < <= > >=` (non-associative) |
| 3 | `\|` |
| 4 | `^` |
| 5 | `&` |
| 6 | `<< >>` |
| 7 | `+ -` |
| 8 | `* / % @` (`@` = matrix multiply) |
| 9 | `as` |
| 10 | unary `- ! ~ & *` |
| 11 | `.field`, `[index]`, calls |

Binary operators are left-associative. Bitwise operators bind tighter than comparisons
(as in Rust, unlike C). Integer `/` and `%` truncate toward zero; float `%` is `fmod`.
Signed overflow and division by zero are undefined behaviour (as in C++).

## Items

```c2
const LIMIT: i64 = 100;               // compile-time constant (type optional)

struct Pair {
    a: f32,
    b: f32,
}

fn add(x: i64, y: i64) -> i64 {       // functions
    return x + y;
}

inline fn sq(x: f32) -> f32 {         // forced inlining
    return x * x;
}

@kernel fn fill(v: device<f32>, n: i64) {   // GPU kernel
    let i = global_id();
    if i < n { v[i] = 1.0; }
}

fn sq_rule(x: f32, g: f32, dx: &mut f32) { dx += 2.0 * x * g; }
@grad(sq_rule) fn sq2(x: f32) -> f32 {  // custom derivative (see autodiff.md)
    return x * x;
}

@checkpoint fn block(x: f32) -> f32 {  // recomputed in the backward pass
    return tanh(x) * x;
}

@export fn twice(x: &tensor<f32, [?]>) -> tensor<f32, [?]> {  // callable from Python / C
    return x * 2.0;
}

extern "C" fn labs(x: i64) -> i64;    // C function (link libraries with -l)

print(add(LIMIT, 1), sq(3.0), labs(-4), grad(sq2, 1.5), block(1.0), sum(twice(full(1.0, 3))));
```

`@export` functions go into libraries built with `c2c build --lib` / `--python`
([python.md](python.md)); in programs they are ordinary functions.

`import "path.c2";` loads declarations from another file (relative path, package
dependency or `std/...`, see [packages.md](packages.md)). Imported files contain only
declarations; the main file's top-level statements form the program's entry point.

## Statements

* `let name [: T] = expr;` (immutable), `var name [: T] [= expr];` (mutable).
* Assignment: `= += -= *= /= %= &= |= ^= <<= >>=`. Assigning to a tensor writes its
  elements (with broadcasting); it never rebinds.
* `if cond { } else if cond { } else { }`, `while cond { }`.
* `for i in a..b { }`; `simd for` (vector lanes); `parallel for` (all cores); both accept
  `reduce(op: var, ...)` with `op` `+` or `*`.
* `break`, `continue`, `return [expr];`.
* `launch kernel[grid, block](args);`.
* `print(a, b, ...)` prints its arguments separated by spaces and a newline.

## Ownership and borrowing

* Heap tensors, device buffers and structs that contain them are moved by `let b = a`,
  by-value arguments and `return`. A moved value cannot be used (compile error with the
  location of the move). Values are freed when their owner goes out of scope.
* `&T` / `&mut T` parameters borrow without moving; `&mut` is required to modify.
* Views (`x[a..b, :]`, `transpose(x)`) are zero-copy and may not be taken from
  temporaries.
* Inside `parallel for` / `simd for`, writes to outer scalars must be declared in
  `reduce(...)` or go through `atomic<T>`; data races are compile errors.

## Builtin functions

| Group | Functions |
|---|---|
| Math (scalars, tensors elementwise) | `sqrt exp log tanh sin cos round floor ceil sigmoid relu gelu step sign gelu_grad` |
| Scalar | `abs(x) min(a, b) max(a, b) fma(a, b, c) now() threads() exit(code) cstr(s) mmio_sim(n)` |
| Tensors | `zeros(d...) full(value, d...) shape(t, axis) transpose(t) softmax(t) log_softmax(t) layernorm(t, gamma, beta) sum(t) sum(t, axis) save(path, t) load(path, t)` |
| Values | `zeros_like(x) clone(x) detach(x) full_like(t, v) reshape(t, d...) numel(x) flatten(x) unflatten(x, v) resize(t, d...)` (tensors and structs) |
| Model building ([models.md](models.md)) | `einsum("spec", a, ...) take(t, ids) scatter_add(src, ids, n) unfold(x, k, stride, pad) fold(cols, like, k, stride, pad)` |
| Bytes and files | `bytes(s) read_file(path) write_file(path, data) print_text(data) to_bits(x) from_bits(n)` |
| Programs and sockets | `arg_count() arg(i) flush() tcp_listen(host, port) tcp_connect(host, port) tcp_port(h) tcp_accept(h, ms) tcp_read(h, max, ms) tcp_write(h, data) tcp_eof(h) tcp_close(h)` |
| Autodiff ([autodiff.md](autodiff.md)) | `grad(f, x, ...) value_and_grad(f, x, ..., out) hvp(f, x, v, ...) jvp(f, x, v, ...) gradcheck(f, x, ...) vmap(f, xs, ...)` |
| SIMD | `vload(t, i) vstore(t, i, v) splat(x) hsum(v)` |
| Atomics | `atomic_load atomic_store atomic_add atomic_sub atomic_cas` |
| GPU host | `device_alloc(n) to_device(dev, t) to_host(t, dev)` |
| GPU kernel | `global_id() thread_id() block_id() block_dim() grid_dim()` |

`now()` returns seconds (f64); `threads()` the worker count; `mmio_sim(n)` a simulated
`*volatile u32` register file. User functions cannot reuse builtin names.

`detach(x)` is `clone(x)` with a zero derivative (a constant to `grad`). The model-building
builtins:

- `einsum("ij,jk->ik", a, b)`: Einstein summation over up to 8 float operands of one
  element type. Labels are letters; a label repeated across operands is matched, and
  summed over unless it is in the output. Without `->` the output is the labels that
  appear once, in alphabetical order. The spec must be a string literal: it is checked at
  compile time (rank of every operand, sizes of fixed axes) and planned into pairwise
  contractions, each a batched GEMM.
- `take(t, ids)`: rows `t[ids[i], ...]`, shape `[len(ids), ...]` (embedding lookup,
  gather). `scatter_add(src, ids, n)`: an `[n, ...]` tensor whose row `ids[i]` receives
  the sum of `src[i, ...]`; each is the other's derivative.
- `unfold(x, k, stride, pad)`: the sliding `k`-wide windows of a channels-last batch
  `[N, ..., C]` with 1, 2 or 3 spatial axes, as rows of a patch matrix
  `[N * windows, k^d * C]` (zero padding). Convolution is `unfold(x, ...) @ w`.
  `fold(cols, like, k, stride, pad)` sums patches back into the shape of `like`.

Index errors (`take index out of range (3 vs 3)`) and size mismatches are runtime errors
with the source location.

Programs and sockets:

- `arg_count()` and `arg(i)` are the program's arguments, the words after `--` in
  `c2c run file.c2 -- a b` (or after the executable's name); `arg` of a missing index is
  `""`. `flush()` writes out what `print` has buffered (for programs that run for long).
- TCP sockets are small integer handles, numbered the same way compiled and in the
  interpreter (the lowest free number is reused); -1 is failure. `tcp_listen(host,
  port)` listens on IPv4 (`"localhost"` is 127.0.0.1; port 0 picks a free one, which
  `tcp_port(h)` tells). `tcp_accept(h, ms)` waits up to `ms` milliseconds for a
  connection (0: just checks; -1: forever). `tcp_read(h, max, ms)` returns up to `max`
  bytes, empty if none arrived in time or the peer closed (then `tcp_eof(h)` is true).
  `tcp_write(h, data)` sends all of `data`. Broken connections never raise signals. On
  Windows they use Winsock (`ws2_32` is linked when a program uses them).
  [`std/http.c2`](stdlib.md#stdhttp) builds an HTTP server on them.

## Tensor expressions and fusion

Tensor expressions (`@`, broadcasting `+ - * /`, activations, casts) are compiled to a
kernel graph: at most one matmul per kernel with every surrounding elementwise operation
fused into its epilogue, and pure elementwise trees as one loop nest. `softmax`,
`layernorm` and `sum` are kernel boundaries. `c2c emit --ir` prints the plan.

```c2
let x: tensor<f32, [4, 8]> = full(1.0, 4, 8);
let w: tensor<f32, [8, 2]> = full(0.5, 8, 2);
let b: tensor<f32, [2]> = [1, -9];
let y = relu(x @ w + b);     // one kernel
print(y[0, 0], y[0, 1]);     // 5.0 0.0
```
