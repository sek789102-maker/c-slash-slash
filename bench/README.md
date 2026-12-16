# Cross-language benchmark: C// vs C++ vs Rust vs Python

```sh
cargo build --release
python3 bench/run.py            # --runs N (default 5), --cxx g++ (default: $CXX or clang++)
```

The runner builds and runs [`bench.c2`](bench.c2), [`bench.cpp`](bench.cpp),
[`bench.rs`](bench.rs) and [`bench.py`](bench.py), checks that every language computed
the same checksums, and writes [`RESULTS.md`](RESULTS.md).

## Same conditions

| | |
|---|---|
| Algorithms | Identical loops in every language (same loop order, same operations); no external libraries except where a column says so |
| Data | Same sizes, same deterministic inputs, same checksum (verified by the runner) |
| Precision | f32 everywhere, except pure Python (only has f64 floats) |
| Memory | 64-byte aligned buffers in C//, C++ and Rust (C// tensors are aligned by default; C++ and Rust get an aligned allocator) |
| Compiler | C// and C++ use **the same** C++ compiler and flags (`-O3 -march=native -ffp-contract=fast -fno-exceptions -fno-rtti -pthread`). Rust: `rustc -C opt-level=3 -C target-cpu=native` |
| Threads | `matmul_mt` uses all logical cores in every language (`parallel for` / `std::thread` / `std::thread::scope`) |
| Timing | Inside each program around the workload only (no process start-up); median of N runs |

## Workloads

| name | what it measures |
|---|---|
| `fib` | recursive calls and integer arithmetic (`fib(32)`) |
| `saxpy_relu` | streaming f32 arithmetic and vectorization (`y = max(0.5y + 1.5x, 0)`) |
| `matmul_1t` | 512×512 f32 matrix multiply, plain i-k-j loops, one thread |
| `matmul_mt` | the same loops with rows split across all cores |
| `matmul_best` | the best matmul each language ships: C// built-in `@` (packed GEMM micro-kernel + thread pool) vs NumPy `@` (BLAS). C++ and Rust have none in their standard libraries |
| `softmax` | row softmax 1024×1024 with `exp`, one thread |

## How to read the results

* For the same loops, **C// ≈ C++**: c2c emits plain C++ for them, so this measures
  that the language adds no overhead (no hidden bounds checks, copies or boxing).
* C//'s advantages come from what the language does *for* you: aligned tensors by
  default (with the default `std::vector` allocator, the C++ matmul loops ran about
  1.6x slower on an AVX-512 machine), `parallel for` without thread boilerplate, and a
  built-in `@` that is ~6x faster than the hand-written loop.
* Rust's `f32::exp` beats the C library `expf` on the softmax loop here. NumPy's BLAS
  still beats C//'s built-in GEMM at this size. Both are real gaps to work on.
* Pure Python is one to three orders of magnitude slower. CPython threads cannot run
  Python code in parallel (GIL), so `matmul_mt` is not measured for it.

Numbers depend on the CPU, the compiler and its version: run it on your machine.
