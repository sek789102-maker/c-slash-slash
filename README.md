# C// (C-Slash-Slash)

**C//** is a systems programming language (`.c2` files) built for one goal: **extreme
performance for AI workloads and direct hardware control**. The compiler `c2c` is written
in Rust (no external crates) and compiles C// to C++20, or to CUDA C++ with
`--target cuda`, then calls `clang++` / `g++` / `nvcc` to build a native binary.

> ภาษาไทย: C// คือภาษาโปรแกรมระบบที่ออกแบบมาเพื่อประสิทธิภาพสูงสุดสำหรับงาน AI และการควบคุมฮาร์ดแวร์โดยตรง
> คอมไพเลอร์ `c2c` เขียนด้วย Rust แปลงโค้ดเป็น C++20 หรือ CUDA แล้วคอมไพล์เป็นไบนารีเนทีฟ ยินดีต้อนรับทุกคนร่วมพัฒนา!

```c2
// A dense layer: one GEMM, with bias + ReLU fused into its epilogue.
fn dense(x: &tensor<f32, [?, ?]>, w: &tensor<f32, [?, ?]>, b: &tensor<f32, [?]>) -> tensor<f32, [?, ?]> {
    return relu(x @ w + b);
}

var hits: atomic<i64> = 0;
parallel for i in 0..1000000 {      // data races are compile errors
    if i % 7 == 0 { atomic_add(hits, 1); }
}

let regs = mmio_sim(16);            // real hardware: 0x4000_0000 as *volatile u32
regs[0] = atomic_load(hits) as u32;
print("multiples of 7:", regs[0]);
```

## Features (v0.3)

- **Core language:** `fn` / `inline fn`, `struct`, `&T` / `&mut T`, `if/while/for`,
  `break/continue/return`, `import "file.c2";`, ownership with compile-time
  use-after-move errors (RAII, no GC), pointers, `*volatile` MMIO, `atomic<T>`,
  `extern "C"` FFI, file I/O, `f16` / `bf16` / `int8`.
- **Tensors:** static or dynamic shapes `tensor<f32, [?, 64]>`, zero-copy views
  `x[0..k, :]`, `transpose`, `@` matmul, broadcasting, `softmax`, `layernorm`, `gelu`,
  `relu`, `sum(x, axis)`, explicit SIMD `vec<f32, 16>`.
- **Tensor IR with kernel fusion:** `relu(x @ w + b)` is a single GEMM whose epilogue
  applies the bias and activation in registers (`c2c emit --ir` shows the plan).
- **Performance runtime:** persistent thread pool, packed AVX-512 GEMM micro-kernel
  (~230 GFLOP/s f32 on 4 cores), race-free `parallel for` / `simd for` with `reduce`.
- **GPU:** `@kernel fn`, `launch k[grid, block](...)`, `device<T>`; emulated on the CPU by
  default, or emitted as CUDA C++ with `--target cuda`.
- **Diagnostics & debugging:** `file:line:col` errors with carets, `#line` directives,
  `--debug` runtime bounds checks.

## Quick start

Requirements: Rust (stable), and `clang++` or `g++` with C++20 support.

```bash
cargo build --release
./target/release/c2c run examples/hello.c2
./target/release/c2c run examples/transformer_hw_control.c2
./target/release/c2c emit --ir examples/tensor_ops.c2       # fusion plan
./target/release/c2c emit --target cuda examples/gpu_saxpy.c2 # CUDA C++
```

`c2c --help` lists all options (`--debug`, `--openmp`, `-l lib`, `--cxx`, `--portable`, ...).

## Examples

| File | Shows |
|------|-------|
| `examples/hello.c2` | variables, arithmetic, print |
| `examples/lang_tour.c2` | functions, structs, imports, pointers, MMIO, atomics, FFI, f16, I/O |
| `examples/tensor_ops.c2` | dynamic tensors, views, fused matmul, NN ops, int8, SIMD |
| `examples/gpu_saxpy.c2` | `@kernel`, `launch`, device buffers |
| `examples/ai_bench.c2` | hand-written parallel loops vs the built-in GEMM |
| `examples/transformer_hw_control.c2` | MHSA + FFN (f32/f16) driving simulated hardware registers |

## Architecture

```
.c2 → lexer → parser → AST → sema (types, ownership, race checks)
    → tensor IR + fusion → codegen → C++20 / CUDA → clang++ / g++ / nvcc → binary
```

See [`CLAUDE.md`](CLAUDE.md) for the full architecture, module map, semantics decisions,
measured results and roadmap.

## Contributing

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md). Good first areas:
lifetime checking for views, generics, autodiff, an LLVM/MLIR backend, real-GPU CI,
tensor-core / AMX kernels.

## License

[MIT](LICENSE)
