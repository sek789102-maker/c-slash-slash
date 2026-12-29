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

## Features (v0.6)

- **Automatic differentiation:** `grad(f, x, ...)` over whole programs (loops, branches,
  structs, calls), `value_and_grad`, Hessian-vector products `hvp`, forward-mode `jvp`,
  `gradcheck` against central differences, custom rules `@grad(rule)`, memory-saving
  `@checkpoint`, and `--nan-check` that names the line producing a NaN. Derivatives
  are generated as C// source and compiled like hand-written code
  ([docs/autodiff.md](docs/autodiff.md)).
- **Training library:** AdamW, Lion, SGD and Muon; nine learning-rate schedules;
  gradient clipping and accumulation; bf16, f16 (loss scaling) and FP8 (E4M3/E5M2)
  training; checkpoint save / bit-exact resume; LoRA and QLoRA (4-bit NF4);
  distillation, DPO and GRPO losses; token-file data loading with shuffling and sharding
  ([docs/training.md](docs/training.md)).
- **Model building:** compile-time-checked `einsum`, gather / scatter, patch
  (un)folding; layers for transformers (attention, RoPE, RMSNorm, SwiGLU, embeddings),
  1-/2-/3-D convolution and pooling, mixture of experts, Mamba state-space blocks,
  diffusion (DDPM / DDIM) and graph networks (GCN, GAT) — all differentiable
  ([docs/models.md](docs/models.md)).
- **LLM inference:** GGUF and safetensors files (ggml quantizations bit-exact), BPE
  tokenizers equal to Hugging Face's, a Llama-architecture model with a multi-sequence
  KV cache (int8, sliding window), int8 / int4 / 1.58-bit weights, speculative
  decoding, continuous batching, JSON-constrained output and an OpenAI-compatible
  server that runs on the Android app too ([docs/inference.md](docs/inference.md)).
- **Speed and scale:** statements fused into whole-block kernel graphs, tensors freed
  after their last use into a caching allocator, self-tuning GEMM block sizes
  (`C2_TUNE=1`), a profiler (`--profile`, Chrome traces), `vmap`, FlashAttention, sparse matrices, and data-parallel training
  across processes and machines with a ring all-reduce
  ([docs/performance.md](docs/performance.md)).
- **Core language:** `fn` / `inline fn`, `struct`, `&T` / `&mut T`, `if/while/for`,
  `break/continue/return`, `import "file.c2";`, ownership with compile-time
  use-after-move errors (RAII, no GC), pointers, `*volatile` MMIO, `atomic<T>`,
  `extern "C"` FFI, file I/O, `f16` / `bf16` / `int8`.
- **Tensors:** static, dynamic or named shapes (`tensor<f32, [?, 64]>`,
  `tensor<f32, [B, D]>`; names are unified across calls at compile time), zero-copy views
  `x[0..k, :]`, `transpose`, `@` matmul, broadcasting, `softmax`, `layernorm`, `gelu`,
  `relu`, `sum(x, axis)`, explicit SIMD `vec<f32, 16>`.
- **Tensor IR with kernel fusion:** `relu(x @ w + b)` is a single GEMM whose epilogue
  applies the bias and activation in registers (`c2c emit --ir` shows the plan).
- **Performance runtime:** persistent thread pool, packed AVX-512 GEMM micro-kernel
  (~230 GFLOP/s f32 on 4 cores), race-free `parallel for` / `simd for` with `reduce`.
- **GPU:** `@kernel fn`, `launch k[grid, block](...)`, `device<T>`; emulated on the CPU by
  default, or built for NVIDIA (`--target cuda`), AMD (`hip`), any Vulkan GPU (`vulkan`)
  or emitted as Metal for Apple; `std/gpu` has matmul, RMSNorm, softmax, RoPE and more as
  kernels. CI runs Vulkan programs on a software driver and compiles CUDA / HIP to
  machine code; no real GPU has run them yet ([docs/gpu.md](docs/gpu.md)).
- **ONNX and NPUs:** `std/onnx` exports any graph or a whole LLM (f32 or int8) for
  ONNX Runtime, TensorRT, OpenVINO and phone NPUs ([docs/onnx.md](docs/onnx.md)).
- **Python and C:** `@export fn` + `c2c build --python` gives a numpy-friendly Python
  module (and a C header) for the functions ([docs/python.md](docs/python.md)).
- **Developer experience:** errors with source snippets, notes and "did you mean"
  suggestions; `c2c fmt` formatter; `c2c check`; `c2c interp` (built-in interpreter,
  no C++ compiler needed); an Android app; packages (`c2.toml`, path and git
  dependencies, `c2.lock`); a standard library (`std/math`, `std/random`, `std/stats`,
  `std/bits`, `std/time`, plus the training modules); VS Code and Vim support; `#line` directives and `--debug`
  bounds checks.
- **Testing:** unit, integration, regression and fuzz tests (including differential
  testing against a reference evaluator), AArch64 and Windows cross-builds in CI, and a
  fair benchmark against C++, Rust and Python.

## Quick start

Requirements: Rust (stable), and `clang++` or `g++` with C++20 support.

```bash
cargo build --release
export PATH="$PWD/target/release:$PATH"
c2c new hello && (cd hello && c2c run)          # a new package
c2c run examples/hello.c2
c2c interp examples/hello.c2                    # no C++ compiler needed
c2c run examples/transformer_hw_control.c2
c2c emit --ir examples/tensor_ops.c2            # fusion plan
c2c emit --target cuda examples/gpu_saxpy.c2    # CUDA C++
c2c fmt --check examples                        # formatter
```

**Android:** the C// Playground app runs C// on your phone (editor, examples, the
built-in interpreter). Download the APK from the **Actions** tab (workflow *Android APK*,
artifact `c2-playground-apk`) or from a release; see [docs/android.md](docs/android.md).

Documentation: [guide](docs/guide.md) · [language reference](docs/reference.md) ·
[standard library](docs/stdlib.md) · [CLI](docs/cli.md) · [packages](docs/packages.md) ·
[editors](docs/editors.md) · [testing](docs/testing.md) · [Android app](docs/android.md).

## Benchmark (same algorithms, same conditions)

Median ms on a 4-core Xeon (AVX-512), clang++ 18 for C// and C++. Full table, method and
how to run it on your machine: [bench/](bench/README.md).

| workload | C// | C++ | Rust | Python | NumPy |
|---|---:|---:|---:|---:|---:|
| matmul 512, loops, 1 thread | 7.9 | 8.1 | 9.4 | 5246 | — |
| matmul 512, loops, all cores | 2.5 | 2.6 | 2.8 | — | — |
| matmul 512, best tool (`@` / BLAS) | 1.3 | — | — | — | 0.8 |
| saxpy + relu, 1M x 10 | 3.1 | 3.2 | 3.2 | 764 | 34 |

The same loops run at C++ speed, and the built-in `@` is about 6x faster than
hand-written loops. NumPy's BLAS is still faster than C//'s GEMM at this size.

## Examples

| File | Shows |
|------|-------|
| `examples/hello.c2` | variables, arithmetic, print |
| `examples/lang_tour.c2` | functions, structs, imports, pointers, MMIO, atomics, FFI, f16, I/O |
| `examples/tensor_ops.c2` | dynamic tensors, views, fused matmul, NN ops, int8, SIMD |
| `examples/gpu_saxpy.c2` | `@kernel`, `launch`, device buffers |
| `examples/ai_bench.c2` | hand-written parallel loops vs the built-in GEMM |
| `examples/transformer_hw_control.c2` | MHSA + FFN (f32/f16) driving simulated hardware registers |
| `examples/stdlib_tour.c2` | the standard library: math, PCG32 random, stats, register fields, timing |
| `examples/transformer_lm.c2` | a transformer LM (RoPE, attention, RMSNorm, SwiGLU) trained from scratch |
| `examples/transformer_moe.c2` | the same with a top-2 mixture of experts |
| `examples/vision_graph.c2` | 2-D / 3-D CNNs, GCN and GAT node classification |
| `examples/mamba_diffusion.c2` | a Mamba block with long memory; a diffusion model sampled with DDIM |
| `examples/tiny_llm.c2` | text → BPE tokenizer → trained Llama → GGUF file → loaded back → generated text |
| `examples/llm_server.c2` | an OpenAI-compatible server for a GGUF model (streaming, JSON mode, batching) |
| `examples/data_parallel.c2` | data-parallel training over 1..N processes or machines (ring all-reduce) |

## Architecture

```
.c2 → lexer → parser → AST → sema (types, ownership, race checks)
    → tensor IR + fusion → codegen → C++20 / CUDA → clang++ / g++ / nvcc → binary
```

See [`CLAUDE.md`](CLAUDE.md) for the full architecture, module map, semantics decisions,
measured results and roadmap.

## Contributing

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md). Good first areas:
more stdlib modules, a language server, lifetime checking for views, generics, autodiff,
an LLVM/MLIR backend, real-GPU CI, tensor-core / AMX kernels.

## License

[MIT](LICENSE)
