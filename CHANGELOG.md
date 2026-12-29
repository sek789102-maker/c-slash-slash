# Changelog

## v0.6.0 (in progress) — AI stack

### Automatic differentiation
- `grad(f, x, ...)`: reverse-mode gradients of whole C// functions — loops, `if`, early
  returns, structs, tensors, calls into other functions, `&mut` parameters. Derivative
  functions are generated as C// source (`c2c emit --grad`), type-checked and compiled
  like the rest of the program; the interpreter runs them too.
- `value_and_grad`, `hvp` (Hessian-vector products, forward-over-reverse), `jvp`
  (forward mode), `gradcheck` (central differences).
- `@grad(rule) fn`: custom derivative rules. `@checkpoint fn`: recomputed in the
  backward pass instead of storing intermediates.
- `--nan-check` (`c2c run` and `c2c interp`): stops at the first NaN or infinity with the
  `.c2` line that stored it, also inside generated derivative code.

### Training library
- `std/optim`: AdamW, Lion, SGD (momentum / Nesterov), Muon (Newton-Schulz); checked
  against reference implementations.
- `std/schedule`: warmup, cosine, warmup-cosine, linear, step, exponential, inverse-sqrt,
  warmup-stable-decay, one-cycle.
- `std/train`: gradient-norm and value clipping, gradient accumulation, dynamic loss
  scaling, EMA of weights. Checkpoints: `save` / `load` of a struct holding model,
  optimizer, step and RNG; resumed runs are bit-identical.
- `std/fp8`: OCP E4M3 / E5M2 encode and decode (round to nearest even, saturating),
  FP8 matrices with per-tensor scales, `fp8_e4m3` for FP8 training (E5M2 gradients).
- `std/lora`: LoRA adapters, QLoRA with NF4 4-bit base weights, merging.
- `std/align`: cross-entropy from logits, token / sequence log-probabilities,
  distillation, DPO, GRPO.
- Examples `train_toolkit.c2` and `finetune_align.c2`; guide `docs/training.md`.

### Model building
- `einsum("spec", a, ...)`: up to 8 operands; spec, ranks and fixed axis sizes checked at
  compile time; planned as pairwise contractions, each a batched GEMM (blocked
  micro-kernel for large problems, batches on the thread pool). Derivatives are einsums.
- `take(t, ids)` / `scatter_add(src, ids, n)` (gather and its adjoint), `unfold` / `fold`
  (sliding-window patches of 1-, 2- and 3-D channels-last batches, and their adjoint),
  `detach(x)` (zero derivative).
- `std/layers`: linear, RMSNorm, SiLU, SwiGLU, embeddings, RoPE, causal multi-head
  attention, a pre-norm transformer block, conv1d / conv2d / conv3d, causal depthwise
  conv, average / max / global pooling.
- `std/moe`: top-k routed mixture of SwiGLU experts, load-balancing loss.
- `std/ssm`: the selective scan and the Mamba block.
- `std/diffusion`: linear and cosine schedules, `q_sample`, timestep embeddings, DDPM
  and DDIM steps.
- `std/gnn`: edge-list graphs, GCN, mean aggregation, graph attention.
- Examples `transformer_lm.c2`, `transformer_moe.c2`, `vision_graph.c2`,
  `mamba_diffusion.c2`; guide `docs/models.md`.
- Fix (autodiff): a call to a helper returning an integer (e.g. a shape computation)
  inside a differentiated function failed to type-check.

### Language and runtime
- `log_softmax(x)` builtin (numerically stable; first and second derivatives).
- New builtins: `zeros_like`, `clone`, `full_like`, `reshape`, `numel`, `flatten`,
  `unflatten`, `resize`, `bytes`, `read_file`, `write_file`, `print_text`, `to_bits`,
  `from_bits`, `step`, `sign`, `gelu_grad`; `save` / `load` of whole structs
  (checkpoints); tensors up to rank 5.
- Fix: `-t` of a fixed-size tensor failed to compile.
- Fix: a typed scalar on the left of a tensor (`s * t`) was rejected.
- Fix: bf16 matrix products and casts crashed Clang 18 on AVX-512 machines; f32 -> bf16
  now rounds in integer arithmetic (same result as the interpreter on every CPU).
- Fix: a struct returned by a call could not be passed straight to a `&` parameter.
- Fix: `abs(-0.0)` returned `-0.0`.
- `c2.toml` accepts TOML literal strings `'...'` (Windows paths); a bad escape names
  itself and the fix. A `#` after an escaped quote no longer starts a comment.
- Fix (Windows): programs using matrix multiplication crashed with an access violation
  when built by MinGW GCC 15, which uses native Windows TLS: the runtime no longer has
  `thread_local` objects with destructors (GEMM buffers live in per-thread slots of a
  static array; the autodiff tape keeps trivial thread-local pointers into storage freed at
  exit). MinGW GCC code is assembled with `-Wa,-muse-unaligned-vector-move` (probed), as
  GCC cannot keep 32- and 64-byte stack spills aligned on Win64 (GCC bug 54412).

## v0.5.1

- New showcase example `god_mode.c2` (Mandelbrot fractal, a neural network trained with
  backprop, self-attention, parallel prime search), also in the Android app's Examples.

## v0.5.0 — Interpreter & Android app

- `c2c interp file.c2`: a built-in interpreter that runs C// without a C++ compiler. Output
  is identical to compiled programs (integer wrapping, f32/f16/bf16 rounding, number
  formatting, tensor operators); checked on every example, the regression corpus and by
  the differential fuzzer. Runtime errors (division by zero, out-of-bounds index, stack
  overflow) are reported with the `.c2` location.
- C// Playground for Android: editor with syntax colors and symbol keys, Run / Stop,
  Format, bundled examples, errors with source snippets. The APK is built by GitHub
  Actions (`Android APK` workflow), tested on an emulator, and attached to releases.
  See `docs/android.md`.

## v0.4.0 — Developer Experience & Testing

### Developer experience
- Readable errors: source snippet with caret underline, notes (e.g. where a value was moved) and "did you mean" suggestions
- `c2c fmt` formatter (`--check` for CI, `-` for stdin) and `c2c check` (fast type-check)
- Package manager: `c2c new`, `c2.toml`, path and git dependencies, `c2c fetch` / `update`, `c2.lock`
- Standard library: `std/math`, `std/random` (PCG32), `std/stats`, `std/bits` (register fields), `std/time`
- Documentation in `docs/`: guide, language reference, stdlib, CLI, packages, editors, testing
- Editor support: VS Code extension (highlighting, formatting, diagnostics) and Vim/Neovim

### Testing & benchmark
- Unit, integration and regression tests (`tests/regression/*.c2`)
- Fuzzing: front-end robustness plus differential testing of integer arithmetic against a Rust reference
- Cross-platform: AArch64 (run under QEMU), Windows x64 (MinGW) builds, native macOS and Windows CI
- Sanitizers in CI: ASan + UBSan (Linux, macOS), TSan (Linux)
- Benchmark against C++, Rust and Python under the same conditions: see `bench/RESULTS.md`

### Fixes
- Thread-pool race that could run a job of the next parallel region early (use-after-free in GEMM), found by ASan
- Formatter could glue tokens (`- >` → `->`), found by the fuzzer
- Windows: aligned allocation, `.exe` suffix, byte-identical stdout, MinGW g++ preferred

### Known issue
- `examples/tensor_ops.c2` sometimes crashes on the native Windows CI runner (see `docs/cli.md`)

## v0.3.0

- Initial open-source release: core language, tensor engine with fusion, GEMM micro-kernel, thread pool, GPU kernel syntax, transformer example.
