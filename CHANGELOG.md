# Changelog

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
