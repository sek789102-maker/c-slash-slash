# `c2c` command line

```text
c2c build <file.c2> [-o <output>] [options]   Compile to a native executable
c2c run   <file.c2> [options] [-- args]       Compile and run immediately
c2c emit  <file.c2> [options]                 Print the generated C++20 (or CUDA) code
c2c check <file.c2>                           Type-check only (fast, for editors)
c2c interp <file.c2> [-- args]                Run with the built-in interpreter (no C++ compiler)
c2c fmt   [--check] <files or dirs...>        Format .c2 files in place
c2c new <dir> [--lib]                         Create a package
c2c build | run                               Inside a package: build/run its entry point
c2c fetch                                     Download git dependencies (pinned in c2.lock)
c2c update                                    Move git dependencies to the newest requested revision
c2c --help | --version
```

Words after `--` are the program's arguments (`arg_count()`, `arg(i)`):
`c2c run examples/llm_server.c2 -- model.gguf 8080`.

## Build options

| Option | Effect |
|---|---|
| `-o <path>` | Output executable (default: the input name without `.c2`; in a package `target/<name>`) |
| `--debug` | Bounds-check every tensor index (errors name the `.c2` line), `-O1 -g` |
| `--openmp` | Run `parallel for` with OpenMP instead of the built-in thread pool |
| `--target <gpu>` | Where `@kernel` functions run: `cpu` (emulated, default), `cuda` (NVIDIA: `nvcc` or clang + `$CUDA_PATH`), `hip` (AMD: `hipcc` or clang), `vulkan` (any vendor: glslangValidator + Vulkan loader), `metal` (`emit` only). With `emit`, `vulkan` / `metal` print the shaders. See [gpu.md](gpu.md) |
| `--gpu-arch <arch>` | GPU architecture for `cuda` / `hip` (`sm_90`, `gfx1100`, ...; clang defaults: `sm_80`, `gfx90a`) |
| `-l <lib>` / `-l<lib>` | Link a C library (for `extern "C"` functions) |
| `--cxx <compiler>` | Host C++ compiler (default: `$CXX`, then `clang++`, then `g++`) |
| `--portable` | Do not tune for the build machine's CPU (no `-march=native` / `-mcpu=native`) |
| `--keep-cpp` | Keep the generated C++ next to the executable |
| `--nan-check` | Stop at the first NaN or infinity a declaration or assignment stores, with its `.c2` line (also `c2c interp --nan-check`) |
| `--profile` | Time every function and tensor statement; report at exit (also `c2c interp --profile`, functions only); see [performance.md](performance.md#profiling) |
| `--lib` | (`build`) A shared library of the `@export fn`s plus a C header; see [python.md](python.md) |
| `--python` | (`build`) `--lib`, plus a Python module (ctypes + numpy) next to the library |
| `--no-plan` | Keep every tensor `let` and free tensors at the end of their scope (no cross-statement fusion, no early frees; see [performance.md](performance.md)) |
| `--ir` | (`emit`) print the kernel-fusion plan instead of C++ |
| `--grad` | (`emit`) print the derivative functions generated for `grad`, `hvp`, ... ([autodiff.md](autodiff.md)) |
| `--no-line` | (`emit`) omit `#line` directives |

## Interpreter

`c2c interp file.c2` runs a program without compiling it, so it works on machines with
no C++ compiler (it is also the engine of the [Android app](android.md)). Output is
identical to `c2c run`: the same integer wrapping, `f32`/`f16`/`bf16` rounding, tensor
operators and number formatting (the test suite checks every example and the regression
corpus against the compiled programs). Differences:

* It is much slower for scalar loops (roughly 100-200 ns per loop step; tensor builtins
  such as `@`, `softmax` and `sum` run as native Rust loops).
* `parallel for`, `simd for` and GPU kernels run sequentially (results are the same).
* The C++ compiler may fuse a multiply and an add (`a * b + c`) into one FMA
  instruction, which rounds once instead of twice. Matmuls, `fma` and the normalization
  builtins round the same way in both engines, but a float computed by a plain
  `a * b + c` can differ in the last bit (for example AdamW's moment updates after a
  few steps).
* `extern "C"` functions are limited to `strlen`, `abs`, `labs`, `llabs` and C math
  functions; real hardware addresses (`0x4000_0000 as *volatile u32`) cannot be accessed
  (use `mmio_sim`).
* Runtime errors (division by zero, out-of-bounds index, stack overflow) are always
  checked and reported with the `.c2` location.
* Output is written as it is printed (so servers and long runs show progress).

## Formatting

`c2c fmt src/ examples/` rewrites files in place: 4-space indentation, canonical spacing,
at most one blank line, one statement per line in multi-line blocks. It keeps your line
breaks, one-line blocks and comments, and never changes the meaning (the token stream
is identical). `c2c fmt --check` changes nothing and exits with status 1 if a file
would be reformatted, which is useful in CI.

## Environment

| Variable | Effect |
|---|---|
| `CXX` | Default host C++ compiler |
| `NO_COLOR` | Disable colored diagnostics (colors are used only when stderr is a terminal) |
| `C2_FUZZ_ITERS`, `C2_FUZZ_SEED` | Scale / reseed the fuzz tests (see [testing.md](testing.md)) |
| `C2_MEM=1` | (compiled programs) print peak tensor memory and allocator reuse at exit |
| `C2_TUNE=1` / `verbose` | (compiled programs) tune matmul block sizes per shape ([performance.md](performance.md)) |
| `C2_TUNE_FILE=path` | Keep the tuned block sizes across runs |
| `C2_TRACE=path.json` | (programs built with `--profile`) write a Chrome / Perfetto trace |

## Exit status

`0` success; `1` compile error (diagnostics on stderr) or `fmt --check` found
unformatted files; `2` invalid command line. `c2c run` exits with the program's status.

## Platforms

Linux x86-64 is fully tested (clang++ and g++). AArch64 Linux and Windows x64 (MinGW-w64
`g++`) are checked by cross-compiling in CI (`scripts/cross_check.sh`; AArch64 binaries
run under QEMU). macOS and native Windows run in CI as non-blocking jobs. MSVC is not
supported (use MinGW-w64 or clang).

**Known issue (Windows):** `examples/tensor_ops.c2` sometimes crashes with an access
violation on the native Windows CI runner. The other examples and suites pass there. It
is not reproduced on Linux under ASan, UBSan or TSan, nor in MinGW cross-builds;
help with a stack trace is welcome.
