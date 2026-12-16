# `c2c` command line

```text
c2c build <file.c2> [-o <output>] [options]   Compile to a native executable
c2c run   <file.c2> [options]                 Compile and run immediately
c2c emit  <file.c2> [options]                 Print the generated C++20 (or CUDA) code
c2c fmt   [--check] <files or dirs...>        Format .c2 files in place
c2c new <dir> [--lib]                         Create a package
c2c build | run                               Inside a package: build/run its entry point
c2c fetch                                     Download git dependencies (pinned in c2.lock)
c2c update                                    Move git dependencies to the newest requested revision
c2c --help | --version
```

## Build options

| Option | Effect |
|---|---|
| `-o <path>` | Output executable (default: the input name without `.c2`; in a package `target/<name>`) |
| `--debug` | Bounds-check every tensor index (errors name the `.c2` line), `-O1 -g` |
| `--openmp` | Run `parallel for` with OpenMP instead of the built-in thread pool |
| `--target cuda` | Emit CUDA C++ (`@kernel` → `__global__`) and build with `nvcc` |
| `-l <lib>` / `-l<lib>` | Link a C library (for `extern "C"` functions) |
| `--cxx <compiler>` | Host C++ compiler (default: `$CXX`, then `clang++`, then `g++`) |
| `--portable` | Do not tune for the build machine's CPU (no `-march=native` / `-mcpu=native`) |
| `--keep-cpp` | Keep the generated C++ next to the executable |
| `--ir` | (`emit`) print the kernel-fusion plan instead of C++ |
| `--no-line` | (`emit`) omit `#line` directives |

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
