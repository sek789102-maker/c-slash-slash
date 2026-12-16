# Testing and benchmarks

`cargo test` runs everything below except the long fuzz campaign, the cross-platform
script and the cross-language benchmark.

| Suite | Where | What it checks |
|---|---|---|
| Unit tests | `src/**/tests.rs`, `src/sema/tests/` | lexer, parser, sema rules, IR fusion, codegen, formatter, TOML, packages, diagnostics |
| Integration | `tests/cli.rs`, `tests/lang.rs`, `tests/parallel.rs`, `tests/examples.rs`, `tests/tools.rs` | real programs compiled and run with clang++ and g++, `--debug`, every example against `tests/expected/*.out`, `fmt`, `check`, packages with path and git dependencies |
| Regression | `tests/regression/*.c2` (+ `tests/regression.rs`) | one program per fixed bug, expected output or error in `// expect:` / `// expect-error:` header comments |
| Fuzz | `tests/fuzz.rs`, `tests/fuzz/differential.rs` | mutated examples and token soup never panic the front end, codegen or formatter, and the formatter is idempotent and token-preserving; random `u64`/`i64` expressions compiled by c2c print exactly what a Rust reference evaluator computes |
| Interpreter | `tests/interp.rs`, `src/jni.rs` tests | `c2c interp` prints exactly what the compiled programs print for every example and the regression corpus; runtime errors, cancel, output limit, in-memory imports; the differential fuzzer also checks the interpreter |
| Android | `.github/workflows/android.yml`, `scripts/android_smoke_test.sh` | builds the APK for arm64/armv7/x86_64, installs it on an emulator and checks that the app runs `hello.c2` with the expected output |
| Documentation | `tests/docs.rs` | every ```` ```c2 ```` block in README and `docs/` compiles; every stdlib function is documented; editor grammars know every keyword and builtin |
| Sanitizers | `scripts/sanitize.sh [address\|thread] [runs]` | every example's generated C++ under AddressSanitizer + UBSan or ThreadSanitizer, with 1, 3 and 8 threads |
| Cross-platform | `scripts/cross_check.sh` | every example and regression program builds for AArch64 Linux (and runs under QEMU with identical output) and for Windows x64 (MinGW-w64) |
| Benchmarks | `bench/` | C// vs C++ vs Rust vs Python under the same conditions, see [bench/README.md](../bench/README.md) |

## Fuzzing longer

```sh
C2_FUZZ_ITERS=50 C2_FUZZ_SEED=123 cargo test --release --test fuzz
```

Seeds are deterministic: a failure prints the offending input; re-run with the same
seed to reproduce it, then add a file to `tests/regression/`.

## Adding a regression test

```c2
// What broke and why (one line).
// expect: 1.5 -1.5
print(7.5 % 2.0, -7.5 % 2.0);
```

Save it as `tests/regression/<short_name>.c2`; for compile errors use
`// expect-error: <text that must appear>` lines instead.

## CI

`.github/workflows/ci.yml` runs: the full suite on Linux with clang++ and g++, clippy
with `-D warnings`, `c2c fmt --check`, the 400-line rule, the cross-platform script, a
20x fuzz campaign seeded by the run number, sanitizers (ASan + UBSan on Linux and macOS,
TSan on Linux), and native macOS and Windows jobs.

The sanitizer job earned its place: tests that failed only now and then on 3-core macOS
runners led to a use-after-free in the thread pool, a race between regions. ASan
pinpointed it; `tests/regression/pool_region_handoff.c2` keeps it fixed.
