# Contributing to C//

Thanks for helping! The project rules (from [`CLAUDE.md`](CLAUDE.md)):

1. The compiler is Rust with **no external crates**.
2. **No file may exceed 400 lines** — split into sub-modules instead.
   Check: `find src tests examples -type f | xargs wc -l | sort -n`
3. Keep stage boundaries clean: lexer → parser → sema → ir → codegen → runtime.
4. Generated code must be zero-overhead: no GC, refcounting, RTTI, exceptions,
   virtual dispatch or iostreams.
5. Static typing; errors as `file:line:col` with the source line — never panic on bad input.
6. Parallel code must be race-free by construction.
7. Every language feature ships with an example in `examples/` and a test in `tests/`.
8. `cargo test` and `cargo clippy --all-targets` must be clean before every commit.

## Workflow

```bash
cargo build
cargo test
cargo clippy --all-targets
./target/debug/c2c fmt --check examples src/stdlib tests/regression bench
```

Unit tests live next to each module (`src/*/tests.rs`, `src/sema/tests/`); end-to-end tests
are in `tests/*.rs`, with expected example outputs in `tests/expected/`. See
[docs/testing.md](docs/testing.md) for the regression, fuzz, cross-platform and
benchmark suites.

* **Fixed a bug?** Add a `tests/regression/<name>.c2` file reproducing it.
* **Changed the standard library?** Document functions with `///` comments and run
  `python3 scripts/gen_stdlib_docs.py`.
* **New keyword or builtin?** Add it to both editor grammars in `editors/` (a test checks).

Please open an issue to discuss larger changes (new syntax, new backends) before sending a
pull request.
