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
```

Unit tests live next to each module (`src/*/tests.rs`, `src/sema/tests/`); end-to-end tests
are in `tests/*.rs`, with expected example outputs in `tests/expected/`.

Please open an issue to discuss larger changes (new syntax, new backends) before sending a
pull request.
