# Packages

A package is a directory with a `c2.toml` manifest:

```sh
c2c new app            # application: c2.toml + src/main.c2
c2c new geom --lib     # library: also src/lib.c2
cd app && c2c run      # builds src/main.c2 (no file argument inside a package)
```

## `c2.toml`

```toml
[package]
name = "app"               # letters, digits, `_`, `-`
version = "0.1.0"
entry = "src/main.c2"      # what `c2c build` / `c2c run` compile (default)
lib = "src/lib.c2"         # what `import "app"` loads in other packages (default)

[build]
libs = ["m"]               # extra -l libraries
portable = false           # true = never tune for the build machine (--portable)

[dependencies]
geom = { path = "../geom" }
nn = { git = "https://github.com/someone/c2-nn", rev = "v0.2.0" }   # rev, tag or branch
```

`c2c build` puts the executable in `target/<name>`.

Strings are `"basic"` (escapes `\n \t \" \\`) or `'literal'` (no escapes): write Windows
paths as `'C:\src\nn'` or with `/`.

## Imports

| Import | Loads |
|---|---|
| `import "std/math.c2";` | a standard library module (built into `c2c`) |
| `import "geom";` | the `lib` file of dependency `geom` |
| `import "geom/shapes.c2";` | a file next to `geom`'s `lib` file |
| `import "util/io.c2";` | a path relative to the importing file |

Each file is loaded once, however many times it is imported. Imported files contain only
declarations (`fn`, `struct`, `const`, `extern`).

## Git dependencies and `c2.lock`

`c2c fetch` clones git dependencies into `.c2/deps/<name>`, checks out the requested
revision and records the exact commit in `c2.lock`. `c2c build` / `c2c run` fetch
missing dependencies automatically. Later fetches check out the locked commit, so every
machine builds the same code. Commit `c2.lock`. `c2c update` ignores the lock, moves each
dependency to the newest commit of its `rev` (or the default branch) and rewrites the
lock.

Dependencies are resolved recursively (a dependency's own dependencies are fetched into
its `.c2/deps`). Git must be installed. Any URL `git clone` accepts works, including
local paths.
