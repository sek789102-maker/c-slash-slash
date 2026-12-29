//! `c2c build --lib` / `--python`: the exports of examples/python_ext.c2 called from C
//! through the generated header and from Python with numpy. The Python part needs a
//! `python3` with numpy (`C2_PYTHON` names another); it is skipped without one unless
//! `C2_REQUIRE_PYTHON=1`.

mod common;
use common::*;
use std::path::{Path, PathBuf};
use std::process::Command;

fn library(dir: &Path) -> PathBuf {
    let name = match std::env::consts::OS {
        "windows" => "python_ext.dll",
        "macos" => "libpython_ext.dylib",
        _ => "libpython_ext.so",
    };
    dir.join(name)
}

/// Builds the example as a library with bindings in a fresh folder.
fn build(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("c2c-bindings-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let lib = library(&dir);
    let out = ok(&c2c(&["build", "--python", &example("python_ext.c2"), "-o", lib.to_str().unwrap()]));
    assert!(out.contains("python_ext.h") && out.contains("python_ext.py"), "{out}");
    dir
}

const C_MAIN: &str = r#"#include <stdio.h>
#include "python_ext.h"

int main(void) {
    long long primes = 0;
    if (c2_count_primes(100, (int64_t*)&primes) != 0) return 1;
    /* a is 2 x 3 (rows 0 0 0 and 1 1 1); b is the transposed view of a 3 x 1 column */
    float a[6] = {0, 0, 0, 1, 1, 1}, b[3] = {1, 2, 3};
    int64_t an[2] = {2, 3}, as[2] = {3, 1}, bn[2] = {1, 3}, bs[2] = {1, 1}, n[2];
    void* box;
    float* d;
    if (c2_sqdist(a, an, as, b, bn, bs, &box, &d, n) != 0) return 1;
    printf("%lld %lld %lld %g %g\n", primes, (long long)n[0], (long long)n[1], d[0], d[1]);
    c2_release(box);
    /* mlp with a 2 x 3 input and a 1 x 1 first layer: a shape error, reported */
    int64_t one[2] = {1, 1}, unit[2] = {1, 1};
    if (c2_mlp(a, an, as, b, one, unit, b, one, unit, b, one, unit, b, one, unit, &box, &d, n) == 0) return 1;
    printf("%s", c2_error());
    return 0;
}
"#;

#[test]
fn called_from_c_through_the_header() {
    if cfg!(windows) {
        return; // the header and library are the same; this test links with cc
    }
    let dir = build("c");
    std::fs::write(dir.join("main.c"), C_MAIN).unwrap();
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
    let exe = dir.join("main");
    let st = Command::new(&cc)
        .current_dir(&dir)
        .args(["main.c", "-o", exe.to_str().unwrap(), "-L.", "-lpython_ext", "-Wl,-rpath,."])
        .status()
        .unwrap();
    assert!(st.success());
    let out = Command::new(&exe).current_dir(&dir).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{text}");
    let mut lines = text.lines();
    assert_eq!(lines.next(), Some("25 2 1 14 5"));
    let err = lines.next().unwrap_or_default();
    assert!(err.contains("python_ext.c2:13: runtime error:"), "{err}");
}

const PY_MAIN: &str = r#"
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import python_ext as ext

rng = np.random.default_rng(1)
x = rng.standard_normal((6, 5), dtype=np.float32)
w1 = rng.standard_normal((5, 8), dtype=np.float32)
b1 = rng.standard_normal(8, dtype=np.float32)
w2 = rng.standard_normal((8, 3), dtype=np.float32)
b2 = rng.standard_normal(3, dtype=np.float32)
h = x @ w1 + b1
gelu = 0.5 * h * (1 + np.tanh(0.7978845608 * (h + 0.044715 * h ** 3)))
print("mlp", np.allclose(ext.mlp(x, w1, b1, w2, b2), gelu @ w2 + b2, atol=1e-4))
p = rng.standard_normal((4, 7), dtype=np.float32)
want = np.exp(p - p.max(1, keepdims=True))
want /= want.sum(1, keepdims=True)
ext.softmax_rows(p)
print("softmax", np.allclose(p, want, atol=1e-6))
q = np.zeros((3, 6), np.float32)
ext.softmax_rows(q[:, ::2])
print("strided in place", [round(float(v), 4) for v in q[1]])
a, b = rng.standard_normal((5, 4)).astype(np.float32), rng.standard_normal((3, 4)).astype(np.float32)
print("sqdist", np.allclose(ext.sqdist(a.T.copy().T, b[::-1]), ((a[:, None] - b[::-1][None]) ** 2).sum(-1), atol=1e-5))
print("primes", ext.count_primes(1000))
try:
    ext.mlp(x, w1.T, b1, w2, b2)
except RuntimeError as e:
    print("error", "python_ext.c2:13: runtime error:" in str(e))
try:
    ext.softmax_rows(p.astype(np.float64))
except TypeError:
    print("type check ok")
print("after error", ext.count_primes(10))
"#;

#[test]
fn called_from_python_with_numpy() {
    let python = std::env::var("C2_PYTHON").unwrap_or_else(|_| if cfg!(windows) { "python".into() } else { "python3".into() });
    let has_numpy = Command::new(&python).args(["-c", "import numpy"]).output().is_ok_and(|o| o.status.success());
    if !has_numpy {
        assert!(std::env::var("C2_REQUIRE_PYTHON").is_err(), "C2_REQUIRE_PYTHON is set but `{python}` cannot import numpy");
        eprintln!("skipping: `{python}` with numpy not found");
        return;
    }
    let dir = build("py");
    std::fs::write(dir.join("check.py"), PY_MAIN).unwrap();
    let out = Command::new(&python).arg(dir.join("check.py")).arg(&dir).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{text}\n{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(text.replace("\r\n", "\n"), "mlp True\nsoftmax True\nstrided in place [0.3333, 0.0, 0.3333, 0.0, 0.3333, 0.0]\nsqdist True\nprimes 168\nerror True\ntype check ok\nafter error 4\n");
}

#[test]
fn unsupported_exports_are_compile_errors() {
    let f = scratch("bad_export.c2", "struct P { x: f32 }\n\n@export fn f(p: P) -> f32 {\n    return p.x;\n}\n");
    let out = c2c(&["build", "--lib", f.to_str().unwrap()]);
    let err = stderr(&out);
    assert!(!out.status.success() && err.contains("bad_export.c2:3:14: error: exported functions take and return numbers"), "{err}");
}
