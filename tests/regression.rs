//! Regression tests: every `tests/regression/*.c2` states its expected result in header
//! comments, and is compiled and run here.
//!
//! * `// expect: <line>` — the exact stdout lines, in order (the program must succeed);
//! * `// expect-error: <text>` — compilation must fail with each text in the message.
//!
//! Add a file here for every fixed bug.

mod common;
use common::*;

#[test]
fn regression_suite() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/regression");
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    files.retain(|p| p.extension().is_some_and(|e| e == "c2"));
    files.sort();
    assert!(files.len() >= 10, "regression corpus missing");
    let mut failures = Vec::new();
    for file in &files {
        let src = std::fs::read_to_string(file).unwrap();
        let header = |tag: &str| -> Vec<String> {
            src.lines().filter_map(|l| l.strip_prefix(tag)).map(|l| l.trim().to_string()).collect()
        };
        let (want_out, want_err) = (header("// expect:"), header("// expect-error:"));
        assert!(want_out.is_empty() != want_err.is_empty(), "{}: needs expect or expect-error lines", file.display());
        let out = c2c(&["run", file.to_str().unwrap()]);
        let name = file.file_name().unwrap().to_string_lossy();
        if want_err.is_empty() {
            let got: Vec<String> = stdout(&out).lines().map(str::to_string).collect();
            if !out.status.success() || got != want_out {
                failures.push(format!("{name}: expected {want_out:?}\n  got {got:?}\n  stderr: {}", stderr(&out)));
            }
        } else {
            let err = stderr(&out);
            let missing: Vec<_> = want_err.iter().filter(|w| !err.contains(w.as_str())).collect();
            if out.status.success() || !missing.is_empty() {
                failures.push(format!("{name}: error lacks {missing:?}; stderr:\n{err}"));
            }
        }
    }
    assert!(failures.is_empty(), "{} regression(s):\n{}", failures.len(), failures.join("\n"));
}
