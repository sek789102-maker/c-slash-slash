//! Feature tests: every `tests/features/*.c2` lists its exact stdout in `// expect:`
//! header lines (or `// expect-error:` texts). Each program is compiled (`c2c run`)
//! and interpreted (`c2c interp`); both must produce exactly the expected output.
//! A `// flags:` line passes extra options (e.g. `--nan-check`) to both.

mod common;
use common::*;

#[test]
fn feature_programs() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/features");
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    files.retain(|p| p.extension().is_some_and(|e| e == "c2"));
    files.sort();
    let only = std::env::var("C2_FEATURE").unwrap_or_default();
    let mut failures = Vec::new();
    for file in files.iter().filter(|f| f.to_string_lossy().contains(&only)) {
        let src = std::fs::read_to_string(file).unwrap();
        let header = |tag: &str| -> Vec<String> {
            src.lines().filter_map(|l| l.strip_prefix(tag)).map(|l| l.trim().to_string()).collect()
        };
        let (want_out, want_err) = (header("// expect:"), header("// expect-error:"));
        let name = file.file_name().unwrap().to_string_lossy().to_string();
        let flags: Vec<String> = header("// flags:").iter().flat_map(|l| l.split_whitespace().map(str::to_string).collect::<Vec<_>>()).collect();
        for mode in ["run", "interp"] {
            let mut args = vec![mode, file.to_str().unwrap()];
            args.extend(flags.iter().map(String::as_str));
            let out = c2c(&args);
            if want_err.is_empty() {
                let got: Vec<String> = stdout(&out).lines().map(str::to_string).collect();
                if !out.status.success() || got != want_out {
                    failures.push(format!("{name} ({mode}): expected {want_out:?}\n  got {got:?}\n  stderr: {}", stderr(&out)));
                }
            } else {
                let err = stderr(&out);
                let missing: Vec<_> = want_err.iter().filter(|w| !err.contains(w.as_str())).collect();
                if out.status.success() || !missing.is_empty() {
                    failures.push(format!("{name} ({mode}): error lacks {missing:?}; stderr:\n{err}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}
