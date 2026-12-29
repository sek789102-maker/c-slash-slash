//! `--profile`: compiled programs report functions and tensor statements (and write a
//! Chrome trace with `C2_TRACE`), the interpreter reports functions; the program's own
//! output does not change.

mod common;
use common::*;

const SRC: &str = r#"fn layer(x: &tensor<f32, [?, ?]>, w: &tensor<f32, [?, ?]>) -> tensor<f32, [?, ?]> {
    return relu(x @ w);
}

fn twice(x: &tensor<f32, [?, ?]>, w: &tensor<f32, [?, ?]>) -> f32 {
    let a = layer(x, w);
    return sum(layer(a, w));
}

let x: tensor<f32, [?, ?]> = full(0.5, 64, 64);
let w: tensor<f32, [?, ?]> = full(0.01, 64, 64);
var s: f32 = 0.0;
for i in 0..5 {
    s += twice(x, w);
}
print(s);
"#;

#[test]
fn compiled_profile_and_trace() {
    let f = scratch("prof.c2", SRC);
    let trace = f.with_extension("json");
    let path = f.to_str().unwrap();
    let plain = ok(&c2c(&["run", path]));
    let out = c2c_env(&["run", "--profile", path], &[("C2_TRACE", trace.to_str().unwrap())]);
    assert_eq!(ok(&out), plain);
    let report = stderr(&out);
    for want in ["c2 profile", "self ms", "layer (", "twice (", "prof.c2:2 (tensor)", "main"] {
        assert!(report.contains(want), "missing `{want}` in\n{report}");
    }
    let calls = report.lines().find(|l| l.contains("layer (")).unwrap();
    assert!(calls.split_whitespace().nth(3) == Some("10"), "{calls}");
    let json = std::fs::read_to_string(&trace).unwrap();
    assert!(json.starts_with("{\"traceEvents\":[") && json.contains("\"ph\":\"X\"") && json.trim_end().ends_with("]}"), "{json}");
}

#[test]
fn interpreter_profile() {
    let f = scratch("prof_interp.c2", SRC);
    let path = f.to_str().unwrap();
    let out = c2c(&["interp", "--profile", path]);
    assert_eq!(ok(&out), ok(&c2c(&["interp", path])));
    let report = stderr(&out);
    let calls = report.lines().find(|l| l.contains("layer (")).unwrap_or_else(|| panic!("{report}"));
    assert!(calls.split_whitespace().nth(3) == Some("10") && report.contains("main"), "{report}");
}
