//! The interpreter (`c2c interp`, the Android app): example programs and the regression
//! corpus must print exactly what the compiled programs print; runtime errors are
//! reported with their source location.

mod common;
use c2c::interp::{run_source, Options, Outcome};
use common::*;

fn run(src: &str) -> Outcome {
    run_source("test.c2", src, &Options::default())
}

fn expected(name: &str) -> String {
    std::fs::read_to_string(format!("{}/tests/expected/{name}.out", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

#[test]
fn examples_match_compiled_output() {
    // train_toolkit, transformer_lm, transformer_moe, vision_graph and mamba_diffusion
    // are checked the same way by hand with a release build: a debug-built interpreter
    // needs minutes for their training loops (their parts run in tests/features/*.c2).
    for name in ["hello", "god_mode", "lang_tour", "tensor_ops", "stdlib_tour", "gpu_saxpy", "autodiff", "finetune_align"] {
        let out = c2c(&["interp", &example(&format!("{name}.c2"))]);
        assert!(out.status.success(), "{name}: {}", stderr(&out));
        assert_eq!(stdout(&out), expected(name), "{name}");
    }
}

#[test]
fn regression_corpus_matches() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/regression");
    let mut checked = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let src = std::fs::read_to_string(&path).unwrap();
        let want: Vec<&str> = src.lines().filter_map(|l| l.strip_prefix("// expect:")).map(str::trim).collect();
        if want.is_empty() {
            continue; // expect-error cases are compile errors, covered by tests/regression.rs
        }
        let out = c2c(&["interp", path.to_str().unwrap()]);
        let got = stdout(&out);
        assert_eq!(got.lines().collect::<Vec<_>>(), want, "{}: {}", path.display(), stderr(&out));
        checked += 1;
    }
    assert!(checked >= 8);
}

#[test]
fn scalar_semantics() {
    let o = run(r#"
        var a: u8 = 200;
        a += 100;
        let b: i32 = 2147483647;
        let c: f32 = 0.1;
        let d: u64 = 0 as u64 - 1 as u64;
        print(a, b + 1, c, c as f64, d, -7 / 2, -7 % 2, 7.5 % 2.0, 1e-9, 1e20, 0x10 >> 2);
    "#);
    assert_eq!(o.error, None);
    assert_eq!(o.stdout, "44 -2147483648 0.1 0.10000000149011612 18446744073709551615 -3 -1 1.5 1e-09 1e+20 4\n");
}

#[test]
fn structs_references_pointers_and_views() {
    let o = run(r#"
        struct P { x: i64, y: i64 }
        fn bump(p: &mut P, v: &mut tensor<f32, [4]>) { p.x += 1; v[0] = 9.0; }
        var p = P { x: 1 };
        var t: tensor<f32, [4]> = [1, 2, 3, 4];
        var copy = t;
        bump(p, t);
        let q = &p.y;
        *q = 5;
        let row = t[1..3];
        print(p.x, p.y, t[0], copy[0], row[0], shape(row, 0));
    "#);
    assert_eq!(o.error, None);
    assert_eq!(o.stdout, "2 5 9.0 1.0 2.0 2\n");
}

#[test]
fn runtime_errors_have_locations() {
    let o = run("let z = 0;\nprint(1);\nprint(10 / z);\n");
    assert_eq!(o.stdout, "1\n");
    assert_eq!(o.exit_code, 101);
    let e = o.error.unwrap();
    assert!(e.contains("test.c2:3:") && e.contains("integer division by zero"), "{e}");

    let o = run("var t: tensor<f32, [3]>;\nlet i = 3;\nt[i] = 1.0;\n");
    assert!(o.error.unwrap().contains("index 3 is out of bounds for size 3"));

    let o = run("fn f(n: i64) -> i64 { return f(n + 1); }\nprint(f(0));\n");
    assert!(o.error.unwrap().contains("stack overflow"));

    let o = run("let p = 0x4000_0000 as *volatile u32;\nprint(*p);\n");
    assert!(o.error.unwrap().contains("mmio_sim"));
}

#[test]
fn compile_errors_are_rendered() {
    let o = run("let x = 1;\nprint(y);\n");
    assert_eq!(o.exit_code, 1);
    assert!(o.error.unwrap().contains("undeclared variable `y`"));
}

#[test]
fn exit_cancel_and_output_limit() {
    let o = run("print(1);\nexit(3);\nprint(2);\n");
    assert_eq!((o.stdout.as_str(), o.exit_code, o.error), ("1\n", 3, None));

    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let opts = Options { cancel: Some(cancel), ..Options::default() };
    let o = run_source("loop.c2", "while true { }\n", &opts);
    assert!(o.error.unwrap().contains("stopped"));

    let opts = Options { max_output: 100, ..Options::default() };
    let o = run_source("spam.c2", "while true { print(\"spam\"); }\n", &opts);
    assert!(o.error.unwrap().contains("output limit"));
}

#[test]
fn in_memory_imports() {
    let files = vec![("lib/sq.c2".to_string(), "fn sq(x: i64) -> i64 { return x * x; }\n".to_string())];
    let opts = Options { files, ..Options::default() };
    let src = "import \"lib/sq.c2\";\nimport \"std/math.c2\";\nprint(sq(7), clamp(5.0, 0.0, 1.0));\n";
    let o = run_source("main.c2", src, &opts);
    assert_eq!((o.stdout.as_str(), o.error), ("49 1.0\n", None));
    let o = run_source("main.c2", "import \"nope.c2\";\n", &opts);
    assert!(o.error.unwrap().contains("cannot find `nope.c2`"));
}

#[test]
fn extern_functions_outside_the_builtin_set_are_reported() {
    let o = run("extern \"C\" fn getpid() -> i32;\nprint(getpid());\n");
    assert!(o.error.unwrap().contains("not available in the interpreter"));
}
