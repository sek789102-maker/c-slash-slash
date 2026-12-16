//! End-to-end tests of the developer tools: `c2c fmt`, packages and the standard library.

mod common;
use common::*;

#[test]
fn fmt_check_reports_then_fixes_in_place() {
    let path = scratch("fmt/messy.c2", "fn f(x:i64)->i64{\nreturn x*2;}\nprint(f( 21 ));\n");
    let p = path.to_str().unwrap();
    let check = c2c(&["fmt", "--check", p]);
    assert_eq!(check.status.code(), Some(1));
    assert!(stdout(&check).contains("would reformat"), "{}", stdout(&check));
    assert!(c2c(&["fmt", p]).status.success());
    let text = std::fs::read_to_string(&path).unwrap();
    assert_eq!(text, "fn f(x: i64) -> i64 {\n    return x * 2;\n}\nprint(f(21));\n");
    assert_eq!(c2c(&["fmt", "--check", p]).status.code(), Some(0));
    let run = c2c(&["run", p]);
    assert_eq!(stdout(&run), "42\n");
}

#[test]
fn repository_examples_are_formatted() {
    let root = env!("CARGO_MANIFEST_DIR");
    let out = c2c(&["fmt", "--check", &format!("{root}/examples")]);
    assert!(out.status.success(), "run `c2c fmt examples`:\n{}", stdout(&out));
}
