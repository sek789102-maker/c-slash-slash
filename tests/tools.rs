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
    let out = c2c(&["fmt", "--check", &format!("{root}/examples"), &format!("{root}/src/stdlib")]);
    assert!(out.status.success(), "run `c2c fmt examples`:\n{}", stdout(&out));
}

fn c2c_in(dir: &std::path::Path, args: &[&str]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_c2c")).args(args).current_dir(dir).output().unwrap()
}

fn git(dir: &std::path::Path, args: &[&str]) {
    let ok = std::process::Command::new("git")
        .args(["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "init.defaultBranch=main"])
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(ok.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&ok.stderr));
}

#[test]
fn packages_with_path_and_git_dependencies() {
    let base = scratch("pkg/.keep", "").parent().unwrap().to_path_buf();
    // A library package published as a local git repository, with a v1 tag.
    let nn = base.join("nn-src");
    assert!(c2c_in(&base, &["new", "nn-src", "--lib"]).status.success());
    std::fs::write(nn.join("src/lib.c2"), "fn nn_version() -> i64 { return 1; }\n").unwrap();
    std::fs::write(nn.join("src/act.c2"), "fn leaky(x: f64) -> f64 { if x > 0.0 { return x; } return 0.1 * x; }\n").unwrap();
    git(&nn, &["init", "-q"]);
    git(&nn, &["add", "-A"]);
    git(&nn, &["commit", "-qm", "v1"]);
    git(&nn, &["tag", "v1"]);
    std::fs::write(nn.join("src/lib.c2"), "fn nn_version() -> i64 { return 2; }\n").unwrap();
    git(&nn, &["commit", "-qam", "v2"]);
    // A path dependency.
    assert!(c2c_in(&base, &["new", "geom", "--lib"]).status.success());
    // The application.
    let app = base.join("app");
    assert!(c2c_in(&base, &["new", "app"]).status.success());
    let url = nn.display().to_string();
    std::fs::write(
        app.join("c2.toml"),
        // A literal string: Windows paths hold backslashes.
        format!("[package]\nname = \"app\"\n[dependencies]\ngeom = {{ path = \"../geom\" }}\nnn = {{ git = '{url}', rev = \"v1\" }}\n"),
    )
    .unwrap();
    std::fs::write(
        app.join("src/main.c2"),
        "import \"geom\";\nimport \"nn\";\nimport \"nn/act.c2\";\nimport \"std/math.c2\";\nprint(add(2, 3), nn_version(), leaky(-2.0), gcd(12, 18));\n",
    )
    .unwrap();
    let run = c2c_in(&app, &["run"]);
    assert_eq!(stdout(&run), "5 1 -0.2 6\n", "{}", stderr(&run));
    let lock = std::fs::read_to_string(app.join("c2.lock")).unwrap();
    assert!(lock.contains("[git.nn]") && lock.contains("commit = \""), "{lock}");
    // `update` without a rev pin follows the default branch: version 2.
    let toml = std::fs::read_to_string(app.join("c2.toml")).unwrap().replace(", rev = \"v1\"", "");
    std::fs::write(app.join("c2.toml"), toml).unwrap();
    assert!(c2c_in(&app, &["update"]).status.success());
    let build = c2c_in(&app, &["build"]);
    assert!(build.status.success(), "{}", stderr(&build));
    let exe = app.join("target").join(format!("app{}", std::env::consts::EXE_SUFFIX));
    let out = std::process::Command::new(exe).output().unwrap();
    assert_eq!(stdout(&out), "5 2 -0.2 6\n");
}

#[test]
fn new_project_runs_and_missing_deps_are_explained() {
    let base = scratch("pkg2/.keep", "").parent().unwrap().to_path_buf();
    assert!(c2c_in(&base, &["new", "hello"]).status.success());
    let hello = base.join("hello");
    assert_eq!(stdout(&c2c_in(&hello, &["run"])), "Hello from C//! | gcd(84, 36) = 12\n");
    assert!(!c2c_in(&base, &["new", "hello"]).status.success());
    std::fs::write(hello.join("c2.toml"), "[package]\nname = \"hello\"\n[dependencies]\nfoo = { path = \"../missing\" }\n").unwrap();
    std::fs::write(hello.join("src/main.c2"), "import \"foo\";\n").unwrap();
    let out = c2c_in(&hello, &["run"]);
    assert!(stderr(&out).contains("dependency `foo`: no c2.toml"), "{}", stderr(&out));
}

#[test]
fn cross_language_benchmark_program_compiles() {
    let root = env!("CARGO_MANIFEST_DIR");
    let out = c2c(&["emit", &format!("{root}/bench/bench.c2")]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(c2c(&["fmt", "--check", &format!("{root}/bench")]).status.code(), Some(0));
}

#[test]
fn check_type_checks_without_building_and_fmt_reads_stdin() {
    let bad = scratch("check/bad.c2", "let count = 1;\nprint(cout);\n");
    let out = c2c(&["check", bad.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(1));
    assert!(stderr(&out).contains("did you mean `count`?"), "{}", stderr(&out));
    let root = env!("CARGO_MANIFEST_DIR");
    assert!(c2c(&["check", &format!("{root}/examples/transformer_hw_control.c2")]).status.success());

    use std::io::Write;
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_c2c"))
        .args(["fmt", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"let x=1+2 ;").unwrap();
    let out = child.wait_with_output().unwrap();
    assert_eq!(stdout(&out), "let x = 1 + 2;\n");
}

#[cfg(unix)]
#[test]
fn run_reports_crashes_instead_of_failing_silently() {
    let out = run_source("crash/abort.c2", "extern \"C\" fn abort();\nabort();\n");
    assert_eq!(out.status.code(), Some(134));
    assert!(stderr(&out).contains("crashed with signal 6: SIGABRT"), "{}", stderr(&out));
}
