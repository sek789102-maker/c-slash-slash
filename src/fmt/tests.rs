use super::format_source;
use crate::lexer::tokenize_raw;

fn fmt(s: &str) -> String {
    format_source(s).unwrap()
}

#[test]
fn spacing_and_indentation() {
    let src = "fn f(a:&mut Vec2,n:i64)->i64{\nif n<2{return -n;}\nvar t:tensor<f32,[?,?]> =zeros(n,n);\n  return a.x*2+t[0,0..2]+t[1,..][0]+w[..,1,..,..2];\n}\n";
    let want = "fn f(a: &mut Vec2, n: i64) -> i64 {\n    if n < 2 { return -n; }\n    var t: tensor<f32, [?, ?]> = zeros(n, n);\n    return a.x * 2 + t[0, 0..2] + t[1, ..][0] + w[.., 1, .., ..2];\n}\n";
    assert_eq!(fmt(src), want);
    assert_eq!(fmt("var v: vec<f32>= x;"), "var v: vec<f32>= x;\n");
}

#[test]
fn comments_blank_lines_and_splitting() {
    let src = "// head\n\n\n\nfn g() {\n\n    let x = 1; let y = 2;   // aligned\n    /* block */\n\n}\n@kernel fn k(v: device<f32>) { v[0] = x[:, 1]; }\n";
    let want = "// head\n\nfn g() {\n    let x = 1;\n    let y = 2;   // aligned\n    /* block */\n}\n@kernel fn k(v: device<f32>) { v[0] = x[:, 1]; }\n";
    assert_eq!(fmt(src), want);
}

#[test]
fn literals_continuations_and_generics() {
    let src = "let p = P{x:1,y:-2};\nlet q = foo(1,\n2) - p.x;\nlet z = a\n+ b;\nvar h: vec<atomic<i64>>;\n";
    let want = "let p = P { x: 1, y: -2 };\nlet q = foo(1,\n    2) - p.x;\nlet z = a\n    + b;\nvar h: vec<atomic<i64>>;\n";
    assert_eq!(fmt(src), want);
}

#[test]
fn idempotent_and_token_preserving_on_examples() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files: Vec<_> = ["examples", "examples/lib"]
        .iter()
        .flat_map(|d| std::fs::read_dir(dir.join(d)).unwrap())
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "c2"))
        .collect();
    files.sort();
    assert!(files.len() >= 5);
    for path in files {
        let src = std::fs::read_to_string(&path).unwrap();
        let once = fmt(&src);
        assert_eq!(fmt(&once), once, "not idempotent: {}", path.display());
        let kinds = |s: &str| tokenize_raw(s).unwrap().into_iter().map(|t| t.token.kind).collect::<Vec<_>>();
        assert_eq!(kinds(&src), kinds(&once), "token stream changed: {}", path.display());
    }
}

#[test]
fn never_glues_tokens_into_new_ones() {
    // Found by tests/fuzz.rs: `- >` must not become `->`, nor `2 . 0` become `2.0`.
    for src in ["let a = b - > c;", "let x = 2 . 0;", "let y = a . . b;", "x = = y;", "a < < b;"] {
        let kinds = |s: &str| tokenize_raw(s).unwrap().into_iter().map(|t| t.token.kind).collect::<Vec<_>>();
        assert_eq!(kinds(src), kinds(&fmt(src)), "{src:?} became {:?}", fmt(src));
    }
}
