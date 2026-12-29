use super::*;

#[test]
fn manifest_defaults_and_dependencies() {
    let root = Path::new("/proj");
    let m = Manifest::parse(
        root,
        "[package]\nname = \"app\"\n[build]\nlibs = [\"m\"]\n[dependencies]\ngeom = { path = \"../geom\" }\nnn = { git = \"https://x/nn\", tag = \"v1\" }\n",
    )
    .unwrap();
    assert_eq!((m.name.as_str(), m.version.as_str()), ("app", "0.1.0"));
    assert_eq!(m.entry, root.join("src/main.c2"));
    assert_eq!(m.libs, vec!["m"]);
    assert_eq!(m.deps[0], Dependency { name: "geom".into(), source: Source::Path(root.join("../geom")) });
    assert_eq!(m.deps[1].source, Source::Git { url: "https://x/nn".into(), rev: Some("v1".into()) });
    assert_eq!(m.dep_dir(&m.deps[1]), root.join(".c2/deps/nn"));
}

#[test]
fn manifest_errors_are_specific() {
    let bad = |t: &str| Manifest::parse(Path::new("."), t).unwrap_err();
    assert_eq!(bad("name = \"x\""), "missing [package] table");
    assert!(bad("[package]\nname = \"std\"").contains("invalid package name"));
    assert!(bad("[package]\nname = \"a\"\n[dependencies]\nb = { path = \"x\", git = \"y\" }").contains("exactly one"));
    assert!(bad("[package]\nname = \"a\"\n[build]\nlibs = \"m\"").contains("array"));
}

#[test]
fn std_imports_resolve_to_embedded_modules() {
    let from = Unit::File(PathBuf::from("/nowhere/main.c2"));
    let Unit::Std(name, text) = resolve_import(&from, "std/math.c2").unwrap() else { panic!() };
    assert_eq!(name, "math");
    assert!(text.contains("fn gcd"));
    assert!(resolve_import(&from, "std/nope.c2").unwrap_err().contains("std/random.c2"));
    assert_eq!(resolve_import(&from, "lib/a.c2").unwrap(), Unit::File(PathBuf::from("/nowhere/lib/a.c2")));
    let std_unit = Unit::Std("math", "");
    assert!(resolve_import(&std_unit, "x.c2").is_err());
}

#[test]
fn every_std_module_type_checks() {
    for (name, _) in crate::stdlib::MODULES {
        // Through the loader, so modules may import other `std/...` modules.
        let main = format!("import \"std/{name}.c2\";\nprint(1);\n");
        let (mut program, mut sources) = crate::driver::load_text("main.c2", &main, &[]).unwrap_or_else(|e| panic!("std/{name}.c2: {e}"));
        crate::ad::analyze(&mut program, &mut sources).unwrap_or_else(|e| panic!("std/{name}.c2: {}", e.message));
    }
}
