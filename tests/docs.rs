//! Every ```c2 code block in README.md and docs/*.md must compile (they are complete
//! programs), so the documentation cannot drift from the language.

mod common;
use common::*;

fn blocks(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur: Option<String> = None;
    for line in text.lines() {
        match (&mut cur, line.trim_start()) {
            (None, "```c2") => cur = Some(String::new()),
            (Some(b), "```") => {
                out.push(std::mem::take(b));
                cur = None;
            }
            (Some(b), _) => {
                b.push_str(line);
                b.push('\n');
            }
            _ => {}
        }
    }
    out
}

#[test]
fn documentation_examples_compile() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = vec![root.join("README.md")];
    files.extend(std::fs::read_dir(root.join("docs")).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "md")));
    files.sort();
    let mut count = 0;
    let mut failures = Vec::new();
    for file in &files {
        let name = file.file_name().unwrap().to_string_lossy().to_string();
        for (i, block) in blocks(&std::fs::read_to_string(file).unwrap()).into_iter().enumerate() {
            count += 1;
            let path = scratch(&format!("docs/{name}-{i}.c2"), &block);
            let out = c2c(&["emit", path.to_str().unwrap()]);
            let expect_error = block.contains("print(a[0], b[0]);");
            if out.status.success() == expect_error {
                failures.push(format!("{name} block {i}:\n{block}\n{}", stderr(&out)));
            }
        }
    }
    assert!(count >= 10, "only {count} code blocks found");
    assert!(failures.is_empty(), "{}", failures.join("\n---\n"));
}

#[test]
fn every_stdlib_function_is_documented() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let page = std::fs::read_to_string(root.join("docs/stdlib.md")).unwrap();
    for (module, src) in c2c::stdlib::MODULES {
        let lines: Vec<&str> = src.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            let Some(rest) = line.strip_prefix("fn ") else { continue };
            let name = rest.split('(').next().unwrap();
            assert!(i > 0 && lines[i - 1].starts_with("///"), "std/{module}: `{name}` has no /// doc comment");
            assert!(page.contains(&format!("`fn {name}(")), "docs/stdlib.md lacks `{name}`: run scripts/gen_stdlib_docs.py");
        }
    }
}

#[test]
fn editor_grammars_know_every_keyword_and_builtin() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let textmate = std::fs::read_to_string(root.join("editors/vscode/syntaxes/c2.tmLanguage.json")).unwrap();
    let vim = std::fs::read_to_string(root.join("editors/vim/syntax/c2.vim")).unwrap();
    let words = c2c::token::KEYWORDS.iter().map(|(w, _)| *w).chain(c2c::sema::builtin_names());
    for word in words {
        assert!(textmate.contains(&format!("|{word}|")) || textmate.contains(&format!("({word}|")) || textmate.contains(&format!("|{word})")), "TextMate grammar lacks `{word}`");
        assert!(vim.split_whitespace().any(|w| w == word), "Vim syntax lacks `{word}`");
    }
}
