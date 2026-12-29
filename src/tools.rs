//! `c2c` developer-tool commands: `fmt`, `new`, `fetch`, `update` and package builds.

use crate::report;
use c2c::driver::BuildOptions;
use c2c::pkg::{self, Manifest, Source};
use std::path::{Path, PathBuf};

/// `c2c fmt [--check] paths...`: formats files in place; directories are walked for `.c2`.
pub fn cmd_fmt(args: &[String]) -> i32 {
    let check = args.iter().any(|a| a == "--check");
    if args.iter().any(|a| a == "-") {
        return fmt_stdin();
    }
    let mut files = Vec::new();
    for a in args.iter().filter(|a| *a != "--check") {
        if a.starts_with('-') {
            return report(&format!("error: unknown fmt option `{a}`"));
        }
        collect_c2(Path::new(a), &mut files);
    }
    if files.is_empty() {
        return report("error: `c2c fmt` needs .c2 files or directories");
    }
    let mut unformatted = 0;
    for file in &files {
        let src = match std::fs::read_to_string(file) {
            Ok(s) => s,
            Err(e) => return report(&format!("error: cannot read `{}`: {e}", file.display())),
        };
        let out = match c2c::fmt::format_source(&src) {
            Ok(o) => o,
            Err(e) => {
                let mut sources = c2c::source::SourceMap::default();
                sources.add(file.display().to_string(), src);
                return report(&e.render(&sources));
            }
        };
        if out == src {
            continue;
        }
        unformatted += 1;
        if check {
            println!("would reformat {}", file.display());
        } else if let Err(e) = std::fs::write(file, out) {
            return report(&format!("error: cannot write `{}`: {e}", file.display()));
        } else {
            println!("formatted {}", file.display());
        }
    }
    i32::from(check && unformatted > 0)
}

fn collect_c2(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_dir() {
        let mut entries: Vec<_> = std::fs::read_dir(path).into_iter().flatten().flatten().map(|e| e.path()).collect();
        entries.sort();
        for e in entries {
            let hidden = e.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.') || n == "target");
            if !hidden {
                collect_c2(&e, out);
            }
        }
    } else if path.extension().is_some_and(|e| e == "c2") || !path.exists() {
        out.push(path.to_path_buf());
    }
}

/// `c2c new <dir> [--lib]`.
pub fn cmd_new(args: &[String]) -> i32 {
    let lib = args.iter().any(|a| a == "--lib");
    let Some(dir) = args.iter().find(|a| !a.starts_with('-')) else {
        return report("error: usage: c2c new <dir> [--lib]");
    };
    match pkg::new_project(Path::new(dir), lib) {
        Ok(()) => {
            println!("created package `{dir}` — try: cd {dir} && c2c run");
            0
        }
        Err(e) => report(&e),
    }
}

fn current_root() -> Result<PathBuf, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("error: {e}"))?;
    pkg::find_root(&cwd).ok_or_else(|| format!("error: no {} found here or in any parent directory (create one with `c2c new`)", pkg::MANIFEST))
}

/// `c2c fetch` / `c2c update`.
pub fn cmd_fetch(update: bool) -> i32 {
    let result = current_root().and_then(|root| pkg::fetch(&root, update));
    match result {
        Ok(log) => {
            for line in &log {
                println!("{line}");
            }
            if log.is_empty() {
                println!("no git dependencies");
            }
            0
        }
        Err(e) => report(&e),
    }
}

/// `c2c build` / `c2c run` without a file: the package's entry point, its `[build]`
/// settings, and its git dependencies fetched if missing.
pub fn project_input(command: &str, output: &mut Option<PathBuf>, opts: &mut BuildOptions) -> Result<PathBuf, String> {
    let root = current_root().map_err(|e| format!("missing input file ({})", e.trim_start_matches("error: ")))?;
    let m = Manifest::load(&root)?;
    let missing = m.deps.iter().any(|d| matches!(d.source, Source::Git { .. }) && !m.dep_dir(d).join(pkg::MANIFEST).is_file());
    if missing {
        for line in pkg::fetch(&root, false)? {
            eprintln!("c2c: {line}");
        }
    }
    opts.libs.extend(m.libs.iter().cloned());
    opts.portable |= m.portable;
    if command == "build" && output.is_none() {
        let dir = root.join("target");
        std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create `{}`: {e}", dir.display()))?;
        *output = Some(dir.join(format!("{}{}", m.name, std::env::consts::EXE_SUFFIX)));
    }
    Ok(m.entry)
}

/// `c2c fmt -`: formats standard input to standard output (for editors).
fn fmt_stdin() -> i32 {
    use std::io::{Read, Write};
    let mut src = String::new();
    if let Err(e) = std::io::stdin().read_to_string(&mut src) {
        return report(&format!("error: cannot read standard input: {e}"));
    }
    match c2c::fmt::format_source(&src) {
        Ok(out) => {
            let _ = std::io::stdout().write_all(out.as_bytes());
            0
        }
        Err(e) => {
            let mut sources = c2c::source::SourceMap::default();
            sources.add("<stdin>".into(), src);
            report(&e.render(&sources))
        }
    }
}

/// `c2c check <file.c2>`: parse and type-check (with imports) without generating or
/// compiling C++ — fast feedback for editors and CI.
pub fn cmd_check(args: &[String]) -> i32 {
    let file = match args.iter().find(|a| !a.starts_with('-')) {
        Some(f) => PathBuf::from(f),
        None => match current_root().and_then(|r| Manifest::load(&r)) {
            Ok(m) => m.entry,
            Err(e) => return report(&format!("error: usage: c2c check <file.c2> ({})", e.trim_start_matches("error: "))),
        },
    };
    let checked = c2c::driver::load(&file)
        .and_then(|(mut program, mut sources)| c2c::ad::analyze(&mut program, &mut sources).map_err(|e| e.render(&sources)));
    match checked {
        Ok(_) => 0,
        Err(e) => report(&e),
    }
}

/// `c2c interp <file.c2>`: runs a program with the built-in interpreter (no C++
/// compiler needed; slower than `c2c run`).
pub fn cmd_interp(all: &[String]) -> i32 {
    let split = all.iter().position(|a| a == "--").unwrap_or(all.len());
    let (args, prog_args) = (&all[..split], all.get(split + 1..).unwrap_or(&[]));
    let file = match args.iter().find(|a| !a.starts_with('-')) {
        Some(f) => PathBuf::from(f),
        None => match current_root().and_then(|r| Manifest::load(&r)) {
            Ok(m) => m.entry,
            Err(e) => return report(&format!("error: usage: c2c interp <file.c2> ({})", e.trim_start_matches("error: "))),
        },
    };
    let loaded = c2c::driver::load(&file).and_then(|(mut program, mut sources)| {
        c2c::ad::analyze(&mut program, &mut sources).map_err(|e| e.render(&sources))?;
        Ok((program, sources))
    });
    let (program, sources) = match loaded {
        Ok(p) => p,
        Err(e) => return report(&e),
    };
    let opts = c2c::interp::Options {
        nan_check: args.iter().any(|a| a == "--nan-check"),
        profile: args.iter().any(|a| a == "--profile"),
        args: prog_args.to_vec(),
        stream: true,
        ..Default::default()
    };
    let outcome = c2c::interp::run_program(&program, &sources, &opts);
    use std::io::Write;
    let _ = std::io::stdout().write_all(outcome.stdout.as_bytes());
    let _ = std::io::stdout().flush();
    if let Some(e) = &outcome.error {
        report(e);
    }
    if let Some(p) = &outcome.profile {
        eprint!("{p}");
    }
    outcome.exit_code
}
