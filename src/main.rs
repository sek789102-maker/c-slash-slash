//! `c2c` — the C// (C-Slash-Slash) compiler command-line interface.

use c2c::driver::{self, BuildOptions};
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{exit, Command};

const USAGE: &str = "\
c2c — the C// (C-Slash-Slash) compiler

USAGE:
    c2c build <file.c2> [-o <output>] [options]   Compile to a native executable
    c2c run   <file.c2> [options]                 Compile and run immediately
    c2c emit  <file.c2> [options]                 Print the generated C++20 (or CUDA) code
    c2c fmt   [--check] <files or dirs...>        Format .c2 files in place (--check: only report)

OPTIONS:
    -o <path>          Output executable (default: input name without extension)
    --debug            Bounds-check every tensor index (reports .c2 lines), -O1 -g
    --openmp           Run `parallel for` with OpenMP instead of the built-in thread pool
    --target cuda      Emit CUDA C++ (`@kernel` → __global__) and build with nvcc
    --ir               (emit) Print the fused kernel plan of every tensor expression
    --no-line          (emit) Omit #line directives
    -l <lib>           Link a library (for extern \"C\" functions)
    --cxx <compiler>   Use a specific C++ compiler (default: $CXX, clang++, g++)
    --portable         Do not tune for the host CPU (omit -march=native)
    --keep-cpp         Keep the generated .cpp next to the executable
    -h, --help         Show this help
    -V, --version      Show the compiler version
";

struct Cli {
    command: String,
    input: PathBuf,
    output: Option<PathBuf>,
    ir: bool,
    opts: BuildOptions,
}

fn parse_args(args: &[String]) -> Result<Cli, String> {
    let mut iter = args.iter();
    let command = iter.next().ok_or("missing command")?.clone();
    let (mut input, mut output, mut ir) = (None, None, false);
    let mut opts = BuildOptions::default();
    opts.codegen.line_directives = true;
    while let Some(arg) = iter.next() {
        let mut value = |what: &str| iter.next().cloned().ok_or(format!("`{arg}` needs {what}"));
        match arg.as_str() {
            "-o" => output = Some(PathBuf::from(value("a path")?)),
            "--cxx" => opts.cxx = Some(value("a compiler")?),
            "-l" => opts.libs.push(value("a library name")?),
            "--target" => match value("a target")?.as_str() {
                "cuda" => opts.codegen.cuda = true,
                "cpu" => opts.codegen.cuda = false,
                t => return Err(format!("unknown target `{t}` (expected `cpu` or `cuda`)")),
            },
            "--debug" => opts.codegen.debug = true,
            "--openmp" => opts.openmp = true,
            "--ir" => ir = true,
            "--no-line" => opts.codegen.line_directives = false,
            "--portable" => opts.portable = true,
            "--keep-cpp" => opts.keep_cpp = true,
            lib if lib.starts_with("-l") && lib.len() > 2 => opts.libs.push(lib[2..].to_string()),
            flag if flag.starts_with('-') => return Err(format!("unknown option `{flag}`")),
            path if input.is_none() => input = Some(PathBuf::from(path)),
            extra => return Err(format!("unexpected argument `{extra}`")),
        }
    }
    let input = input.ok_or("missing input file")?;
    if input.extension().and_then(|e| e.to_str()) != Some("c2") {
        return Err(format!("`{}` is not a .c2 file", input.display()));
    }
    Ok(Cli { command, input, output, ir, opts })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let color = std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none();
    c2c::diagnostics::set_color(color);
    match args.first().map(String::as_str) {
        None | Some("-h") | Some("--help") | Some("help") => {
            print!("{USAGE}");
            return;
        }
        Some("-V") | Some("--version") => {
            println!("c2c {}", env!("CARGO_PKG_VERSION"));
            return;
        }
        Some("fmt") => exit(cmd_fmt(&args[1..])),
        _ => {}
    }
    let cli = parse_args(&args).unwrap_or_else(|e| {
        eprintln!("error: {e}\n\n{USAGE}");
        exit(2);
    });
    let code = match cli.command.as_str() {
        "build" => cmd_build(&cli),
        "run" => cmd_run(&cli),
        "emit" => cmd_emit(&cli),
        other => {
            eprintln!("error: unknown command `{other}`\n\n{USAGE}");
            2
        }
    };
    exit(code);
}

fn report(msg: &str) -> i32 {
    eprint!("{msg}");
    if !msg.ends_with('\n') {
        eprintln!();
    }
    1
}

fn cmd_build(cli: &Cli) -> i32 {
    let output = cli.output.clone().unwrap_or_else(|| cli.input.with_extension(""));
    match driver::build_file(&cli.input, &output, &cli.opts) {
        Ok(backend) => {
            println!("c2c: built {} (parallel backend: {backend})", output.display());
            0
        }
        Err(e) => report(&e),
    }
}

fn cmd_run(cli: &Cli) -> i32 {
    let exe = cli.output.clone().unwrap_or_else(|| driver::temp_path(&cli.input, "bin"));
    if let Err(e) = driver::build_file(&cli.input, &exe, &cli.opts) {
        return report(&e);
    }
    let status = Command::new(absolute(&exe)).status();
    if cli.output.is_none() {
        let _ = std::fs::remove_file(&exe);
    }
    match status {
        Ok(s) => s.code().unwrap_or(1),
        Err(e) => report(&format!("error: cannot execute `{}`: {e}", exe.display())),
    }
}

fn cmd_emit(cli: &Cli) -> i32 {
    let result = if cli.ir {
        driver::describe_ir(&cli.input)
    } else {
        driver::compile_to_cpp(&cli.input, &cli.opts.codegen)
    };
    match result {
        Ok(text) => {
            print!("{text}");
            0
        }
        Err(e) => report(&e),
    }
}

fn absolute(p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir().map(|d| d.join(p)).unwrap_or_else(|_| p.to_path_buf())
    }
}

/// `c2c fmt [--check] paths...`: formats files in place; directories are walked for `.c2`.
fn cmd_fmt(args: &[String]) -> i32 {
    let check = args.iter().any(|a| a == "--check");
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
