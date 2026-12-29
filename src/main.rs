//! `c2c` — the C// (C-Slash-Slash) compiler command-line interface.

mod tools;

use c2c::driver::{self, BuildOptions};
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{exit, Command};

const USAGE: &str = "\
c2c — the C// (C-Slash-Slash) compiler

USAGE:
    c2c build <file.c2> [-o <output>] [options]   Compile to a native executable
    c2c run   <file.c2> [options] [-- args]       Compile and run immediately
    c2c emit  <file.c2> [options]                 Print the generated C++20 (or CUDA) code
    c2c check <file.c2>                           Type-check only (no C++ build; fast, for editors)
    c2c interp <file.c2> [-- args]                Run with the built-in interpreter (no C++ compiler needed)
    c2c fmt   [--check] <files or dirs...>        Format .c2 files in place (--check: only report)
    c2c fmt   -                                   Format standard input to standard output

PACKAGES (see docs/packages.md):
    c2c new <dir> [--lib]     Create a package (c2.toml, src/main.c2)
    c2c build | run           Without a file: build/run the package's entry (fetches deps)
    c2c fetch                 Download git dependencies, pinned in c2.lock
    c2c update                Move git dependencies to their latest requested revision

OPTIONS:
    -o <path>          Output executable (default: input name without extension)
    --debug            Bounds-check every tensor index (reports .c2 lines), -O1 -g
    --openmp           Run `parallel for` with OpenMP instead of the built-in thread pool
    --target <gpu>     Where @kernel functions run: cpu (emulated, default), cuda (NVIDIA),
                       hip (AMD), vulkan (any vendor), metal (Apple; emit only)
    --gpu-arch <arch>  GPU architecture for cuda / hip (default sm_80 / gfx90a with clang)
    --ir               (emit) Print the fused kernel plan of every tensor expression
    --grad             (emit) Print the derivative code generated for grad/hvp/...
    --nan-check        Stop at the first NaN or infinity stored, naming its line
    --no-line          (emit) Omit #line directives
    -l <lib>           Link a library (for extern \"C\" functions)
    --cxx <compiler>   Use a specific C++ compiler (default: $CXX, clang++, g++)
    --portable         Do not tune for the host CPU (omit -march=native)
    --no-plan          Keep every tensor `let` (no cross-statement fusion, no early frees)
    --profile          Report time per function and tensor statement at exit (also interp);
                       C2_TRACE=trace.json writes a Chrome / Perfetto trace
    --lib              (build) A shared library of the `@export fn`s, with a C header
    --python           (build) --lib, plus a Python module (ctypes + numpy) next to it
    --keep-cpp         Keep the generated .cpp next to the executable
    -h, --help         Show this help
    -V, --version      Show the compiler version
";

struct Cli {
    command: String,
    input: PathBuf,
    output: Option<PathBuf>,
    ir: bool,
    grad: bool,
    opts: BuildOptions,
    /// Arguments after `--`, for the program.
    prog_args: Vec<String>,
}

fn parse_args(args: &[String]) -> Result<Cli, String> {
    let mut iter = args.iter();
    let command = iter.next().ok_or("missing command")?.clone();
    let (mut input, mut output, mut ir, mut grad) = (None, None, false, false);
    let mut opts = BuildOptions::default();
    opts.codegen.line_directives = true;
    let mut prog_args = Vec::new();
    while let Some(arg) = iter.next() {
        let mut value = |what: &str| iter.next().cloned().ok_or(format!("`{arg}` needs {what}"));
        match arg.as_str() {
            "--" => {
                prog_args = iter.by_ref().cloned().collect();
                break;
            }
            "-o" => output = Some(PathBuf::from(value("a path")?)),
            "--cxx" => opts.cxx = Some(value("a compiler")?),
            "-l" => opts.libs.push(value("a library name")?),
            "--target" => {
                use c2c::codegen::Gpu;
                opts.codegen.gpu = match value("a target")?.as_str() {
                    "cpu" => Gpu::Emulated,
                    "cuda" => Gpu::Cuda,
                    "hip" => Gpu::Hip,
                    "vulkan" => Gpu::Vulkan,
                    "metal" => Gpu::Metal,
                    t => return Err(format!("unknown target `{t}` (expected cpu, cuda, hip, vulkan or metal)")),
                }
            }
            "--gpu-arch" => opts.gpu_arch = Some(value("an architecture")?),
            "--debug" => opts.codegen.debug = true,
            "--nan-check" => opts.codegen.nan_check = true,
            "--no-plan" => opts.codegen.no_plan = true,
            "--profile" => opts.codegen.profile = true,
            "--lib" => opts.codegen.lib = true,
            "--python" => (opts.codegen.lib, opts.python) = (true, true),
            "--openmp" => opts.openmp = true,
            "--ir" => ir = true,
            "--grad" => grad = true,
            "--no-line" => opts.codegen.line_directives = false,
            "--portable" => opts.portable = true,
            "--keep-cpp" => opts.keep_cpp = true,
            lib if lib.starts_with("-l") && lib.len() > 2 => opts.libs.push(lib[2..].to_string()),
            flag if flag.starts_with('-') => return Err(format!("unknown option `{flag}`")),
            path if input.is_none() => input = Some(PathBuf::from(path)),
            extra => return Err(format!("unexpected argument `{extra}`")),
        }
    }
    let input = match input {
        Some(i) => i,
        None => tools::project_input(&command, &mut output, &mut opts)?,
    };
    if input.extension().and_then(|e| e.to_str()) != Some("c2") {
        return Err(format!("`{}` is not a .c2 file", input.display()));
    }
    Ok(Cli { command, input, output, ir, grad, opts, prog_args })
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
        Some("fmt") => exit(tools::cmd_fmt(&args[1..])),
        Some("new") => exit(tools::cmd_new(&args[1..])),
        Some("check") => exit(tools::cmd_check(&args[1..])),
        Some("interp") => exit(tools::cmd_interp(&args[1..])),
        Some("fetch") => exit(tools::cmd_fetch(false)),
        Some("update") => exit(tools::cmd_fetch(true)),
        _ => {}
    }
    let cli = parse_args(&args).unwrap_or_else(|e| {
        eprintln!("error: {}\n\n{USAGE}", e.trim_start_matches("error: "));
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

pub(crate) fn report(msg: &str) -> i32 {
    eprint!("{msg}");
    if !msg.ends_with('\n') {
        eprintln!();
    }
    1
}

fn cmd_build(cli: &Cli) -> i32 {
    let output = cli.output.clone().unwrap_or_else(|| match cli.opts.codegen.lib {
        true => c2c::bindings::default_library(&cli.input),
        false => cli.input.with_extension(std::env::consts::EXE_EXTENSION),
    });
    let built = driver::build_file(&cli.input, &output, &cli.opts);
    let extra = match &built {
        Ok(_) if cli.opts.codegen.lib => c2c::bindings::write_companions(&cli.input, &output, cli.opts.python),
        _ => Ok(Vec::new()),
    };
    match built.and_then(|b| extra.map(|e| (b, e))) {
        Ok((backend, extra)) => {
            println!("c2c: built {} (parallel backend: {backend})", output.display());
            for f in extra {
                println!("c2c: wrote {}", f.display());
            }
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
    let status = Command::new(absolute(&exe)).args(&cli.prog_args).status();
    if cli.output.is_none() {
        let _ = std::fs::remove_file(&exe);
    }
    match status {
        Ok(s) => exit_code(s),
        Err(e) => report(&format!("error: cannot execute `{}`: {e}", exe.display())),
    }
}

/// The program's exit status; a crash is reported instead of passing silently.
fn exit_code(status: std::process::ExitStatus) -> i32 {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            let name = match sig {
                4 => "SIGILL (illegal instruction: built for a newer CPU? try --portable)",
                6 => "SIGABRT",
                7 | 10 => "SIGBUS (misaligned or invalid memory access)",
                8 => "SIGFPE (arithmetic error, e.g. integer division by zero)",
                11 => "SIGSEGV (invalid memory access or stack overflow)",
                _ => "a signal",
            };
            eprintln!("error: the program crashed with signal {sig}: {name}");
            return 128 + sig;
        }
    }
    match status.code() {
        // 0xC00000FD / 0xC0000005 on Windows: stack overflow / access violation.
        Some(c) if c as u32 == 0xC00000FD => report("error: the program crashed: stack overflow"),
        Some(c) if c as u32 == 0xC0000005 => report("error: the program crashed: access violation"),
        Some(c) => c,
        None => 1,
    }
}

fn cmd_emit(cli: &Cli) -> i32 {
    let result = if cli.grad {
        driver::describe_grad(&cli.input)
    } else if cli.ir {
        driver::describe_ir(&cli.input)
    } else if matches!(cli.opts.codegen.gpu, c2c::codegen::Gpu::Vulkan | c2c::codegen::Gpu::Metal) {
        driver::describe_shaders(&cli.input, cli.opts.codegen.gpu)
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

