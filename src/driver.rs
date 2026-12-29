//! Compilation pipeline: module loading (`import`), front end, code generation and the
//! host C++ compiler invocation.

use crate::ast::{Module, Program};
use crate::codegen::{self, Options};
use crate::diagnostics::CompileError;
use crate::pkg::{resolve_import, Unit};
use crate::source::SourceMap;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Options of the native build step.
#[derive(Debug, Clone, Default)]
pub struct BuildOptions {
    /// Explicit C++ compiler; falls back to `$CXX`, then `clang++`, then `g++`.
    pub cxx: Option<String>,
    /// Omit `-march=native`.
    pub portable: bool,
    /// Keep the generated source next to the executable.
    pub keep_cpp: bool,
    /// Compile `parallel for` with OpenMP (if the compiler supports it).
    pub openmp: bool,
    /// Extra libraries to link (`-l name`).
    pub libs: Vec<String>,
    /// GPU architecture for `--target cuda` / `hip` (`sm_80`, `gfx90a`, ...).
    pub gpu_arch: Option<String>,
    /// With `codegen.lib`: also write a Python module.
    pub python: bool,
    pub codegen: Options,
}

/// Loads `main` and everything it imports (transitively, each file once). Imports are
/// resolved by [`crate::pkg::resolve_import`]: `std/...`, package dependencies, or paths
/// relative to the importing file. Only the main file may contain statements.
pub fn load(main: &Path) -> Result<(Program, SourceMap), String> {
    load_unit(Unit::File(main.to_path_buf()))
}

/// Loads an in-memory program; it may import `std/...` and the given in-memory `files`
/// (paths relative to `name`).
pub fn load_text(name: &str, text: &str, files: &[(String, String)]) -> Result<(Program, SourceMap), String> {
    load_unit(Unit::Virtual(name.to_string(), text.to_string(), std::rc::Rc::new(files.to_vec())))
}

fn load_unit(main: Unit) -> Result<(Program, SourceMap), String> {
    let mut sources = SourceMap::default();
    let mut modules = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    let mut queue = vec![(main, None)];
    while let Some((unit, from)) = queue.pop() {
        let key = unit.key();
        if seen.contains(&key) {
            continue;
        }
        seen.push(key);
        let text = unit.read().map_err(|e| match from {
            Some(err) => render_with(err, &sources, &format!("cannot read `{}`: {e}", unit.display())),
            None => format!("error: cannot read `{}`: {e}", unit.display()),
        })?;
        let id = sources.add(unit.display(), text);
        let module = parse(sources.text(id), id).map_err(|e| e.render(&sources))?;
        if !modules.is_empty() {
            if let Some(s) = module.stmts.first() {
                let e = CompileError::new("imported files may only contain declarations (fn, struct, const, extern)", s.span());
                return Err(e.render(&sources));
            }
        }
        for (import, span) in module.imports.iter().rev() {
            let next = resolve_import(&unit, import).map_err(|m| CompileError::new(m, *span).render(&sources))?;
            queue.push((next, Some(CompileError::new("", *span))));
        }
        modules.push(module);
    }
    Ok((merge(modules), sources))
}

fn render_with(at: CompileError, sources: &SourceMap, msg: &str) -> String {
    CompileError::new(msg, at.span).render(sources)
}

fn parse(text: &str, file: u32) -> crate::diagnostics::Result<Module> {
    crate::parser::parse_module(crate::lexer::tokenize(text, file)?)
}

/// Merges parsed modules into one program; the first module is the main file.
pub fn merge(modules: Vec<Module>) -> Program {
    let mut p = Program::default();
    for (i, m) in modules.into_iter().enumerate() {
        p.fns.extend(m.fns);
        p.externs.extend(m.externs);
        p.structs.extend(m.structs);
        p.consts.extend(m.consts);
        if i == 0 {
            p.main = m.stmts;
        }
    }
    p
}

/// Front end + code generation. Errors are rendered diagnostics.
pub fn compile_to_cpp(input: &Path, opts: &Options) -> Result<String, String> {
    let (mut program, mut sources) = load(input)?;
    crate::ad::analyze(&mut program, &mut sources).map_err(|e| e.render(&sources))?;
    if opts.gpu == codegen::Gpu::Vulkan {
        let mut o = opts.clone();
        o.spirv = crate::gpubuild::spirv(&program, &sources)?;
        return Ok(codegen::generate(&program, &sources, &o));
    }
    Ok(codegen::generate(&program, &sources, opts))
}

/// The kernels as Vulkan GLSL or Metal shaders (`c2c emit --target vulkan|metal`).
pub fn describe_shaders(input: &Path, gpu: codegen::Gpu) -> Result<String, String> {
    let (mut program, mut sources) = load(input)?;
    crate::ad::analyze(&mut program, &mut sources).map_err(|e| e.render(&sources))?;
    crate::gpubuild::describe(&program, &sources, gpu)
}

/// The derivative functions generated for `grad`, `hvp`, ... (`c2c emit --grad`).
pub fn describe_grad(input: &Path) -> Result<String, String> {
    let (mut program, mut sources) = load(input)?;
    let text = crate::ad::analyze(&mut program, &mut sources).map_err(|e| e.render(&sources))?;
    Ok(if text.is_empty() { "// this program uses no automatic differentiation\n".into() } else { text })
}

/// The fusion plan of every tensor expression (`c2c emit --ir`).
pub fn describe_ir(input: &Path) -> Result<String, String> {
    let (mut program, mut sources) = load(input)?;
    crate::ad::analyze(&mut program, &mut sources).map_err(|e| e.render(&sources))?;
    codegen::fold_program(&mut program);
    let mut out = String::new();
    let mut visit = |e: &crate::ast::Expr| {
        let g = crate::ir::lower(e);
        let plan = crate::ir::fuse(&g);
        out += &format!("{}:{}: {}\n", sources.path(e.span.file), e.span.line, e.ty());
        out += &crate::ir::describe(&g, &plan);
    };
    for f in &program.fns {
        crate::ir::walk::stmts(&f.body, &mut visit);
    }
    crate::ir::walk::stmts(&program.main, &mut visit);
    if out.is_empty() {
        out.push_str("(no tensor expressions)\n");
    }
    Ok(out)
}

pub fn find_cxx(explicit: Option<&str>) -> Result<String, String> {
    if let Some(cxx) = explicit {
        return Ok(cxx.to_string());
    }
    if let Ok(cxx) = std::env::var("CXX") {
        if !cxx.trim().is_empty() {
            return Ok(cxx);
        }
    }
    // On Windows, clang++ usually targets the MSVC STL (often version-locked); MinGW g++
    // is the supported toolchain there.
    let order = if cfg!(windows) { ["g++", "clang++"] } else { ["clang++", "g++"] };
    order
        .into_iter()
        .find(|c| Command::new(c).arg("--version").output().map(|o| o.status.success()).unwrap_or(false))
        .map(str::to_string)
        .ok_or_else(|| "error: no C++ compiler found: install clang++ or g++, or set $CXX".into())
}

/// The flag that tunes code for the host CPU: `-march=native` (x86, GCC, recent
/// Clang) or `-mcpu=native` (Apple Clang on ARM, older Clang on AArch64); probed once
/// per compiler.
pub fn native_flag(cxx: &str) -> Option<&'static str> {
    use std::sync::Mutex;
    static CACHE: Mutex<Vec<(String, Option<&'static str>)>> = Mutex::new(Vec::new());
    if let Some((_, flag)) = CACHE.lock().ok()?.iter().find(|(c, _)| c == cxx) {
        return *flag;
    }
    let src = temp_path(Path::new("native-probe"), "cpp");
    let obj = temp_path(Path::new("native-probe"), "o");
    let flag = std::fs::write(&src, "int main() { return 0; }\n").ok().and_then(|_| {
        ["-march=native", "-mcpu=native"].into_iter().find(|flag| {
            Command::new(cxx).args([*flag, "-c", "-x", "c++"]).arg(&src).arg("-o").arg(&obj).output().is_ok_and(|o| o.status.success())
        })
    });
    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&obj);
    if let Ok(mut cache) = CACHE.lock() {
        cache.push((cxx.to_string(), flag));
    }
    flag
}

/// Extra flags for MinGW GCC (Windows): it cannot realign the Win64 stack for 32- and
/// 64-byte vectors yet spills them with aligned moves (GCC bug 54412), which crashes
/// AVX2 / AVX-512 code under `-march=native`. The assembler then encodes every aligned
/// vector move as an unaligned one (binutils 2.38+). Probed once per compiler.
pub fn mingw_flags(cxx: &str) -> Vec<&'static str> {
    use std::sync::Mutex;
    static CACHE: Mutex<Vec<(String, bool)>> = Mutex::new(Vec::new());
    const FLAG: &str = "-Wa,-muse-unaligned-vector-move";
    if let Some((_, on)) = CACHE.lock().map(|c| c.iter().find(|(c, _)| c == cxx).cloned()).ok().flatten() {
        return if on { vec![FLAG] } else { vec![] };
    }
    let text = |args: &[&str]| {
        Command::new(cxx).args(args).output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default()
    };
    let gnu_mingw = text(&["-dumpmachine"]).contains("mingw") && !text(&["--version"]).to_lowercase().contains("clang");
    let on = gnu_mingw && {
        let src = temp_path(Path::new("mingw-probe"), "cpp");
        let obj = temp_path(Path::new("mingw-probe"), "o");
        let ok = std::fs::write(&src, "int main() { return 0; }\n").is_ok()
            && Command::new(cxx).args([FLAG, "-c", "-x", "c++"]).arg(&src).arg("-o").arg(&obj).output().is_ok_and(|o| o.status.success());
        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_file(&obj);
        ok
    };
    if let Ok(mut cache) = CACHE.lock() {
        cache.push((cxx.to_string(), on));
    }
    if on {
        vec![FLAG]
    } else {
        vec![]
    }
}

/// Flags for the host C++ compiler (`-march=native` style tuning is added separately,
/// see [`native_flag`]).
pub fn cxx_flags(debug: bool) -> Vec<&'static str> {
    let mut flags = vec![
        "-std=c++20",
        "-fno-exceptions",
        "-fno-rtti",
        "-pthread",
        "-fopenmp-simd",
        "-ffp-contract=fast",
        "-Wno-unknown-pragmas",
    ];
    flags.extend(if debug { ["-O1", "-g"] } else { ["-O3", "-DNDEBUG"] });
    flags
}

/// True if `cxx` can compile and link an OpenMP program.
pub fn supports_openmp(cxx: &str) -> bool {
    let src = temp_path(Path::new("omp-probe"), "cpp");
    let exe = temp_path(Path::new("omp-probe"), "bin");
    let probe = "int main() { int s = 0;\n#pragma omp parallel for reduction(+:s)\n\
                 for (int i = 0; i < 4; ++i) s += i;\nreturn s == 6 ? 0 : 1; }\n";
    let ok = std::fs::write(&src, probe).is_ok()
        && Command::new(cxx)
            .args(["-fopenmp", "-x", "c++"])
            .arg(&src)
            .arg("-o")
            .arg(&exe)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&exe);
    ok
}

/// Compiles a `.c2` program to a native executable; returns a description of the
/// parallel backend used.
pub fn build_file(input: &Path, output: &Path, opts: &BuildOptions) -> Result<&'static str, String> {
    use codegen::Gpu;
    let gpu = opts.codegen.gpu;
    if gpu == Gpu::Metal {
        return Err("error: Metal programs are built on macOS with Xcode; `c2c emit --target metal file.c2` prints the kernels".into());
    }
    if opts.codegen.lib && (gpu != Gpu::Emulated || opts.codegen.profile) {
        return Err("error: libraries (`--lib`, `--python`) are built for the CPU target, without `--profile`".into());
    }
    let code = compile_to_cpp(input, &opts.codegen)?;
    let net = code.contains("c2rt::tcp_");
    let device = gpu.cuda_like();
    let ext = match gpu {
        Gpu::Cuda => "cu",
        Gpu::Hip => "hip",
        _ => "cpp",
    };
    let src_path = if opts.keep_cpp || device { output.with_extension(ext) } else { temp_path(output, ext) };
    std::fs::write(&src_path, code).map_err(|e| format!("error: cannot write `{}`: {e}", src_path.display()))?;
    let explicit = opts.cxx.clone().or_else(|| std::env::var("CXX").ok().filter(|c| !c.trim().is_empty()));
    let (mut cmd, cxx, backend) = if device {
        crate::gpubuild::device_command(gpu, opts.gpu_arch.as_deref(), &src_path, output)?
    } else {
        let (cxx, backend) = if opts.openmp {
            let candidates = match &explicit {
                Some(c) => vec![c.clone()],
                None if cfg!(windows) => vec!["g++".to_string(), "clang++".to_string()],
                None => vec!["clang++".to_string(), "g++".to_string()],
            };
            match candidates.into_iter().find(|c| supports_openmp(c)) {
                Some(c) => (c, "OpenMP"),
                None => (find_cxx(explicit.as_deref())?, "thread pool (OpenMP unavailable)"),
            }
        } else {
            (find_cxx(explicit.as_deref())?, "thread pool")
        };
        let mut cmd = Command::new(&cxx);
        cmd.args(cxx_flags(opts.codegen.debug));
        if !opts.portable {
            cmd.args(native_flag(&cxx));
        }
        cmd.args(mingw_flags(&cxx));
        if backend == "OpenMP" {
            cmd.arg("-fopenmp");
        }
        if opts.codegen.lib {
            cmd.args(["-shared", "-fvisibility=hidden"]);
            if !(cfg!(windows) || cxx.contains("mingw")) {
                cmd.arg("-fPIC");
            }
        }
        cmd.arg(&src_path).arg("-o").arg(output);
        if gpu == Gpu::Vulkan {
            cmd.arg(if cfg!(windows) || cxx.contains("mingw") { "-lvulkan-1" } else { "-lvulkan" });
        }
        (cmd, cxx, if gpu == Gpu::Vulkan { "Vulkan" } else { backend })
    };
    for lib in &opts.libs {
        cmd.arg(format!("-l{lib}"));
    }
    let windows = cfg!(windows) || cxx.contains("mingw");
    if windows && !device && net {
        cmd.arg("-lws2_32");
    }
    let result = cmd.output();
    if !opts.keep_cpp && !device {
        let _ = std::fs::remove_file(&src_path);
    }
    let out = result.map_err(|e| format!("error: failed to run `{cxx}`: {e}"))?;
    if !out.status.success() {
        let what = if device || gpu == Gpu::Vulkan { "GPU toolchain" } else { "C++ backend" };
        return Err(format!(
            "error: {what} (`{cxx}`) failed — if the toolchain is installed, this is a c2c bug, please report it\n{}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(backend)
}

/// A unique scratch path in the system temp directory.
pub fn temp_path(hint: &Path, ext: &str) -> PathBuf {
    let stem = hint.file_stem().and_then(|s| s.to_str()).unwrap_or("c2");
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let ext = if ext == "bin" { std::env::consts::EXE_EXTENSION } else { ext };
    let dot = if ext.is_empty() { "" } else { "." };
    std::env::temp_dir().join(format!("c2c-{stem}-{}-{nanos}{dot}{ext}", std::process::id()))
}
