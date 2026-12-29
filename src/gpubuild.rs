//! GPU targets of the build step: shaders for `--target vulkan` / `metal` (from
//! `codegen::shader`), SPIR-V via glslangValidator, and the device compiler for
//! `--target cuda` (nvcc, or clang with a CUDA toolkit) and `--target hip` (hipcc, or
//! clang with the HIP headers).

use crate::ast::Program;
use crate::codegen::shader::{translate, Lang};
use crate::codegen::Gpu;
use crate::source::SourceMap;
use std::path::Path;
use std::process::Command;

fn runs(cmd: &str, arg: &str) -> bool {
    Command::new(cmd).arg(arg).output().is_ok_and(|o| o.status.success())
}

/// Every kernel of `program` in `lang`: (name, source, buffers, argument bytes).
fn kernels(program: &Program, sources: &SourceMap, lang: Lang) -> Result<Vec<(String, crate::codegen::shader::Shader)>, String> {
    let mut out = Vec::new();
    for f in program.fns.iter().filter(|f| f.kernel) {
        out.push((f.name.clone(), translate(f, lang).map_err(|e| e.render(sources))?));
    }
    Ok(out)
}

/// The shaders of a program as text (`c2c emit --target vulkan|metal`).
pub fn describe(program: &Program, sources: &SourceMap, gpu: Gpu) -> Result<String, String> {
    let lang = if gpu == Gpu::Metal { Lang::Msl } else { Lang::Glsl };
    let mut out = String::new();
    for (name, s) in kernels(program, sources, lang)? {
        out += &format!("// kernel `{name}`: {} buffer(s), {} bytes of arguments\n{}\n", s.buffers, s.push_bytes, s.source);
    }
    if out.is_empty() {
        out.push_str("// this program has no kernels\n");
    }
    Ok(out)
}

/// SPIR-V for every kernel, compiled from GLSL by glslangValidator.
pub fn spirv(program: &Program, sources: &SourceMap) -> Result<Vec<(String, Vec<u32>)>, String> {
    let mut out = Vec::new();
    for (name, s) in kernels(program, sources, Lang::Glsl)? {
        let src = crate::driver::temp_path(Path::new(&name), "comp");
        let spv = crate::driver::temp_path(Path::new(&name), "spv");
        std::fs::write(&src, &s.source).map_err(|e| format!("error: cannot write `{}`: {e}", src.display()))?;
        let run = Command::new("glslangValidator").args(["-V", "--target-env", "vulkan1.1", "-S", "comp"]).arg(&src).arg("-o").arg(&spv).output();
        let _ = std::fs::remove_file(&src);
        let out_cmd = run.map_err(|e| format!("error: `--target vulkan` needs glslangValidator (package glslang-tools / the Vulkan SDK): {e}"))?;
        if !out_cmd.status.success() {
            return Err(format!(
                "error: the GLSL of kernel `{name}` did not compile — this is a c2c bug, please report it\n{}{}",
                String::from_utf8_lossy(&out_cmd.stdout),
                s.source
            ));
        }
        let bytes = std::fs::read(&spv).map_err(|e| format!("error: cannot read `{}`: {e}", spv.display()))?;
        let _ = std::fs::remove_file(&spv);
        out.push((name, bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect()));
    }
    Ok(out)
}

/// A CUDA toolkit for clang: `$CUDA_PATH`, `$CUDA_HOME` or /usr/local/cuda.
fn cuda_root() -> Option<String> {
    ["CUDA_PATH", "CUDA_HOME"]
        .iter()
        .filter_map(|v| std::env::var(v).ok())
        .chain(["/usr/local/cuda".to_string()])
        .find(|p| Path::new(p).join("include/cuda_runtime.h").exists())
}

/// ROCm device libraries outside /opt/rocm: `$HIP_DEVICE_LIB_PATH` or
/// /usr/lib/llvm-*/lib/clang/*/amdgcn/bitcode.
fn device_libs() -> Option<String> {
    if let Ok(p) = std::env::var("HIP_DEVICE_LIB_PATH") {
        return Some(p);
    }
    let dirs = |p: &Path| -> Vec<std::path::PathBuf> {
        std::fs::read_dir(p).map(|r| r.filter_map(|e| e.ok().map(|e| e.path())).collect()).unwrap_or_default()
    };
    let mut found: Vec<_> = dirs(Path::new("/usr/lib"))
        .into_iter()
        .filter(|d| d.file_name().is_some_and(|n| n.to_string_lossy().starts_with("llvm-")))
        .flat_map(|d| dirs(&d.join("lib/clang")))
        .map(|c| c.join("amdgcn/bitcode"))
        .filter(|b| b.join("ocml.bc").exists())
        .collect();
    found.sort();
    found.pop().map(|p| p.to_string_lossy().into_owned())
}

/// clang's CUDA device pass keeps the host's `__float128` macros, which NVPTX lacks;
/// libstdc++ 14 headers then fail to compile in it.
pub const NO_DEVICE_FLOAT128: [&str; 4] = ["-Xarch_device", "-U__FLOAT128__", "-Xarch_device", "-U__SIZEOF_FLOAT128__"];

/// The compiler command for a CUDA or HIP build of `src` into `output`.
pub fn device_command(gpu: Gpu, arch: Option<&str>, src: &Path, output: &Path) -> Result<(Command, String, &'static str), String> {
    let mut cmd;
    let name;
    if gpu == Gpu::Cuda && runs("nvcc", "--version") {
        name = "nvcc".to_string();
        cmd = Command::new(&name);
        cmd.args(["-std=c++20", "-O3", "-x", "cu", "--expt-relaxed-constexpr", "-Xcompiler", "-pthread"]);
        if let Some(a) = arch {
            cmd.arg(format!("-arch={a}"));
        }
    } else if gpu == Gpu::Cuda {
        let root = cuda_root().filter(|_| runs("clang++", "--version")).ok_or(
            "error: `--target cuda` needs nvcc, or clang++ and a CUDA toolkit ($CUDA_PATH); `c2c emit --target cuda` prints the CUDA C++",
        )?;
        name = "clang++".to_string();
        cmd = Command::new(&name);
        cmd.args(["-x", "cuda", "-std=c++20", "-O3", "-ffp-contract=fast", "-pthread", "-Wno-unknown-cuda-version"]);
        cmd.args(NO_DEVICE_FLOAT128);
        cmd.arg(format!("--cuda-path={root}")).arg(format!("--cuda-gpu-arch={}", arch.unwrap_or("sm_80")));
        cmd.arg(format!("-L{root}/lib64")).arg("-lcudart");
    } else if runs("hipcc", "--version") {
        name = "hipcc".to_string();
        cmd = Command::new(&name);
        cmd.args(["-x", "hip", "-std=c++20", "-O3", "-pthread"]);
        if let Some(a) = arch {
            cmd.arg(format!("--offload-arch={a}"));
        }
    } else {
        if !runs("clang++", "--version") {
            return Err("error: `--target hip` needs hipcc or clang++ with the HIP headers; `c2c emit --target hip` prints the HIP C++".into());
        }
        name = "clang++".to_string();
        cmd = Command::new(&name);
        cmd.args(["-x", "hip", "-std=c++20", "-O3", "-ffp-contract=fast", "-pthread", "-Wno-unused-result"]);
        cmd.arg(format!("--offload-arch={}", arch.unwrap_or("gfx90a")));
        if Path::new("/opt/rocm").exists() {
            cmd.arg("--rocm-path=/opt/rocm");
        } else if let Some(libs) = device_libs() {
            // Distribution packages (Debian / Ubuntu) put the device libraries under LLVM.
            cmd.arg("--rocm-path=/usr").arg(format!("--rocm-device-lib-path={libs}"));
        }
        cmd.arg("-lamdhip64");
    }
    cmd.arg(src).arg("-o").arg(output);
    Ok((cmd, name, if gpu == Gpu::Cuda { "CUDA" } else { "HIP" }))
}
