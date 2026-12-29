//! GPU targets. Vulkan programs really run (on any Vulkan driver; CI uses Mesa's
//! software lavapipe) and must print what the CPU emulation prints. CUDA kernels are
//! compiled to NVIDIA machine code (clang → PTX → ptxas) and the host side compiled;
//! HIP programs are built and linked for AMD. Each check is skipped when its toolchain
//! is missing, unless `C2_REQUIRE_GPU_TOOLS=1` (set in CI) makes that a failure.

mod common;
use common::*;
use std::path::Path;
use std::process::Command;

fn has(cmd: &str, arg: &str) -> bool {
    Command::new(cmd).arg(arg).output().is_ok_and(|o| o.status.success())
}

/// False (after a note) when a toolchain is missing and not required.
fn available(ok: bool, what: &str) -> bool {
    if !ok {
        assert!(std::env::var("C2_REQUIRE_GPU_TOOLS").is_err(), "{what} is required but missing");
        eprintln!("skipped: {what} not installed");
    }
    ok
}

fn feature(name: &str) -> String {
    format!("{}/tests/features/{name}", env!("CARGO_MANIFEST_DIR"))
}

/// The `// expect:` lines of a feature program.
fn expected(path: &str) -> String {
    let text = std::fs::read_to_string(path).unwrap();
    text.lines().filter_map(|l| l.strip_prefix("// expect: ")).map(|l| format!("{l}\n")).collect()
}

#[test]
fn vulkan_kernels_run_like_the_cpu_emulation() {
    if !available(has("glslangValidator", "--version"), "glslangValidator") {
        return;
    }
    let saxpy = example("gpu_saxpy.c2");
    let ops = feature("gpu_ops.c2");
    for (src, want) in [(&saxpy, ok(&c2c(&["run", &saxpy]))), (&ops, expected(&ops))] {
        let exe = scratch(&format!("vk-{}", Path::new(src).file_stem().unwrap().to_string_lossy()), "");
        let built = c2c(&["build", "--target", "vulkan", src, "-o", exe.to_str().unwrap()]);
        if !available(built.status.success(), "the Vulkan SDK (vulkan headers / loader)") {
            eprintln!("{}", stderr(&built));
            return;
        }
        let run = Command::new(&exe).output().unwrap();
        if !available(run.status.success(), "a Vulkan driver") {
            eprintln!("{}", String::from_utf8_lossy(&run.stderr));
            return;
        }
        assert_eq!(String::from_utf8_lossy(&run.stdout), want, "{src} on Vulkan");
    }
}

#[test]
fn shaders_for_vulkan_and_metal() {
    let ops = feature("gpu_ops.c2");
    let glsl = ok(&c2c(&["emit", "--target", "vulkan", &ops]));
    assert!(glsl.contains("#version 450") && glsl.contains("void main()") && glsl.matches("// kernel `").count() == 8, "{glsl}");
    let msl = ok(&c2c(&["emit", "--target", "metal", &ops]));
    assert!(msl.contains("kernel void f_gpu_matmul_k(device float* v_a [[buffer(0)]]"), "{msl}");
    let bad = scratch("gpu_bad.c2", "@kernel fn k(x: device<f16>) {\n    x[0] = x[0];\n}\n");
    let e = c2c(&["emit", "--target", "vulkan", bad.to_str().unwrap()]);
    assert!(stderr(&e).contains("`f16` values are not supported in Vulkan kernels"), "{}", stderr(&e));
    let m = c2c(&["build", "--target", "metal", &ops]);
    assert!(stderr(&m).contains("built on macOS with Xcode"), "{}", stderr(&m));
}

/// A CUDA toolkit for clang: `$C2_CUDA_PATH` or `$CUDA_PATH` (headers, libdevice, ptxas).
fn cuda_root() -> Option<String> {
    ["C2_CUDA_PATH", "CUDA_PATH"]
        .iter()
        .filter_map(|v| std::env::var(v).ok())
        .find(|p| Path::new(p).join("include/cuda_runtime.h").exists() && Path::new(p).join("bin/ptxas").exists())
}

#[cfg(not(windows))]
#[test]
fn cuda_kernels_compile_to_nvidia_machine_code() {
    let root = cuda_root();
    if !available(root.is_some() && has("clang++", "--version"), "a CUDA toolkit for clang ($C2_CUDA_PATH)") {
        return;
    }
    let root = root.unwrap();
    for src in [example("gpu_saxpy.c2"), feature("gpu_ops.c2")] {
        let cu = scratch("kernels.cu", &ok(&c2c(&["emit", "--target", "cuda", "--no-line", &src])));
        let (ptx, cubin, obj) = (cu.with_extension("ptx"), cu.with_extension("cubin"), cu.with_extension("o"));
        let clang = |side: &str, out: &Path, extra: &str| {
            let o = Command::new("clang++")
                .args(["-x", "cuda", "-std=c++20", "-O2", "--cuda-gpu-arch=sm_80", "-Wno-unknown-cuda-version", side, extra])
                .arg(format!("--cuda-path={root}"))
                .args(c2c::gpubuild::NO_DEVICE_FLOAT128)
                .arg(&cu)
                .arg("-o")
                .arg(out)
                .output()
                .unwrap();
            assert!(o.status.success(), "{src} {side}: {}", stderr(&o));
        };
        clang("--cuda-device-only", &ptx, "-S");
        clang("--cuda-host-only", &obj, "-c");
        let sass = Command::new(format!("{root}/bin/ptxas")).args(["-arch=sm_80"]).arg(&ptx).arg("-o").arg(&cubin).output().unwrap();
        assert!(sass.status.success(), "{src}: ptxas: {}", stderr(&sass));
        let entries = std::fs::read_to_string(&ptx).unwrap().matches(".entry").count();
        assert!(entries >= 2, "{src}: {entries} kernels in the PTX");
    }
}

#[cfg(not(windows))]
#[test]
fn hip_programs_build_for_amd_gpus() {
    let headers = Path::new("/usr/include/hip/hip_runtime.h").exists() || Path::new("/opt/rocm/include/hip/hip_runtime.h").exists();
    if !available(headers && (has("hipcc", "--version") || has("clang++", "--version")), "HIP (hipcc or clang++ with HIP headers)") {
        return;
    }
    for src in [example("gpu_saxpy.c2"), feature("gpu_ops.c2")] {
        let exe = scratch("hip-program", "");
        let out = c2c(&["build", "--target", "hip", &src, "-o", exe.to_str().unwrap()]);
        assert!(out.status.success(), "{src}: {}", stderr(&out));
        assert!(stdout(&out).contains("parallel backend: HIP") || stderr(&out).contains("parallel backend: HIP"));
    }
}
