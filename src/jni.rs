//! The native side of the Android app (`android/`): JNI entry points of the Java class
//! `dev.c2lang.app.Native`, written against the raw JNI function table so the crate
//! keeps zero dependencies. Strings cross the boundary as UTF-8 `byte[]` (JNI's own
//! "modified UTF-8" mangles emoji and NULs).
//!
//! Build: `cargo rustc --lib --release --crate-type cdylib --target aarch64-linux-android`
//! (see `.github/workflows/android.yml`).

use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// `JNIEnv*`: a pointer to the pointer to the function table.
type Env = *const *const *const c_void;
type Obj = *mut c_void;

// Indices into the JNINativeInterface function table (jni.h).
const GET_ARRAY_LENGTH: usize = 171;
const NEW_BYTE_ARRAY: usize = 176;
const GET_BYTE_ARRAY_REGION: usize = 200;
const SET_BYTE_ARRAY_REGION: usize = 208;

/// Example programs bundled into the app (name, source).
pub const EXAMPLES: &[(&str, &str)] = &[
    ("hello.c2", include_str!("../examples/hello.c2")),
    ("god_mode.c2", include_str!("../examples/god_mode.c2")),
    ("autodiff.c2", include_str!("../examples/autodiff.c2")),
    ("finetune_align.c2", include_str!("../examples/finetune_align.c2")),
    ("lang_tour.c2", include_str!("../examples/lang_tour.c2")),
    ("tensor_ops.c2", include_str!("../examples/tensor_ops.c2")),
    ("stdlib_tour.c2", include_str!("../examples/stdlib_tour.c2")),
    ("gpu_saxpy.c2", include_str!("../examples/gpu_saxpy.c2")),
    ("tiny_llm.c2", include_str!("../examples/tiny_llm.c2")),
    ("llm_server.c2", include_str!("../examples/llm_server.c2")),
    ("data_parallel.c2", include_str!("../examples/data_parallel.c2")),
    ("python_ext.c2", include_str!("../examples/python_ext.c2")),
    ("onnx_export.c2", include_str!("../examples/onnx_export.c2")),
];

/// Files the examples import (`import "lib/geometry.c2";`).
const LIB_FILES: &[(&str, &str)] = &[("lib/geometry.c2", include_str!("../examples/lib/geometry.c2"))];

fn cancel_flag() -> &'static Arc<AtomicBool> {
    static FLAG: OnceLock<Arc<AtomicBool>> = OnceLock::new();
    FLAG.get_or_init(|| Arc::new(AtomicBool::new(false)))
}

/// The output of the running program so far.
fn live_output() -> &'static Arc<Mutex<Vec<u8>>> {
    static LIVE: OnceLock<Arc<Mutex<Vec<u8>>>> = OnceLock::new();
    LIVE.get_or_init(|| Arc::new(Mutex::new(Vec::new())))
}

/// What the running program has printed so far (up to its last complete character).
pub fn output() -> String {
    let live = live_output().lock().unwrap();
    let valid = match std::str::from_utf8(&live) {
        Ok(_) => live.len(),
        Err(e) => e.valid_up_to(),
    };
    String::from_utf8_lossy(&live[..valid]).into_owned()
}

/// Runs `source`; the result is `"<exit code>\n<stdout length>\n<stdout><error>"`.
pub fn run(source: &str, tmp_dir: &str) -> String {
    cancel_flag().store(false, Ordering::Relaxed);
    live_output().lock().unwrap().clear();
    let opts = crate::interp::Options {
        tmp_dir: (!tmp_dir.is_empty()).then(|| tmp_dir.into()),
        max_output: 4 << 20,
        cancel: Some(cancel_flag().clone()),
        files: LIB_FILES.iter().map(|(n, t)| (n.to_string(), t.to_string())).collect(),
        nan_check: false,
        live: Some(live_output().clone()),
        ..Default::default()
    };
    let outcome = catch_unwind(AssertUnwindSafe(|| crate::interp::run_source("main.c2", source, &opts)))
        .unwrap_or_else(|_| crate::interp::Outcome {
            stdout: String::new(),
            error: Some("error: internal interpreter error\n".into()),
            exit_code: 101,
            profile: None,
        });
    let err = outcome.error.unwrap_or_default();
    format!("{}\n{}\n{}{}", outcome.exit_code, outcome.stdout.len(), outcome.stdout, err)
}

/// Formats `source`: `"1"` + formatted text, or `"0"` + the error.
pub fn format(source: &str) -> String {
    match catch_unwind(|| crate::fmt::format_source(source)) {
        Ok(Ok(text)) => format!("1{text}"),
        Ok(Err(e)) => {
            let mut map = crate::source::SourceMap::default();
            map.add("main.c2".into(), source.into());
            format!("0{}", e.render(&map))
        }
        Err(_) => "0error: internal formatter error\n".into(),
    }
}

/// The bundled examples as `name\0source\0name\0source...`.
pub fn examples() -> String {
    EXAMPLES.iter().map(|(n, t)| format!("{n}\0{t}\0")).collect()
}

unsafe fn func(env: Env, index: usize) -> *const c_void {
    *(*env).add(index)
}

unsafe fn read_bytes(env: Env, arr: Obj) -> String {
    if arr.is_null() {
        return String::new();
    }
    let len: extern "system" fn(Env, Obj) -> i32 = std::mem::transmute(func(env, GET_ARRAY_LENGTH));
    let get: extern "system" fn(Env, Obj, i32, i32, *mut i8) = std::mem::transmute(func(env, GET_BYTE_ARRAY_REGION));
    let n = len(env, arr).max(0);
    let mut buf = vec![0u8; n as usize];
    get(env, arr, 0, n, buf.as_mut_ptr().cast());
    String::from_utf8_lossy(&buf).into_owned()
}

unsafe fn new_bytes(env: Env, text: &str) -> Obj {
    let new: extern "system" fn(Env, i32) -> Obj = std::mem::transmute(func(env, NEW_BYTE_ARRAY));
    let set: extern "system" fn(Env, Obj, i32, i32, *const i8) = std::mem::transmute(func(env, SET_BYTE_ARRAY_REGION));
    let n = text.len() as i32;
    let arr = new(env, n);
    if !arr.is_null() {
        set(env, arr, 0, n, text.as_ptr().cast());
    }
    arr
}

/// # Safety
/// Called by the JVM with a valid `JNIEnv`.
#[no_mangle]
pub unsafe extern "system" fn Java_dev_c2lang_app_Native_run(env: Env, _class: Obj, source: Obj, tmp: Obj) -> Obj {
    let (source, tmp) = (read_bytes(env, source), read_bytes(env, tmp));
    new_bytes(env, &run(&source, &tmp))
}

/// # Safety
/// Called by the JVM with a valid `JNIEnv`, from any thread.
#[no_mangle]
pub unsafe extern "system" fn Java_dev_c2lang_app_Native_output(env: Env, _class: Obj) -> Obj {
    new_bytes(env, &output())
}

/// # Safety
/// Called by the JVM.
#[no_mangle]
pub unsafe extern "system" fn Java_dev_c2lang_app_Native_cancel(_env: Env, _class: Obj) {
    cancel_flag().store(true, Ordering::Relaxed);
}

/// # Safety
/// Called by the JVM with a valid `JNIEnv`.
#[no_mangle]
pub unsafe extern "system" fn Java_dev_c2lang_app_Native_format(env: Env, _class: Obj, source: Obj) -> Obj {
    let source = read_bytes(env, source);
    new_bytes(env, &format(&source))
}

/// # Safety
/// Called by the JVM with a valid `JNIEnv`.
#[no_mangle]
pub unsafe extern "system" fn Java_dev_c2lang_app_Native_examples(env: Env, _class: Obj) -> Obj {
    new_bytes(env, &examples())
}

/// # Safety
/// Called by the JVM with a valid `JNIEnv`.
#[no_mangle]
pub unsafe extern "system" fn Java_dev_c2lang_app_Native_version(env: Env, _class: Obj) -> Obj {
    new_bytes(env, env!("CARGO_PKG_VERSION"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `run` shares one live-output buffer (the app runs one program at a time), so the
    /// tests that call it take turns.
    static RUNS: Mutex<()> = Mutex::new(());

/// Bundled examples this test leaves out: `tiny_llm` trains for minutes in a
/// debug build (tests/examples.rs runs it compiled; its interpreted output is checked
/// by hand with a release build) and `llm_server` serves until stopped (tests/server.rs
/// drives it).
const LONG_RUNNING: &[&str] = &["tiny_llm.c2", "llm_server.c2"];

    #[test]
    fn bundled_examples_run_like_the_compiled_programs() {
        let _turn = RUNS.lock().unwrap_or_else(|e| e.into_inner());
        for (name, src) in EXAMPLES.iter().filter(|(n, _)| !LONG_RUNNING.contains(n)) {
            let out = run(src, "");
            let (code, rest) = out.split_once('\n').unwrap();
            let (len, rest) = rest.split_once('\n').unwrap();
            let stdout = &rest[..len.parse::<usize>().unwrap()];
            assert_eq!(code, "0", "{name}: {}", &rest[stdout.len()..]);
            let stem = name.trim_end_matches(".c2");
            let want = std::fs::read_to_string(format!("{}/tests/expected/{stem}.out", env!("CARGO_MANIFEST_DIR"))).unwrap();
            assert_eq!(stdout, want, "{name}");
            assert_eq!(output(), want, "{name}: live output");
        }
    }

    #[test]
    fn format_and_errors() {
        assert_eq!(format("let x=1;\n"), "1let x = 1;\n");
        assert!(format("let s = \"open;\n").starts_with('0'));
        let _turn = RUNS.lock().unwrap_or_else(|e| e.into_inner());
        let out = run("print(1 / 0);\n", "");
        assert!(out.starts_with("101\n0\n") && out.contains("division by zero"), "{out}");
        assert!(examples().starts_with("hello.c2\0"));
    }
}
