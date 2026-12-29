//! ONNX export: examples/onnx_export.c2 writes a Llama-architecture model (f32 and int8)
//! and its own logits; the ONNX checker accepts both files and ONNX Runtime reproduces
//! the logits. Needs a `python3` with `onnx` and `onnxruntime` (`C2_PYTHON` names
//! another); skipped without them unless `C2_REQUIRE_ONNX=1`.

mod common;
use common::*;
use std::process::Command;

const CHECK: &str = r#"
import sys
import numpy as np
import onnx
import onnxruntime as ort

model, model_q8, logits = sys.argv[1:4]
for p in (model, model_q8):
    onnx.checker.check_model(onnx.load(p), full_check=True)
want = np.fromfile(logits, dtype=np.float32).reshape(7, 96)
ids = np.array([1, 5, 9, 2, 33, 7, 80], dtype=np.int64)
got = ort.InferenceSession(model).run(["logits"], {"ids": ids})[0]
print("f32", got.shape, bool(np.abs(got - want).max() < 1e-4))
q = ort.InferenceSession(model_q8).run(["logits"], {"ids": ids})[0]
print("int8", bool(np.abs(q - want).max() < 0.2), bool((q.argmax(1) == want.argmax(1)).all()))
short = ort.InferenceSession(model).run(["logits"], {"ids": ids[:3]})[0]
print("shorter prompt", bool(np.abs(short - want[:3]).max() < 1e-4))
"#;

#[test]
fn onnx_runtime_reproduces_the_logits() {
    let python = std::env::var("C2_PYTHON").unwrap_or_else(|_| if cfg!(windows) { "python".into() } else { "python3".into() });
    let found = Command::new(&python).args(["-c", "import onnx, onnxruntime"]).output().is_ok_and(|o| o.status.success());
    if !found {
        assert!(std::env::var("C2_REQUIRE_ONNX").is_err(), "C2_REQUIRE_ONNX is set but `{python}` cannot import onnx and onnxruntime");
        eprintln!("skipping: `{python}` with onnx and onnxruntime not found");
        return;
    }
    let dir = std::env::temp_dir().join(format!("c2c-onnx-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = |n: &str| dir.join(n).to_str().unwrap().to_string();
    let (m, q, l) = (path("m.onnx"), path("m_q8.onnx"), path("logits.f32"));
    let out = ok(&c2c(&["run", &example("onnx_export.c2"), "--", &m, &q, &l]));
    assert!(out.contains("logits saved true"), "{out}");
    std::fs::write(dir.join("check.py"), CHECK).unwrap();
    let res = Command::new(&python).arg(dir.join("check.py")).args([&m, &q, &l]).output().unwrap();
    let text = String::from_utf8_lossy(&res.stdout);
    assert!(res.status.success(), "{text}\n{}", String::from_utf8_lossy(&res.stderr));
    assert_eq!(text.replace("\r\n", "\n"), "f32 (7, 96) True\nint8 True True\nshorter prompt True\n");
}
