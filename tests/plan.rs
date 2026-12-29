//! Block planning (folding single-use tensor `let`s into one kernel, freeing tensors
//! after their last use), the caching allocator's `C2_MEM` report and GEMM
//! self-tuning (`C2_TUNE`): none may change a program's output.

mod common;
use common::*;

const LAYER: &str = r#"import "std/random.c2";

fn layer(x: &tensor<f32, [?, ?]>, w: &tensor<f32, [?, ?]>, b: &tensor<f32, [?]>) -> tensor<f32, [?, ?]> {
    let h = x @ w;
    let y = relu(h + b);
    return y;
}

var r = rng_new(3);
let x = randn(r, 300, 200, 1.0);
let w = randn(r, 200, 150, 0.1);
let b: tensor<f32, [?]> = full(0.05, 150);
var total: f32 = 0.0;
for i in 0..20 {
    let y = layer(x, w, b);
    let t = y * 2.0;
    total += sum(t);
}
let h = x @ w;
var h2 = h;
h2[0, 0] = 1.0;
print(total, h2[0, 0], h2[1, 1]);
"#;

#[test]
fn single_use_lets_fold_into_one_kernel() {
    let f = scratch("plan_layer.c2", LAYER);
    let ir = ok(&c2c(&["emit", "--ir", f.to_str().unwrap()]));
    assert!(ir.contains("gemm+epilogue") && ir.contains("relu(((in0 @ in1) + in2))"), "{ir}");
    let off = ok(&c2c(&["emit", "--no-plan", "--no-line", f.to_str().unwrap()]));
    let on = ok(&c2c(&["emit", "--no-line", f.to_str().unwrap()]));
    assert!(on.contains("c2rt::release(v_y);") && !off.contains("c2rt::release("), "{on}");
    // `h` is moved into `h2`, which is mutated: neither may be folded away.
    assert!(on.contains("v_h2"));
}

#[test]
fn planning_tuning_and_memory_report_keep_the_output() {
    let f = scratch("plan_same.c2", LAYER);
    let path = f.to_str().unwrap();
    let plain = ok(&c2c(&["run", "--no-plan", path]));
    assert_eq!(ok(&c2c(&["run", path])), plain);
    assert_eq!(ok(&c2c(&["interp", path])), plain);
    let tuned = c2c_env(&["run", path], &[("C2_TUNE", "verbose"), ("C2_MEM", "1")]);
    assert_eq!(ok(&tuned), plain);
    let report = stderr(&tuned);
    assert!(report.contains("c2 tune: M<=512 N<=256 K<=256 -> MC"), "{report}");
    assert!(report.contains("c2 memory: peak") && report.contains("reused"), "{report}");
}
