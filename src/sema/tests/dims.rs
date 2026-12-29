use super::{fails, passes};

const LINEAR: &str = "fn linear(x: &tensor<f32, [B, I]>, w: &tensor<f32, [I, O]>) -> tensor<f32, [B, O]> { return x @ w; } ";

#[test]
fn names_bind_at_calls_and_flow_into_results() {
    passes(&format!("{LINEAR} fn two(x: &tensor<f32, [N, D]>, a: &tensor<f32, [D, H]>, b: &tensor<f32, [H, C]>) -> tensor<f32, [N, C]> {{ let h: tensor<f32, [N, H]> = linear(x, a); return linear(h, b); }}"));
    passes(&format!("{LINEAR} let x: tensor<f32, [?, ?]> = zeros(2, 3); let w: tensor<f32, [3, 4]> = zeros(3, 4); let y: tensor<f32, [?, 4]> = linear(x, w);"));
    // The result has the caller's static sizes.
    fails(&format!("{LINEAR} let x: tensor<f32, [2, 3]> = zeros(2, 3); let w: tensor<f32, [3, 4]> = zeros(3, 4); let y: tensor<f32, [?, 5]> = linear(x, w);"), "type mismatch");
}

#[test]
fn mismatched_names_are_compile_errors() {
    fails(&format!("{LINEAR} fn bad(x: &tensor<f32, [N, D]>, w: &tensor<f32, [H, C]>) -> tensor<f32, [N, C]> {{ return linear(x, w); }}"), "dimension `I` of `linear` is `D` in an earlier argument but `H` here");
    fails(&format!("{LINEAR} let x: tensor<f32, [2, 3]> = zeros(2, 3); let w: tensor<f32, [4, 4]> = zeros(4, 4); let y = linear(x, w);"), "is `3` in an earlier argument but `4` here");
    fails(
        "fn f(x: &tensor<f32, [N, D]>, w: &tensor<f32, [H, C]>) { let y = x @ w; }",
        "matmul shape mismatch",
    );
    fails(
        "fn f(x: &tensor<f32, [N, D]>, y: &tensor<f32, [N, H]>) { let z = x + y; }",
        "cannot be broadcast",
    );
    fails(
        "fn f(x: &tensor<f32, [N, D]>) -> tensor<f32, [D, N]> { return clone(x); }",
        "type mismatch",
    );
}

#[test]
fn names_need_a_signature() {
    fails(
        "let x: tensor<f32, [N]> = zeros(3);",
        "unknown constant or dimension `N`",
    );
    fails(
        "fn f(x: &tensor<f32, [N]>) { let y: tensor<f32, [M]> = zeros(3); }",
        "unknown constant or dimension `M`",
    );
    passes("const N = 4; let x: tensor<f32, [N]> = zeros(4);");
    passes(
        "fn f(x: &tensor<f32, [N]>) -> f32 { let y: tensor<f32, [N]> = x * 2.0; return sum(y); }",
    );
}
