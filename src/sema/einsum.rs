//! `einsum` specs: parsing, validation and the pairwise contraction plan shared by the
//! type checker, code generation, the interpreter and autodiff, so both backends contract
//! (and round) in the same order.
//!
//! `einsum("bij,bjk->bik", a, b)` names every axis with one letter. Operands are
//! contracted left to right; each step keeps only the labels still needed by later
//! operands or the output. Within a step, labels are classified as
//!
//! - batch (`a`, `b` and output), m (`a` and output), n (`b` and output),
//! - k (`a` and `b`, summed by the matrix product),
//! - `a`-only / `b`-only (summed before the product).

/// A parsed spec: one label string per operand and the output labels.
#[derive(Clone, Debug, PartialEq)]
pub struct Spec {
    pub inputs: Vec<String>,
    pub output: String,
}

/// One pairwise contraction: `a` and `b` (empty when there is one operand) into `out`.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub a: String,
    pub b: String,
    pub out: String,
}

impl Spec {
    /// Parses `spec` for operands of the given ranks.
    pub fn parse(spec: &str, ranks: &[usize]) -> Result<Spec, String> {
        let s: String = spec.chars().filter(|c| !c.is_whitespace()).collect();
        if s.contains("...") {
            return Err("einsum `...` is not supported: name every axis with a letter".into());
        }
        let (lhs, out) = match s.split_once("->") {
            Some((l, o)) => (l.to_string(), Some(o.to_string())),
            None => (s.clone(), None),
        };
        let inputs: Vec<String> = lhs.split(',').map(str::to_string).collect();
        if inputs.len() != ranks.len() {
            return Err(format!("einsum spec `{spec}` names {} operands but {} were given", inputs.len(), ranks.len()));
        }
        for (i, (t, &r)) in inputs.iter().zip(ranks).enumerate() {
            if let Some(c) = t.chars().find(|c| !c.is_ascii_alphabetic()) {
                return Err(format!("einsum labels are letters, found `{c}` in `{spec}`"));
            }
            if t.len() != r {
                return Err(format!("einsum operand {} has rank {r} but `{t}` names {} axes", i + 1, t.len()));
            }
            if let Some(c) = repeated(t) {
                return Err(format!("einsum label `{c}` repeats within `{t}` (diagonals are not supported)"));
            }
        }
        let output = match out {
            Some(o) => {
                if let Some(c) = o.chars().find(|c| !c.is_ascii_alphabetic()) {
                    return Err(format!("einsum labels are letters, found `{c}` in `{spec}`"));
                }
                if let Some(c) = repeated(&o) {
                    return Err(format!("einsum output label `{c}` repeats"));
                }
                if let Some(c) = o.chars().find(|c| !inputs.iter().any(|t| t.contains(*c))) {
                    return Err(format!("einsum output label `{c}` is not an axis of any operand"));
                }
                o
            }
            // Implicit output: labels that appear once, alphabetically (as numpy).
            None => {
                let mut once: Vec<char> = lhs.chars().filter(|&c| c != ',' && lhs.matches(c).count() == 1).collect();
                once.sort_unstable();
                once.into_iter().collect()
            }
        };
        Ok(Spec { inputs, output })
    }

    /// The pairwise steps, left to right.
    pub fn steps(&self) -> Vec<Step> {
        if self.inputs.len() == 1 {
            return vec![Step { a: self.inputs[0].clone(), b: String::new(), out: self.output.clone() }];
        }
        let mut cur = self.inputs[0].clone();
        let mut steps = Vec::new();
        for i in 1..self.inputs.len() {
            let b = self.inputs[i].clone();
            let out = if i + 1 == self.inputs.len() {
                self.output.clone()
            } else {
                let later: String = self.inputs[i + 1..].concat() + &self.output;
                let mut keep = String::new();
                for c in cur.chars().chain(b.chars()) {
                    if later.contains(c) && !keep.contains(c) {
                        keep.push(c);
                    }
                }
                keep
            };
            steps.push(Step { a: cur, b, out: out.clone() });
            cur = out;
        }
        steps
    }

    /// The spec of the derivative with respect to operand `i`: the output adjoint first,
    /// then the other operands. When `i` has a label found nowhere else, a tensor of ones
    /// shaped like operand `i` is appended (`true`) to supply that axis.
    pub fn adjoint(&self, i: usize) -> (String, bool) {
        let target = &self.inputs[i];
        let mut terms = vec![self.output.clone()];
        for (j, t) in self.inputs.iter().enumerate() {
            if j != i {
                terms.push(t.clone());
            }
        }
        let known: String = terms.concat();
        let ones = target.chars().any(|c| !known.contains(c));
        if ones {
            terms.push(target.clone());
        }
        (format!("{}->{target}", terms.join(",")), ones)
    }

    pub fn text(&self) -> String {
        format!("{}->{}", self.inputs.join(","), self.output)
    }
}

impl Step {
    /// (batch, m, n, k, a-only, b-only) labels; batch, m and n follow the output order.
    pub fn classes(&self) -> [String; 6] {
        let (a, b, o) = (&self.a, &self.b, &self.out);
        let pick = |src: &str, f: &dyn Fn(char) -> bool| -> String { src.chars().filter(|&c| f(c)).collect() };
        [
            pick(o, &|c| a.contains(c) && b.contains(c)),
            pick(o, &|c| a.contains(c) && !b.contains(c)),
            pick(o, &|c| b.contains(c) && !a.contains(c)),
            pick(a, &|c| b.contains(c) && !o.contains(c)),
            pick(a, &|c| !b.contains(c) && !o.contains(c)),
            pick(b, &|c| !a.contains(c) && !o.contains(c)),
        ]
    }
}

fn repeated(t: &str) -> Option<char> {
    t.chars().find(|&c| t.matches(c).count() > 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_plans() {
        let s = Spec::parse("bij, bjk -> bik", &[3, 3]).unwrap();
        assert_eq!(s.text(), "bij,bjk->bik");
        let st = s.steps();
        assert_eq!(st.len(), 1);
        assert_eq!(st[0].classes(), ["b".into(), "i".into(), "k".into(), "j".into(), String::new(), String::new()]);
        assert_eq!(Spec::parse("ij,jk", &[2, 2]).unwrap().output, "ik");
        let three = Spec::parse("ij,jk,kl->il", &[2, 2, 2]).unwrap().steps();
        assert_eq!(three[0].out, "ik");
        assert_eq!(three[1], Step { a: "ik".into(), b: "kl".into(), out: "il".into() });
        assert_eq!(Spec::parse("ij,jk->ik", &[2, 2]).unwrap().adjoint(0), ("ik,jk->ij".into(), false));
        assert_eq!(Spec::parse("ij->j", &[2]).unwrap().adjoint(0), ("j,ij->ij".into(), true));
        assert!(Spec::parse("ii->i", &[2]).unwrap_err().contains("repeats"));
        assert!(Spec::parse("ij->k", &[2]).unwrap_err().contains("not an axis"));
        assert!(Spec::parse("ijk->i", &[2]).unwrap_err().contains("rank 2"));
        assert!(Spec::parse("ij,jk->ik", &[2]).unwrap_err().contains("2 operands"));
    }
}
