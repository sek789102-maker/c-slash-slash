//! `c2c interp --profile`: wall time per function, in the format of compiled programs'
//! `--profile` report (which also times tensor statements).

use crate::ast::FnDecl;
use crate::source::SourceMap;
use std::collections::HashMap;
use std::time::Instant;

#[derive(Default)]
pub struct Profiler<'p> {
    /// Calls, self seconds and total seconds per function.
    stats: HashMap<&'p str, (u64, f64, f64)>,
    decls: HashMap<&'p str, &'p FnDecl>,
    /// Start and time spent in nested calls, per active call.
    stack: Vec<(Instant, f64)>,
}

impl<'p> Profiler<'p> {
    pub fn enter(&mut self) {
        self.stack.push((Instant::now(), 0.0));
    }

    pub fn leave(&mut self, f: &'p FnDecl) {
        let Some((start, child)) = self.stack.pop() else { return };
        let el = start.elapsed().as_secs_f64();
        let s = self.stats.entry(f.name.as_str()).or_default();
        s.0 += 1;
        s.1 += el - child;
        s.2 += el;
        self.decls.insert(f.name.as_str(), f);
        if let Some(top) = self.stack.last_mut() {
            top.1 += el;
        }
    }

    /// The report; `main` is the time of the whole program.
    pub fn report(&self, sources: &SourceMap, main: f64) -> String {
        let mut rows: Vec<(String, (u64, f64, f64))> = self
            .stats
            .iter()
            .map(|(n, s)| {
                let f = self.decls[n];
                (format!("{n} ({}:{})", sources.path(f.span.file), f.span.line), *s)
            })
            .collect();
        let inside: f64 = rows.iter().map(|r| r.1 .1).sum();
        rows.push(("main".into(), (1, (main - inside).max(0.0), main)));
        rows.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
        let all: f64 = rows.iter().map(|r| r.1 .1).sum();
        let mut out = String::from("\nc2 profile (wall time; self excludes the timed regions inside):\n");
        out += &format!("{:>10} {:>10} {:>6} {:>10}  where\n", "self ms", "total ms", "self%", "calls");
        for (name, (calls, own, total)) in rows.iter().take(40) {
            let pct = if all > 0.0 { 100.0 * own / all } else { 0.0 };
            out += &format!("{:>10.2} {:>10.2} {:>5.1}% {:>10}  {name}\n", own * 1e3, total * 1e3, pct, calls);
        }
        out
    }
}
