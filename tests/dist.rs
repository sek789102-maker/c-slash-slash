//! std/dist across real processes: examples/data_parallel.c2 trained by a ring of
//! compiled ranks and by a ring of interpreted ranks must match single-process training.

mod common;
use common::*;
use std::process::{Command, Stdio};

/// A base port unlikely to collide with another test run on this machine.
fn base_port(offset: u32) -> String {
    (30000 + (std::process::id() * 7 + offset) % 25000).to_string()
}

/// Runs `world` ranks of the example; returns rank 0's output.
fn ring(mode: &str, world: usize, port: &str) -> String {
    let mut ranks: Vec<_> = (0..world)
        .map(|rank| {
            Command::new(env!("CARGO_BIN_EXE_c2c"))
                .args([mode, &example("data_parallel.c2"), "--", &rank.to_string(), &world.to_string(), port])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    let mut first = String::new();
    for (rank, child) in ranks.drain(..).enumerate() {
        let out = child.wait_with_output().unwrap();
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(out.status.success(), "{mode} rank {rank} failed:\n{text}{}", String::from_utf8_lossy(&out.stderr));
        if rank == 0 {
            first = text;
        } else {
            assert_eq!(text, "", "only rank 0 prints");
        }
    }
    first
}

fn expected(world: usize) -> String {
    format!(
        "ranks: {world} loss below 0.05: true\nmatches single-process training: true\nall ranks hold identical weights: true\n"
    )
}

#[test]
fn compiled_ranks_match_single_process_training() {
    assert_eq!(ring("run", 3, &base_port(0)), expected(3));
}

#[test]
fn interpreted_ranks_match_single_process_training() {
    assert_eq!(ring("interp", 2, &base_port(500)), expected(2));
}
