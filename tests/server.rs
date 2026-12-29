//! The OpenAI-compatible server (examples/llm_server.c2 on std/openai.c2), driven over
//! real sockets, compiled and in the interpreter: both must answer byte for byte alike.

mod common;
use common::*;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{ChildStdout, Command, Stdio};
use std::time::Duration;

/// Starts the demo server answering `answers` requests; returns it, its stdout and port.
fn start(mode: &str, answers: usize) -> (std::process::Child, BufReader<ChildStdout>, u16) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_c2c"));
    cmd.args([mode, &example("llm_server.c2"), "--", "demo", "0", &answers.to_string()]);
    let mut child = cmd.stdout(Stdio::piped()).spawn().unwrap();
    let mut out = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    let port = loop {
        line.clear();
        assert!(out.read_line(&mut line).unwrap() > 0, "{mode}: the server exited before listening");
        if let Some(port) = line.trim().strip_prefix("openai: listening on port ") {
            break port.parse().unwrap();
        }
    };
    (child, out, port)
}

fn send(port: u16, request: &str) -> TcpStream {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(600))).unwrap();
    s.write_all(request.as_bytes()).unwrap();
    s
}

fn get(path: &str) -> String {
    format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n")
}

fn post(path: &str, body: &str) -> String {
    let n = body.len();
    format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\ncontent-length: {n}\r\n\r\n{body}")
}

fn response(mut s: TcpStream) -> String {
    let mut v = Vec::new();
    s.read_to_end(&mut v).unwrap();
    String::from_utf8(v).expect("responses are UTF-8")
}

/// The decoded JSON string after each `"key":` in `s`, concatenated.
fn strings(s: &str, key: &str) -> String {
    let pat = format!("\"{key}\":\"");
    let mut out = String::new();
    for (at, _) in s.match_indices(&pat) {
        let mut chars = s[at + pat.len()..].chars();
        while let Some(c) = chars.next() {
            match c {
                '"' => break,
                '\\' => match chars.next().unwrap() {
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let hex: String = chars.by_ref().take(4).collect();
                        out.push(char::from_u32(u32::from_str_radix(&hex, 16).unwrap()).unwrap());
                    }
                    c => out.push(c),
                },
                c => out.push(c),
            }
        }
    }
    out
}

/// One session: the model list, three requests in flight at once (sharing the batch),
/// an unknown path and a malformed body.
fn session(mode: &str) -> Vec<String> {
    let (mut child, mut out, port) = start(mode, 6);
    let models = response(send(port, &get("/v1/models")));
    let prompt = r#""prompt": "The quick", "max_tokens": 8, "temperature": 0"#;
    let a = send(port, &post("/v1/completions", &format!("{{{prompt}}}")));
    let b = send(port, &post("/v1/completions", &format!("{{{prompt}, \"stream\": true}}")));
    let json = r#"{"messages": [{"role": "user", "content": "JSON?"}], "max_tokens": 24, "temperature": 0, "response_format": {"type": "json_object"}}"#;
    let c = send(port, &post("/v1/chat/completions", json));
    let (a, b, c) = (response(a), response(b), response(c));
    let missing = response(send(port, &get("/nope")));
    let bad = response(send(port, &post("/v1/completions", "not json")));
    assert!(child.wait().unwrap().success(), "{mode}: the server failed");
    let mut rest = String::new();
    out.read_to_string(&mut rest).unwrap();
    assert_eq!(rest, "", "{mode}");
    vec![models, a, b, c, missing, bad]
}

#[test]
fn openai_server_compiled_and_interpreted() {
    let compiled = session("run");
    let [models, a, b, c, missing, bad] = &compiled[..] else { unreachable!() };
    assert!(models.starts_with("HTTP/1.1 200 OK\r\n") && models.contains(r#"{"id":"c2-demo","object":"model""#), "{models}");
    assert!(a.contains(r#""finish_reason":"length"}],"usage":{"prompt_tokens":"#) && a.contains(r#""completion_tokens":8,"#), "{a}");
    assert!(b.contains("Content-Type: text/event-stream") && b.ends_with("\n\ndata: [DONE]\n\n"), "{b}");
    assert!(b.matches("data: {").count() >= 2, "{b}");
    assert_eq!(strings(a, "text"), strings(b, "text"), "streamed text == the complete response");
    assert!(a.contains(r#""id":"cmpl-0""#) && b.contains(r#""id":"cmpl-1""#) && c.contains(r#""id":"chatcmpl-2""#));
    let content = strings(c, "content");
    let content = content.trim();
    assert!(content.starts_with('{') && content.ends_with('}') && c.contains(r#""finish_reason":"stop""#), "{c}");
    assert!(missing.starts_with("HTTP/1.1 404 Not Found\r\n") && bad.starts_with("HTTP/1.1 400 Bad Request\r\n"));
    assert_eq!(session("interp"), compiled, "the interpreter answers like the compiled server");
}
