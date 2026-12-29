//! System builtins in the interpreter: program arguments and TCP sockets over
//! `std::net`. Handles are indices into `Interp::net`, the lowest free one reused, as in
//! the compiled runtime; timeouts are in milliseconds (-1 waits forever).

use super::value::{Scalar, Tensor, Value};
use super::{fail, Interp, R};
use crate::ast::Expr;
use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::rc::Rc;
use std::time::{Duration, Instant};

pub(super) enum Sock {
    Listener(TcpListener),
    Stream(TcpStream, bool),
}

fn host(h: &str) -> &str {
    if h == "localhost" {
        "127.0.0.1"
    } else {
        h
    }
}

fn bytes_value(b: &[u8]) -> Value {
    Value::T(Tensor::from_vec(vec![b.len()], b.iter().map(|x| Scalar::I(*x as i64)).collect()))
}

impl<'p> Interp<'p> {
    fn net_add(&mut self, s: Sock) -> i64 {
        match self.net.iter().position(Option::is_none) {
            Some(i) => {
                self.net[i] = Some(s);
                i as i64
            }
            None => {
                self.net.push(Some(s));
                self.net.len() as i64 - 1
            }
        }
    }

    fn net_slot(&mut self, h: i64) -> Option<&mut Sock> {
        usize::try_from(h).ok().and_then(|i| self.net.get_mut(i)).and_then(Option::as_mut)
    }

    fn accept(&mut self, h: i64, ms: i64) -> R<i64> {
        let Some(Sock::Listener(l)) = self.net_slot(h) else { return Ok(-1) };
        let l = l.try_clone().map_err(|e| super::Stop::Error(format!("socket: {e}"), None))?;
        let start = Instant::now();
        let _ = l.set_nonblocking(true);
        loop {
            match l.accept() {
                Ok((s, _)) => {
                    let _ = s.set_nonblocking(false);
                    let _ = s.set_nodelay(true);
                    return Ok(self.net_add(Sock::Stream(s, false)));
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    if ms >= 0 && start.elapsed() >= Duration::from_millis(ms as u64) {
                        return Ok(-1);
                    }
                    self.tick()?;
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(_) => return Ok(-1),
            }
        }
    }

    fn read(&mut self, h: i64, max: i64, ms: i64) -> Vec<u8> {
        let Some(Sock::Stream(s, eof)) = self.net_slot(h) else { return Vec::new() };
        if *eof || max <= 0 {
            return Vec::new();
        }
        let mut buf = vec![0u8; max as usize];
        let got = if ms == 0 {
            let _ = s.set_nonblocking(true);
            let r = s.read(&mut buf);
            let _ = s.set_nonblocking(false);
            r
        } else {
            let _ = s.set_read_timeout(if ms < 0 { None } else { Some(Duration::from_millis(ms as u64)) });
            s.read(&mut buf)
        };
        match got {
            Ok(0) => {
                *eof = true;
                Vec::new()
            }
            Ok(n) => {
                buf.truncate(n);
                buf
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => Vec::new(),
            Err(_) => {
                *eof = true;
                Vec::new()
            }
        }
    }

    pub(super) fn sys_builtin(&mut self, name: &str, args: &'p [Expr]) -> R<Option<Value>> {
        if !crate::sema::SYS_BUILTINS.contains(&name) {
            return Ok(None);
        }
        let mut ints = Vec::new();
        let mut text = String::new();
        let mut data = Vec::new();
        for a in args {
            match self.eval(a)? {
                Value::Str(s) => text = s.to_string(),
                Value::S(s) => ints.push(s.i()),
                Value::T(t) => data = t.to_vec().iter().map(|s| s.i() as u8).collect(),
                _ => {}
            }
        }
        let int = |i: usize| ints.get(i).copied().unwrap_or(-1);
        let b = |x: bool| Value::S(Scalar::B(x));
        let i = |x: i64| Value::S(Scalar::I(x));
        Ok(Some(match name {
            "arg_count" => i(self.opts.args.len() as i64),
            "flush" => Value::Void,
            "sleep_ms" => {
                std::thread::sleep(std::time::Duration::from_millis(int(0).max(0) as u64));
                Value::Void
            }
            "arg" => {
                let a = usize::try_from(int(0)).ok().and_then(|k| self.opts.args.get(k)).cloned().unwrap_or_default();
                Value::Str(Rc::from(a.as_str()))
            }
            "tcp_listen" => match TcpListener::bind((host(&text), int(0) as u16)) {
                Ok(l) => i(self.net_add(Sock::Listener(l))),
                Err(_) => i(-1),
            },
            "tcp_connect" => match TcpStream::connect((host(&text), int(0) as u16)) {
                Ok(s) => {
                    let _ = s.set_nodelay(true);
                    i(self.net_add(Sock::Stream(s, false)))
                }
                Err(_) => i(-1),
            },
            "tcp_port" => i(match self.net_slot(int(0)) {
                Some(Sock::Listener(l)) => l.local_addr().map(|a| a.port() as i64).unwrap_or(-1),
                Some(Sock::Stream(s, _)) => s.local_addr().map(|a| a.port() as i64).unwrap_or(-1),
                None => -1,
            }),
            "tcp_accept" => i(self.accept(int(0), int(1))?),
            "tcp_read" => bytes_value(&self.read(int(0), int(1), int(2))),
            "tcp_write" => {
                b(match self.net_slot(int(0)) {
                    Some(Sock::Stream(s, _)) => s.write_all(&data).is_ok(),
                    _ => false,
                })
            }
            "tcp_eof" => b(match self.net_slot(int(0)) {
                Some(Sock::Stream(_, eof)) => *eof,
                Some(Sock::Listener(_)) => false,
                None => true,
            }),
            "tcp_close" => {
                if let Some(slot) = usize::try_from(int(0)).ok().and_then(|k| self.net.get_mut(k)) {
                    *slot = None;
                }
                Value::Void
            }
            _ => return fail(format!("unknown system builtin `{name}`")),
        }))
    }
}
