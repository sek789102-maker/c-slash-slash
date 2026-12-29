//! A small TOML subset, enough for `c2.toml` and `c2.lock`: `[table]` headers,
//! `key = value` with strings, integers, booleans, string arrays and inline tables
//! of those, plus `#` comments; strings are basic (`"..."`, escapes `\n \t \" \\`) or
//! literal (`'...'`, no escapes). Errors carry the line number.

use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Str(String),
    Int(i64),
    Bool(bool),
    Array(Vec<Value>),
    Table(BTreeMap<String, Value>),
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
}

/// `table name → (key → value)`; top-level keys live in the table `""`.
pub type Document = BTreeMap<String, BTreeMap<String, Value>>;

pub fn parse(text: &str) -> Result<Document, String> {
    let mut doc = Document::new();
    let mut table = String::new();
    doc.insert(table.clone(), BTreeMap::new());
    for (n, raw) in text.lines().enumerate() {
        let err = |m: &str| format!("line {}: {m}", n + 1);
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('[') {
            let name = rest.strip_suffix(']').ok_or_else(|| err("expected `]`"))?.trim();
            if name.is_empty() || !name.chars().all(key_char) {
                return Err(err("invalid table name"));
            }
            table = name.to_string();
            doc.entry(table.clone()).or_default();
            continue;
        }
        let (key, value) = line.split_once('=').ok_or_else(|| err("expected `key = value`"))?;
        let key = unquote_key(key.trim()).ok_or_else(|| err("invalid key"))?;
        let mut p = ValueParser { s: value.trim().chars().collect(), i: 0 };
        let v = p.value().map_err(|m| err(&m))?;
        p.ws();
        if p.i != p.s.len() {
            return Err(err("unexpected text after value"));
        }
        if doc.get_mut(&table).expect("table").insert(key.clone(), v).is_some() {
            return Err(err(&format!("duplicate key `{key}`")));
        }
    }
    Ok(doc)
}

fn key_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')
}

fn unquote_key(k: &str) -> Option<String> {
    if let Some(inner) = k.strip_prefix('"').and_then(|r| r.strip_suffix('"')) {
        return Some(inner.to_string());
    }
    (!k.is_empty() && k.chars().all(key_char)).then(|| k.to_string())
}

/// Removes a `#` comment that is not inside a string.
fn strip_comment(line: &str) -> &str {
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (i, c) in line.char_indices() {
        match (quote, c) {
            (Some('"'), _) if escaped => escaped = false,
            (Some('"'), '\\') => escaped = true,
            (Some(q), c) if c == q => quote = None,
            (None, '"' | '\'') => quote = Some(c),
            (None, '#') => return &line[..i],
            _ => {}
        }
    }
    line
}

struct ValueParser {
    s: Vec<char>,
    i: usize,
}

impl ValueParser {
    fn ws(&mut self) {
        while self.s.get(self.i).is_some_and(|c| c.is_whitespace()) {
            self.i += 1;
        }
    }

    fn eat(&mut self, c: char) -> bool {
        self.ws();
        let hit = self.s.get(self.i) == Some(&c);
        self.i += usize::from(hit);
        hit
    }

    fn value(&mut self) -> Result<Value, String> {
        self.ws();
        match self.s.get(self.i) {
            Some('"') => self.string().map(Value::Str),
            Some('\'') => self.literal().map(Value::Str),
            Some('[') => {
                self.i += 1;
                let mut items = Vec::new();
                while !self.eat(']') {
                    items.push(self.value()?);
                    if !self.eat(',') {
                        return if self.eat(']') { Ok(Value::Array(items)) } else { Err("expected `,` or `]`".into()) };
                    }
                }
                Ok(Value::Array(items))
            }
            Some('{') => {
                self.i += 1;
                let mut t = BTreeMap::new();
                while !self.eat('}') {
                    self.ws();
                    let start = self.i;
                    while self.s.get(self.i).is_some_and(|c| key_char(*c)) {
                        self.i += 1;
                    }
                    let key: String = self.s[start..self.i].iter().collect();
                    if key.is_empty() || !self.eat('=') {
                        return Err("expected `key = value` in inline table".into());
                    }
                    t.insert(key, self.value()?);
                    if !self.eat(',') {
                        return if self.eat('}') { Ok(Value::Table(t)) } else { Err("expected `,` or `}`".into()) };
                    }
                }
                Ok(Value::Table(t))
            }
            Some(_) => {
                let start = self.i;
                while self.s.get(self.i).is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '+' | '_')) {
                    self.i += 1;
                }
                let word: String = self.s[start..self.i].iter().collect();
                match word.as_str() {
                    "true" => Ok(Value::Bool(true)),
                    "false" => Ok(Value::Bool(false)),
                    w => w.replace('_', "").parse().map(Value::Int).map_err(|_| format!("invalid value `{w}`")),
                }
            }
            None => Err("missing value".into()),
        }
    }

    fn string(&mut self) -> Result<String, String> {
        self.i += 1;
        let mut out = String::new();
        loop {
            match self.s.get(self.i) {
                None => return Err("unterminated string".into()),
                Some('"') => {
                    self.i += 1;
                    return Ok(out);
                }
                Some('\\') => {
                    let esc = self.s.get(self.i + 1).copied();
                    out.push(match esc {
                        Some('n') => '\n',
                        Some('t') => '\t',
                        Some(c @ ('"' | '\\')) => c,
                        _ => {
                            let shown = esc.map(|c| format!("\\{c}")).unwrap_or_else(|| "\\".into());
                            return Err(format!("unsupported escape `{shown}` (write paths with `/`, or in 'single quotes')"));
                        }
                    });
                    self.i += 2;
                }
                Some(c) => {
                    out.push(*c);
                    self.i += 1;
                }
            }
        }
    }

    /// A literal string `'...'`: no escapes (Windows paths).
    fn literal(&mut self) -> Result<String, String> {
        self.i += 1;
        let start = self.i;
        while let Some(c) = self.s.get(self.i) {
            match c {
                '\'' => {
                    let out = self.s[start..self.i].iter().collect();
                    self.i += 1;
                    return Ok(out);
                }
                '\n' => break,
                _ => self.i += 1,
            }
        }
        Err("unterminated string".into())
    }
}

/// Quotes a string for writing TOML.
pub fn quote(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_manifest_subset() {
        let doc = parse(
            "# c2.toml\n[package]\nname = \"demo\" # trailing\nversion = \"0.1.0\"\n\n[build]\nlibs = [\"m\", \"pthread\"]\nportable = true\nopt = 3\n\
             [dependencies]\ngeom = { path = \"../geom\" }\n\"x-y\" = { git = \"https://h/x#y\", rev = \"v1\" }\n",
        )
        .unwrap();
        assert_eq!(doc["package"]["name"], Value::Str("demo".into()));
        assert_eq!(doc["build"]["libs"], Value::Array(vec![Value::Str("m".into()), Value::Str("pthread".into())]));
        assert_eq!(doc["build"]["portable"], Value::Bool(true));
        assert_eq!(doc["build"]["opt"], Value::Int(3));
        let Value::Table(t) = &doc["dependencies"]["x-y"] else { panic!() };
        assert_eq!(t["git"].as_str(), Some("https://h/x#y"));
    }

    #[test]
    fn literal_strings_hold_windows_paths() {
        let doc = parse("[d]\na = { git = 'C:\\Users\\me\\nn#1', rev = \"v\\\"1#\" } # note\nb = '\\\\?\\C:\\x'\n").unwrap();
        let Value::Table(t) = &doc["d"]["a"] else { panic!() };
        assert_eq!(t["git"].as_str(), Some("C:\\Users\\me\\nn#1"));
        assert_eq!(t["rev"].as_str(), Some("v\"1#"));
        assert_eq!(doc["d"]["b"].as_str(), Some("\\\\?\\C:\\x"));
        let err = parse("[d]\na = \"C:\\Users\"\n").unwrap_err();
        assert!(err.contains("unsupported escape `\\U`") && err.contains("single quotes"), "{err}");
    }

    #[test]
    fn reports_line_numbers() {
        assert_eq!(parse("[package]\nname = \"a\"\nname = \"b\"").unwrap_err(), "line 3: duplicate key `name`");
        assert!(parse("x = [1, 2").unwrap_err().starts_with("line 1"));
        assert!(parse("x = \"open").unwrap_err().contains("unterminated"));
    }
}
