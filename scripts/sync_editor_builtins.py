#!/usr/bin/env python3
"""Rewrites the builtin-function lists of the VS Code and Vim grammars from the
compiler's sema tables (UNARY_MATH, SCALAR, ..., EXT_BUILTINS, AD_BUILTINS).
Run after adding a builtin; tests/docs.rs checks the grammars are complete."""
import pathlib, re

root = pathlib.Path(__file__).resolve().parent.parent
names = ["print"]
for path in sorted((root / "src/sema").rglob("*.rs")):
    text = path.read_text()
    for m in re.finditer(r"pub(?:\(crate\))? const ([A-Z_]+): &\[&str\] =\s*&?\[(.*?)\];|const ([A-Z_]+): &\[&str\] =\s*&?\[(.*?)\];", text, re.S):
        if (m.group(1) or m.group(3)) in ("SCALAR_TYPES", "KEYWORDS"):
            continue
        body = m.group(2) or m.group(4)
        for n in re.findall(r'"([A-Za-z_][A-Za-z0-9_]*)"', body):
            if n not in names:
                names.append(n)
order = ["print"] + [n for n in names if n != "print"]
tm = root / "editors/vscode/syntaxes/c2.tmLanguage.json"
s = tm.read_text()
s = re.sub(r'(\\\\b\()print\|[^)]*(\)\(\?=\\\\s\*\\\\\(\))', lambda m: m.group(1) + "|".join(order) + m.group(2), s, count=1)
tm.write_text(s)
vim = root / "editors/vim/syntax/c2.vim"
v = vim.read_text()
old = v.splitlines()
idx = next(i for i, l in enumerate(old) if l.startswith("syn keyword c2Builtin"))
lines = [l for l in old if not l.startswith("syn keyword c2Builtin")]
chunks = [order[i:i + 12] for i in range(0, len(order), 12)]
for k, c in enumerate(chunks):
    lines.insert(idx + k, "syn keyword c2Builtin     " + " ".join(c))
vim.write_text("\n".join(lines) + "\n")
print(f"{len(order)} builtins")
