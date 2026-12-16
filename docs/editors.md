# Editor support

Everything lives in [`editors/`](../editors/). All of it relies on three `c2c` commands:
`c2c check file.c2` (fast type-check, errors as `file:line:col: error: ...`),
`c2c fmt -` (format standard input) and `c2c fmt file.c2`.

## Visual Studio Code

[`editors/vscode`](../editors/vscode/) has highlighting (including ```` ```c2 ```` blocks in
Markdown), format document / format on save, inline errors from `c2c check` on open and
save, and a `$c2c` problem matcher for tasks. Install: see its
[README](../editors/vscode/README.md).

## Vim and Neovim

```vim
" in ~/.vimrc or init.vim (or use your plugin manager with the editors/vim directory)
set runtimepath^=/path/to/c-slash-slash/editors/vim
filetype plugin indent on
syntax on
```

You get `.c2` detection, highlighting, 4-space indentation, `gq` formatting through
`c2c fmt -`, and `:make` running `c2c check %` with errors in the quickfix list (`:copen`).

## Other editors

* **Sublime Text, Zed, JetBrains IDEs, Shiki, Helix (via grammar import), ...:** use the
  TextMate grammar `editors/vscode/syntaxes/c2.tmLanguage.json`.
* **Anything that can run a command on save:** run `c2c check <file>` and parse
  `^(.*\.c2):(\d+):(\d+): (error|warning): (.*)$`; format with `c2c fmt -`.
* **GitHub:** `.gitattributes` maps `*.c2` to Rust highlighting (the closest built-in
  grammar) until C// has its own Linguist entry.
