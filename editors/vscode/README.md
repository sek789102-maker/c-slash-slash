# C// for Visual Studio Code

* Syntax highlighting for `.c2` files and for ```` ```c2 ```` blocks in Markdown
* Format document / format on save with `c2c fmt` (setting `c2.formatOnSave`)
* Errors and hints from `c2c check` on open and save, shown inline
* `$c2c` problem matcher for tasks that run `c2c build` / `c2c run`

## Install from source

```sh
cd editors/vscode
npx @vscode/vsce package          # creates c-slash-slash-0.4.0.vsix
code --install-extension c-slash-slash-0.4.0.vsix
```

Or copy (or symlink) this folder to `~/.vscode/extensions/c-slash-slash`. The extension
calls `c2c` from `PATH`; set `"c2.path"` to use another binary.

Example `.vscode/tasks.json`:

```json
{
  "version": "2.0.0",
  "tasks": [
    { "label": "c2c run", "type": "shell", "command": "c2c run ${file}", "problemMatcher": "$c2c" }
  ]
}
```

The grammar (`syntaxes/c2.tmLanguage.json`) is a standard TextMate grammar, so it also
works in Sublime Text, Zed, JetBrains IDEs (TextMate bundles), Shiki and other tools.
