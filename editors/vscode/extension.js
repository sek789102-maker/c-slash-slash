// C// for VS Code: formatting (`c2c fmt -`) and diagnostics on save (`c2c check`).
// Plain JavaScript with no dependencies besides the VS Code API.
"use strict";
const vscode = require("vscode");
const { execFile } = require("child_process");
const path = require("path");

const ERROR = /^(.*\.c2):(\d+):(\d+):\s+(error|warning):\s+(.*)$/;

function compiler() {
    return vscode.workspace.getConfiguration("c2").get("path", "c2c");
}

/** Runs c2c; resolves with { code, stdout, stderr } (never rejects). */
function run(args, input, cwd) {
    return new Promise((resolve) => {
        const child = execFile(compiler(), args, { cwd, maxBuffer: 16 << 20 }, (err, stdout, stderr) => {
            if (err && err.code === "ENOENT") {
                vscode.window.showErrorMessage(`C//: cannot run '${compiler()}'. Set "c2.path" in settings.`);
            }
            resolve({ code: err ? err.code : 0, stdout, stderr });
        });
        if (input !== undefined) child.stdin.end(input);
    });
}

/** Parses `file:line:col: error: message` (+ `help:` lines) into diagnostics per file. */
function parseDiagnostics(stderr, cwd) {
    const byFile = new Map();
    let last = null;
    for (const line of stderr.split(/\r?\n/)) {
        const m = ERROR.exec(line);
        if (m) {
            const file = path.resolve(cwd, m[1]);
            const pos = new vscode.Position(Number(m[2]) - 1, Number(m[3]) - 1);
            const severity = m[4] === "error" ? vscode.DiagnosticSeverity.Error : vscode.DiagnosticSeverity.Warning;
            last = new vscode.Diagnostic(new vscode.Range(pos, pos.translate(0, 1)), m[5], severity);
            last.source = "c2c";
            if (!byFile.has(file)) byFile.set(file, []);
            byFile.get(file).push(last);
        } else if (last && /^(help|note):/.test(line)) {
            last.message += "\n" + line;
        }
    }
    return byFile;
}

function activate(context) {
    const diagnostics = vscode.languages.createDiagnosticCollection("c2");
    context.subscriptions.push(diagnostics);

    context.subscriptions.push(
        vscode.languages.registerDocumentFormattingEditProvider("c2", {
            async provideDocumentFormattingEdits(doc) {
                const res = await run(["fmt", "-"], doc.getText(), path.dirname(doc.fileName));
                if (res.code !== 0) return [];
                const all = new vscode.Range(doc.positionAt(0), doc.positionAt(doc.getText().length));
                return [vscode.TextEdit.replace(all, res.stdout)];
            },
        })
    );

    const check = async (doc) => {
        if (doc.languageId !== "c2" || doc.isUntitled) return;
        const cwd = path.dirname(doc.fileName);
        const res = await run(["check", doc.fileName], undefined, cwd);
        diagnostics.clear();
        for (const [file, list] of parseDiagnostics(res.stderr, cwd)) {
            diagnostics.set(vscode.Uri.file(file), list);
        }
    };
    context.subscriptions.push(vscode.workspace.onDidSaveTextDocument(check));
    context.subscriptions.push(vscode.workspace.onDidOpenTextDocument(check));
    context.subscriptions.push(
        vscode.workspace.onWillSaveTextDocument((e) => {
            if (e.document.languageId === "c2" && vscode.workspace.getConfiguration("c2").get("formatOnSave")) {
                e.waitUntil(vscode.commands.executeCommand("editor.action.formatDocument"));
            }
        })
    );
    vscode.workspace.textDocuments.forEach(check);
}

function deactivate() {}

module.exports = { activate, deactivate };
