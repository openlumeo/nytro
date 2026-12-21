"use strict";

const vscode = require("vscode");
const { LanguageClient, TransportKind } = require("vscode-languageclient/node");

let client;

/**
 * Activates the PyRattle Language Server (`pyrattle lsp`) for Python files.
 * Provides live Z3 concrete counterexamples, TCB-certified Hover/CodeLens badges,
 * and 1-click CEGIS Quick Fixes directly inside VS Code and Cursor.
 */
function activate(context) {
  const cfg = vscode.workspace.getConfiguration("pyrattle");
  const cmd = cfg.get("executable", "pyrattle");

  const serverOptions = {
    command: cmd,
    args: ["lsp"],
    transport: TransportKind.stdio,
  };

  const clientOptions = {
    documentSelector: [{ scheme: "file", language: "python" }],
    synchronize: {
      fileEvents: vscode.workspace.createFileSystemWatcher("**/*.py"),
    },
  };

  context.subscriptions.push(
    vscode.commands.registerCommand("pyrattle.noop", () => {})
  );

  client = new LanguageClient(
    "pyrattle",
    "PyRattle Formal Verification",
    serverOptions,
    clientOptions
  );

  client.start();
}

function deactivate() {
  if (!client) {
    return undefined;
  }
  return client.stop();
}

module.exports = { activate, deactivate };
