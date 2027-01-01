const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");

function setup() {
  const elements = new Map();
  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, { classList: { toggle() {} }, addEventListener() {} });
      return elements.get(id);
    },
    body: { classList: { toggle() {} } },
    addEventListener() {},
  };
  const context = vm.createContext({ document, console });
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../app.js"), "utf8"), context);
  return code => vm.runInContext(code, context);
}

test("engine scores produce separate per-side accuracy and move counts", () => {
  const run = setup();
  const summary = run(`
    const positions = [];
    for (const sideToMove of ["w", "b", "w", "b", "w"]) {
      const position = initialPosition();
      position.sideToMove = sideToMove;
      positions.push(position);
    }
    positions[1].lastMove = { from: 8, to: 16 };
    positions[2].lastMove = { from: 48, to: 40 };
    positions[3].lastMove = { from: 9, to: 17 };
    positions[4].lastMove = { from: 48, to: 40 };
    positions[4].board[57] = "";
    summarizeEngineScores(
      positions,
      [300, 50, 200, -180, 130],
      ["a2a3", "a7a6", "b2b3", "a7a6"],
      ["a2a3", "a7a6", "b2b3", "a7a6"],
    );
  `);

  assert.deepEqual(
    [summary.white.blunders, summary.white.mistakes, summary.white.good, summary.white.brilliant],
    [1, 0, 1, 0],
  );
  assert.deepEqual(
    [summary.black.blunders, summary.black.mistakes, summary.black.good, summary.black.brilliant],
    [0, 1, 0, 1],
  );
  for (const side of ["white", "black"]) {
    assert.ok(summary[side].accuracy >= 0 && summary[side].accuracy <= 100);
  }
});
