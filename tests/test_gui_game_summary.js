const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");

function element(tagName = "div") {
  const attributes = new Map();
  return {
    tagName,
    attributes,
    children: [],
    classList: { toggle() {} },
    addEventListener() {},
    appendChild(child) { this.children.push(child); },
    replaceChildren() { this.children = []; },
    setAttribute(name, value) { attributes.set(name, value); },
    toggleAttribute(name, force) {
      if (force) attributes.set(name, "");
      else attributes.delete(name);
    },
  };
}

function setup() {
  const elements = new Map();
  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, element());
      return elements.get(id);
    },
    createElementNS(_namespace, tagName) { return element(tagName); },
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
    [summary.white.blunders, summary.white.mistakes, summary.white.inaccuracies, summary.white.good, summary.white.brilliant],
    [1, 0, 0, 1, 0],
  );
  assert.deepEqual(
    [summary.black.blunders, summary.black.mistakes, summary.black.inaccuracies, summary.black.good, summary.black.brilliant],
    [0, 1, 0, 0, 1],
  );
  for (const side of ["white", "black"]) {
    assert.ok(summary[side].accuracy >= 0 && summary[side].accuracy <= 100);
  }
});

test("per-move analysis includes Stockfish's choice, line, and largest swing", () => {
  const run = setup();
  const report = run(`
    const positions = [];
    for (const sideToMove of ["w", "b", "w", "b", "w"]) {
      const position = initialPosition();
      position.sideToMove = sideToMove;
      positions.push(position);
    }
    summarizeEngineScores(
      positions,
      [300, 50, 200, -180, 130],
      ["e2e4", "e7e5", "b2b3", "a7a6"],
      ["a2a3", "a7a6", "b2b3", "a7a6"],
      [["e2e4", "e7e5"], ["e7e5"], ["b2b3"], ["a7a6"]],
      [],
      ["a3", "a6", "b3", "a6"],
    );
  `);

  assert.equal(report.moves[0].playedSan, "a3");
  assert.equal(report.moves[0].bestMove, "e2e4");
  assert.deepEqual(Array.from(report.moves[0].principalVariation), ["e2e4", "e7e5"]);
  assert.equal(report.moves[0].category, "Blunder");
  assert.equal(report.keyMomentIndex, 0);
  assert.equal(report.positions[1].whiteScore, -50);
});

test("mate evaluations preserve the winner and distinguish a terminal mate", () => {
  const run = setup();
  const result = run(`
    const positions = [initialPosition(), initialPosition(), initialPosition()];
    positions[0].sideToMove = "w";
    positions[1].sideToMove = "b";
    positions[2].sideToMove = "w";
    const report = summarizeEngineScores(
      positions,
      [99_700, -100_000, -100_000],
      ["e2e4", "e7e5"],
      ["e2e4", "e7e5"],
      [],
      [3, 0, 0],
    );
    ({
      alert: report.mateAlert,
      delivery: formatMateScore(3, "w"),
      terminal: formatMateScore(0, "w"),
    });
  `);

  assert.equal(result.alert.winner, "White");
  assert.equal(result.alert.mate, 3);
  assert.equal(result.delivery, "Mate in 3 for White");
  assert.equal(result.terminal, "Checkmate for Black");
});

test("evaluation chart is unhidden after positions are rendered", () => {
  const run = setup();
  run('renderEvaluationChart({ positions: [{ whiteScore: 25 }], moves: [] })');
  const chart = run('document.getElementById("evaluation-chart")');

  assert.equal(chart.attributes.has("hidden"), false);
  assert.ok(chart.children.some(child => child.tagName === "polyline"));
  run('renderEvaluationChart({ positions: [], moves: [] })');
  assert.equal(chart.attributes.has("hidden"), true);
});

test("50-to-99 centipawn losses become navigable defining inaccuracies", () => {
  const run = setup();
  const summary = run(`
    const positions = [initialPosition(), initialPosition()];
    positions[0].sideToMove = "w";
    positions[1].sideToMove = "b";
    summarizeEngineScores(positions, [100, -25], ["e2e4"], ["a2a3"]);
  `);

  assert.equal(summary.white.inaccuracies, 1);
  assert.equal(summary.moves[0].category, "Inaccuracy");
  assert.equal(summary.definingMoments.length, 1);
  assert.equal(summary.definingMoments[0].ply, 1);
});

test("adjacent defining moments are found in move order without wrapping", () => {
  const run = setup();
  const result = run(`
    activeGameAnalysis = {
      definingMoments: [{ ply: 2 }, { ply: 5 }, { ply: 9 }],
    };
    state.ply = 5;
    ({
      previous: adjacentDefiningMoment(-1).ply,
      next: adjacentDefiningMoment(1).ply,
    });
  `);

  assert.equal(result.previous, 2);
  assert.equal(result.next, 9);
});
