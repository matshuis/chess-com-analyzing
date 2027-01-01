const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");

function element() {
  const classes = new Set();
  return {
    attributes: {},
    classList: {
      add: (...names) => names.forEach(name => classes.add(name)),
      remove: (...names) => names.forEach(name => classes.delete(name)),
      contains: name => classes.has(name),
      toggle(name, enabled) {
        if (enabled) classes.add(name);
        else classes.delete(name);
      },
    },
    setAttribute(name, value) { this.attributes[name] = value; },
    addEventListener() {},
  };
}

function setup() {
  const elements = new Map();
  const body = element();
  const context = vm.createContext({
    document: {
      body,
      getElementById(id) {
        if (!elements.has(id)) elements.set(id, element());
        return elements.get(id);
      },
      addEventListener() {},
    },
    console,
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../app.js"), "utf8"), context);
  return { body, elements, run: code => vm.runInContext(code, context) };
}

test("switching modes separates play from review and updates navigation state", () => {
  const { body, elements, run } = setup();
  run(`
    resetFreePlay = () => { state.selectedGameIdx = -1; };
    setAppMode("play");
  `);

  assert.equal(run("freePlayActive()"), true);
  assert.equal(body.classList.contains("play-mode"), true);
  assert.equal(elements.get("btn-play-mode").attributes["aria-pressed"], "true");
  assert.equal(elements.get("btn-review-mode").attributes["aria-pressed"], "false");

  run('setAppMode("review")');
  assert.equal(run("freePlayActive()"), false);
  assert.equal(body.classList.contains("review-mode"), true);
  assert.equal(elements.get("btn-review-mode").attributes["aria-pressed"], "true");
});

test("returning to review restores the previously selected game", () => {
  const { run } = setup();
  run(`
    let restoredGame = -1;
    state.games = [{}, {}];
    state.selectedGameIdx = 1;
    resetFreePlay = () => { state.selectedGameIdx = -1; };
    selectGame = (index) => {
      restoredGame = index;
      state.selectedGameIdx = index;
    };
    setAppMode("play");
    setAppMode("review");
  `);

  assert.equal(run("restoredGame"), 1);
  assert.equal(run("state.selectedGameIdx"), 1);
});

test("review page navigation separates game selection from game review", () => {
  const { body, run } = setup();

  run('setReviewPage("game")');
  assert.equal(body.classList.contains("game-selection"), false);

  run('setReviewPage("selection")');
  assert.equal(body.classList.contains("game-selection"), true);
});
