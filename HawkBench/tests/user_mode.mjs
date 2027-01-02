// Run with node --test HawkBench/tests/user_mode.mjs (Node 22.7+).
import { test } from "node:test";
import assert from "node:assert/strict";
import { user } from "../ui/js/user_mode.js";

function fixture(t) {
  t.mock.method(globalThis, "setInterval", () => 0);
  const s = {
    mode: 0, tab: 0, live: true, side: 0, human: 0, local: true,
    line: { moves: ["e2e4", "c7c5"] }, ply: 2, displayedPly: 2,
    x: { fen: "view" }, full: { fen: "current", result: "*" },
    anchor: performance.now(), moveStart: performance.now(), elapsed: 0,
    branches: [], metrics: [], notes: [], timesByPly: [], history: [],
    count: [1, 1], times: [60000, 60000], turnBase: [60000, 60000],
    controls: [{ kind: 0, inc: 2000 }, { kind: 0, inc: 2000 }],
  };
  const searches = [];
  const A = {
    s, cfg: { index: 0 }, save() {}, listen() {}, go() {},
    uci: { stop() {}, connect() {}, search(...args) { searches.push(args); } },
    board: { draw() {}, clear() {} },
    call: async (cmd, { line }) => {
      if (cmd === "budget") return { go: "go wtime 60000 btime 60000" };
      assert.equal(cmd, "snapshot");
      return { fen: line.moves.join(" "), result: "*" };
    },
    show(mode, tab) {
      if (!play.leave(mode, tab)) return;
      s.mode = mode;
      s.tab = tab;
      play.enter();
    },
  };
  const play = user(A);
  return { A, s, play, searches };
}

test("editor cancellation restores live board, selected ply and frozen clocks", t => {
  const { A, s, play } = fixture(t);
  const original = s.line;
  s.ply = 1;
  const clocks = s.times;
  A.show(0, 2);
  assert.equal(play.editorPosition(), "current");
  assert.equal(s.live, false);
  assert.equal(s.times, null);
  s.line.moves.pop();
  s.flip = true;
  play.cancelEditor();
  assert.equal(s.line, original);
  assert.equal(s.line.moves.length, 2);
  assert.equal(s.ply, 1);
  assert.equal(s.times, clocks);
  assert.equal(s.live, true);
});

test("analysis branches and notes cannot mutate a paused game", t => {
  const { A, s } = fixture(t);
  s.paused = true;
  A.show(0, 3);
  s.branches.push({ moves: [] });
  s.line.moves.push("g1f3");
  s.notes.push({});
  A.show(0, 1);
  A.show(0, 0);
  assert.deepEqual(s.line.moves, ["e2e4", "c7c5"]);
  assert.deepEqual(s.branches, []);
  assert.deepEqual(s.notes, []);
  assert.equal(s.paused, true);
});

test("pass and play alternates seats, increments and undoes exactly one ply", async t => {
  const { s, play, searches } = fixture(t);
  s.line.moves.push("g1f3");
  play.complete();
  assert.equal(s.human, 1);
  assert.deepEqual(s.times, [62000, 60000]);
  await play.undo();
  assert.equal(s.human, 0);
  assert.equal(s.side, 0);
  assert.equal(s.line.moves.length, 2);
  assert.deepEqual(s.times, [60000, 60000]);
  assert.deepEqual(searches, []);
});

test("switching to editor cancels a pending opponent budget request", async t => {
  const { A, s, play, searches } = fixture(t);
  s.local = false;
  s.human = 1;
  const pending = play.turn();
  A.show(0, 2);
  await pending;
  assert.equal(searches.length, 0);
  play.cancelEditor();
  await Promise.resolve();
  assert.equal(searches.length, 1);
});
