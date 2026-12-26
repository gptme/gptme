import assert from "node:assert/strict";
import { test, type TestContext } from "node:test";
import { createPlayer, typedLengths } from "./scrollback.ts";

test("types across text nodes in order", () => {
  assert.deepEqual(typedLengths([5, 1, 4], 0), [0, 0, 0]);
  assert.deepEqual(typedLengths([5, 1, 4], 3), [3, 0, 0]);
  assert.deepEqual(typedLengths([5, 1, 4], 7), [5, 1, 1]);
});

test("never shows more than there is", () => {
  assert.deepEqual(typedLengths([5, 1, 4], 99), [5, 1, 4]);
  assert.deepEqual(typedLengths([5, 1, 4], -1), [0, 0, 0]);
  assert.deepEqual(typedLengths([], 3), []);
});

function setup(t: TestContext) {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const state = { on: true, steps: 0 };
  const update = createPlayer(() => state.on, () => ((state.steps += 1), 100), 50);
  return { state, update, wait: (ms: number) => t.mock.timers.tick(ms) };
}

test("plays step by step", (t) => {
  const { state, update, wait } = setup(t);
  update();
  assert.equal(state.steps, 0);
  wait(50);
  assert.equal(state.steps, 1);
  wait(100);
  wait(100);
  assert.equal(state.steps, 3);
});

test("holds when interrupted and resumes where it left off", (t) => {
  const { state, update, wait } = setup(t);
  update();
  wait(50);
  state.on = false;
  update();
  for (let i = 0; i < 10; i++) wait(100);
  assert.equal(state.steps, 1);
  state.on = true;
  update();
  wait(50);
  assert.equal(state.steps, 2);
});

test("stops at the next step if nobody reported the change", (t) => {
  const { state, update, wait } = setup(t);
  update();
  wait(50);
  state.on = false;
  for (let i = 0; i < 10; i++) wait(100);
  assert.equal(state.steps, 1);
});

test("repeated updates never start a second timer", (t) => {
  const { state, update, wait } = setup(t);
  for (let i = 0; i < 5; i++) update();
  wait(50);
  assert.equal(state.steps, 1);
  for (let i = 0; i < 5; i++) update();
  wait(100);
  assert.equal(state.steps, 2);
});
