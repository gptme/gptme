import assert from "node:assert/strict";
import { test } from "node:test";
import { typedLengths } from "./scrollback.ts";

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
