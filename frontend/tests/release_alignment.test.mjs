
import test from "node:test";
import assert from "node:assert/strict";

import {
  releaseAlignment
} from "../src/analysis.js";

test("aligns releases using independent FPS", () => {
  const result = releaseAlignment(
    40,
    29.97002997002997,
    377,
    29.932163088327854
  );

  assert.ok(result);
  assert.ok(
    Math.abs(result.playerSeconds - 1.334667) < 0.001
  );
  assert.ok(
    Math.abs(result.referenceSeconds - 12.595) < 0.01
  );
  assert.ok(
    Math.abs(
      result.offsetSeconds -
      (result.referenceSeconds - result.playerSeconds)
    ) < 1e-10
  );
});

test("rejects missing or invalid FPS", () => {
  assert.equal(
    releaseAlignment(40, null, 377, 30),
    null
  );
  assert.equal(
    releaseAlignment(40, 0, 377, 30),
    null
  );
  assert.equal(
    releaseAlignment(40, NaN, 377, 30),
    null
  );
  assert.equal(
    releaseAlignment(40, 30, 377, Infinity),
    null
  );
});

test("rejects invalid release frames", () => {
  assert.equal(
    releaseAlignment(-1, 30, 377, 30),
    null
  );
  assert.equal(
    releaseAlignment(40.5, 30, 377, 30),
    null
  );
  assert.equal(
    releaseAlignment(null, 30, 377, 30),
    null
  );
});

test("allows valid frame zero", () => {
  const result = releaseAlignment(0, 30, 0, 25);
  assert.equal(result.playerSeconds, 0);
  assert.equal(result.referenceSeconds, 0);
  assert.equal(result.offsetSeconds, 0);
});
