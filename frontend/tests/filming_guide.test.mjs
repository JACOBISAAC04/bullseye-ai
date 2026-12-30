import test from "node:test";
import assert from "node:assert/strict";

import { FILMING_GUIDE_TITLE, FILMING_TIPS } from "../src/filming_guide.js";

test("filming guide has unique ids and non-empty text", () => {
  assert.ok(FILMING_GUIDE_TITLE.length > 0);
  const ids = FILMING_TIPS.map(item => item.id);
  assert.equal(new Set(ids).size, ids.length);
  for (const item of FILMING_TIPS) {
    assert.ok(item.tip.trim().length > 0);
    assert.ok(item.why.trim().length > 0);
  }
});

test("filming guide covers the diagnosed failure causes", () => {
  const text = FILMING_TIPS.map(item => item.tip).join(" ");
  assert.match(text, /side/);
  assert.match(text, /whole hoop/);
  assert.match(text, /720p/);
  assert.match(text, /30 frames per second/);
  assert.match(text, /window or the sky/);
  assert.match(text, /orange/);
});

test("filming guide is frozen", () => {
  assert.ok(Object.isFrozen(FILMING_TIPS));
  assert.ok(FILMING_TIPS.every(item => Object.isFrozen(item)));
});
