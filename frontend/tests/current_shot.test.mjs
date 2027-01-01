import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { shotIndexAtTime, shotStartSeconds, videoTiming } from "../src/current_shot.js";

const shots = [{ start_frame: 31 }, { start_frame: 91 }];
const timing = { fps: 30, frameCount: 150 };

test("the card follows the video from shot to shot", () => {
  assert.equal(shotIndexAtTime(shots, 0, timing), 0);
  assert.equal(shotIndexAtTime(shots, 2.9, timing), 0);
  assert.equal(shotIndexAtTime(shots, 3.01, timing), 1);
  assert.equal(shotIndexAtTime(shots, 4.9, timing), 1);
});

test("replays after the main part leave the card alone", () => {
  assert.equal(shotIndexAtTime(shots, 5.1, timing), null);
});

test("older analyses without a frame rate do not follow the video", () => {
  const unknown = videoTiming({ shots });
  assert.deepEqual(unknown, { fps: null, frameCount: null });
  assert.equal(shotIndexAtTime(shots, 3, unknown), null);
  assert.equal(shotStartSeconds(shots[1], unknown), null);
});

test("timing is read from the input-quality block", () => {
  const metrics = { input_quality: { video: { fps: 29.97, frame_count: 400 } } };
  assert.deepEqual(videoTiming(metrics), { fps: 29.97, frameCount: 400 });
});

test("seeking to a shot shows that shot at any frame rate", () => {
  for (const fps of [23.976, 29.97, 30.000925, 59.94]) {
    const rate = { fps, frameCount: 150 };
    assert.equal(shotIndexAtTime(shots, shotStartSeconds(shots[1], rate), rate), 1);
  }
});

test("bad input never throws", () => {
  assert.equal(shotIndexAtTime([], 1, timing), null);
  assert.equal(shotIndexAtTime(null, 1, timing), null);
  assert.equal(shotIndexAtTime([{}], 1, timing), 0);
  assert.equal(shotStartSeconds({}, timing), null);
});

test("fonts are served by the site, not by a third party", () => {
  const css = readFileSync(new URL("../src/arena_night.css", import.meta.url), "utf8");
  assert.equal(/https?:\/\//.test(css), false);
  assert.match(css, /anton-latin-400-normal\.woff2/);
  assert.match(css, /inter-latin-wght-normal\.woff2/);
  assert.match(css, /jetbrains-mono-latin-wght-normal\.woff2/);
});
