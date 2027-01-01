import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { kinematicSequence } from "../src/analysis.js";
import { JOINT_COLORS, countParts, powerChainBars, shotGauges, stripPercent, videoCaption } from "../src/arena_results.js";

const observed = value => ({ state: "observed", value, unit: "degrees" });
const shot = {
  shot_number: 2, start_frame: 100,
  trajectory_2d: { release_angle_2d_degrees: 45 },
  mechanics: { metrics: {
    elbow_angle_release: observed(170), knee_angle_release: observed(160), hip_angle_release: observed(165)
  } }
};

test("three gauges at most, in a fixed order", () => {
  const gauges = shotGauges(shot);
  assert.deepEqual(gauges.map(item => item.key), ["ball_flight", "elbow_angle_release", "knee_angle_release"]);
  assert.equal(gauges[0].percent, 50);
  assert.equal(gauges[1].valueText, "170.0°");
});

test("an angle that was not observed gets no gauge", () => {
  const metrics = {
    elbow_angle_release: { state: "not_visible", value: 170 },
    knee_angle_release: { state: "observed", value: null },
    knee_angle_setup: observed(120)
  };
  const gauges = shotGauges({ trajectory_2d: { release_angle_2d_degrees: -3 }, mechanics: { metrics } });
  assert.deepEqual(gauges.map(item => item.key), ["knee_angle_setup"]);
  assert.deepEqual(shotGauges(undefined), []);
});

const peak = (seconds, speed) => ({ observed: true, seconds_from_release: seconds, degrees_per_second: speed });
const sequence = status => kinematicSequence({ kinematic_sequence: { status, verdict: "x", peaks: {
  knee: peak(-0.1, 200), hip: peak(-0.2, 400), shoulder: { observed: false, state: "no_clear_peak" },
  elbow: peak(-0.05, 300), wrist: peak(-0.3, 100)
} } });

test("bars start in the measured order, the wrist last", () => {
  const bars = powerChainBars(sequence("available"));
  const delay = Object.fromEntries(bars.map(bar => [bar.joint, bar.delay]));
  assert.equal(delay.hip, 0);
  assert.ok(delay.hip < delay.knee && delay.knee < delay.elbow && delay.elbow < delay.wrist);
  assert.equal(bars[0].percent, 50);
  assert.equal(bars[1].percent, 100);
  assert.equal(bars[2].percent, null);
});

test("below 60 fps all bars start together: no order is suggested", () => {
  const bars = powerChainBars(sequence("frame_rate_too_low"));
  assert.ok(bars.every(bar => bar.delay === 0));
  assert.deepEqual(powerChainBars(null), []);
});

test("the caption names the shot on screen and never a replayed one", () => {
  const shots = [{ shot_number: 1, start_frame: 1 }, shot];
  const timing = { fps: 30, frameCount: 300 };
  assert.deepEqual(videoCaption(shots, 1, timing), { key: "shot-0", title: "Shot 1", detail: "" });
  assert.equal(videoCaption(shots, 5, timing).detail, "Ball flight 45.0°");
  assert.equal(videoCaption(shots, 11, timing).key, "replay");
  assert.equal(videoCaption(shots, 5, { fps: null, frameCount: null }), null);
  assert.equal(videoCaption([], 5, timing), null);
});

test("height of the chart strip under the picture", () => {
  assert.equal(stripPercent({ width: 100, height: 60 }, { width: 200, height: 160 }), 25);
  assert.equal(stripPercent({ width: 100, height: 60 }, { width: 100, height: 60 }), 0);
  assert.equal(stripPercent(undefined, { width: 100, height: 60 }), 0);
});

test("only numbers count up", () => {
  assert.deepEqual(countParts(12), { count: 12, rest: "" });
  assert.deepEqual(countParts("66.7%"), { count: 66, rest: ".7%" });
  assert.equal(countParts("—"), null);
});

test("all motion is switched off under prefers-reduced-motion", () => {
  const css = readFileSync(new URL("../src/arena_night.css", import.meta.url), "utf8");
  const reduced = css.slice(css.indexOf("@media (prefers-reduced-motion: reduce)"));
  assert.match(reduced, /\*, \*::before, \*::after \{ animation: none !important; transition: none !important; \}/);
  assert.equal(reduced.includes("@keyframes"), false);
});

test("gauges have distinct colours and keep them from shot to shot", () => {
  assert.deepEqual(shotGauges(shot).map(item => item.color), ["#FF6B1A", "#3DD6F5", "#E8A35A"]);
  const noFlight = shotGauges({ ...shot, trajectory_2d: null });
  assert.deepEqual(noFlight.map(item => item.color), ["#3DD6F5", "#E8A35A", "#FF6B1A"]);
});

test("bar colours are those of the chart in the rendered video", () => {
  const layout = readFileSync(new URL("../../backend/app/analysis/video_layout.py", import.meta.url), "utf8");
  const hex = (b, g, r) => "#" + [r, g, b].map(value => Number(value).toString(16).padStart(2, "0")).join("").toUpperCase();
  const block = /JOINT_COLORS = \{([^}]*)\}/.exec(layout)[1];
  const chart = Object.fromEntries([...block.matchAll(/"(\w+)": \((\d+), (\d+), (\d+)\)/g)].map(([, joint, b, g, r]) =>
    [joint, hex(b, g, r)]));
  chart.wrist = hex(.../^GREYED = \((\d+), (\d+), (\d+)\)/m.exec(layout).slice(1));
  assert.deepEqual({ ...JOINT_COLORS }, chart);
  assert.equal(powerChainBars(sequence("available"))[0].color, chart.knee);
});
