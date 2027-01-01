import test from "node:test";
import assert from "node:assert/strict";
import { exportLabel, kinematicSequence, videoMeasurementRows, verticalVideoUrl } from "../src/analysis.js";

const JOINTS = ["knee", "hip", "shoulder", "elbow", "wrist"];
const peak = (seconds, speed = 300) => ({
  observed: true, seconds_from_release: seconds, degrees_per_second: speed, reason: null
});
const shot = (verdict, change = {}) => ({
  kinematic_sequence: {
    verdict,
    peaks: { ...Object.fromEntries(JOINTS.map((joint, i) => [joint, peak(-0.2 + 0.05 * i)])), ...change }
  }
});

test("the backend verdict and the measured peaks are shown", () => {
  const sequence = kinematicSequence(shot("Knees → Hips → Shoulder → Elbow in order"));
  assert.equal(sequence.verdict, "Knees → Hips → Shoulder → Elbow in order");
  assert.equal(sequence.rows[0].valueText, "-0.20 s · 300°/s");
  assert.equal(sequence.rows[0].greyed, false);
});

test("the wrist is greyed and marked as not used", () => {
  const wrist = kinematicSequence(shot("x")).rows[4];
  assert.equal(wrist.greyed, true);
  assert.equal(wrist.reason, "Not validated, not used in the order");
});

test("hidden joints share one line, other states keep their own", () => {
  const hidden = { observed: false, state: "not_visible", reason: "Joint not visible for enough of the shot" };
  const brief = { observed: false, state: "too_little_video", reason: "Seen for 3 frames" };
  const sequence = kinematicSequence(shot("x", { hip: brief, shoulder: hidden, elbow: hidden, wrist: hidden }));
  assert.equal(sequence.hiddenText, "Shoulder, elbow, wrist: not visible");
  assert.deepEqual(sequence.rows.map(row => row.joint), ["knee", "hip"]);
  assert.equal(sequence.rows[1].valueText, "Seen too briefly");
  assert.equal(sequence.rows[1].greyed, true);
  assert.equal(kinematicSequence(shot("x")).hiddenText, null);
});

test("arm note and knee bend", () => {
  const block = shot("x");
  assert.equal(kinematicSequence(block).armNote, null);
  block.kinematic_sequence.arm_note = "Arm hidden before release";
  block.kinematic_sequence.knee_bend = { angle: 123.4, frame: 7 };
  assert.equal(kinematicSequence(block).armNote, "Arm hidden before release");
  assert.deepEqual(videoMeasurementRows(block), [
    { label: "Deepest knee bend before release (2D)", valueText: "123.4°" }
  ]);
});

test("below 60 fps speeds are shown without times", () => {
  const block = shot("Frame rate too low to resolve order (30 fps)");
  block.kinematic_sequence.status = "frame_rate_too_low";
  const sequence = kinematicSequence(block);
  assert.equal(sequence.timed, false);
  assert.equal(sequence.rows[0].valueText, "300°/s");
});

test("older analyses and missing verdicts", () => {
  assert.equal(kinematicSequence({}), null);
  assert.equal(kinematicSequence(undefined), null);
  const old = kinematicSequence(shot(undefined, { hip: { observed: false, reason: null } }));
  assert.equal(old.verdict, "Order not available for this analysis");
  assert.equal(old.rows[1].valueText, "Not observed");
});

test("numbers removed from the video are listed, measured values only", () => {
  const rows = videoMeasurementRows({
    release: { arm_extension_ratio: 0.9993, ball_velocity_meters_per_second: null },
    trajectory: { average_velocity_meters_per_second: 3.487 }
  });
  assert.deepEqual(rows, [
    { label: "Arm extension at release", valueText: "0.999" },
    { label: "Average ball speed (estimated)", valueText: "3.49 m/s" }
  ]);
  assert.deepEqual(videoMeasurementRows(undefined), []);
});

test("vertical export URL", () => {
  assert.equal(verticalVideoUrl("abc"), "/video/results/abc/vertical-video");
});

test("export button shows queued, running and ready", () => {
  assert.equal(exportLabel({ state: "queued", queue_position: 2 }), "9:16 video queued (position 2)");
  assert.equal(exportLabel({ state: "queued", queue_position: null }), "9:16 video queued");
  assert.equal(exportLabel({ state: "running" }), "Preparing 9:16 video…");
  assert.equal(exportLabel({ state: "completed" }), "Downloading 9:16 video…");
  assert.equal(exportLabel(null), "Download 9:16 video");
});
