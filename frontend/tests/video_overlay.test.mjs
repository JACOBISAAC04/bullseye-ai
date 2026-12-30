
import test from "node:test";
import assert from "node:assert/strict";
import { videoFrameAtTime, visibleBallEvidence } from "../src/videoOverlay.js";

const accepted = (frame, x, y) => ({
  frame, x, y, confidence: 0.9,
  accepted_by_existing_outlier_filter: true,
  interpolated: false,
  provenance: "direct_detector_output"
});

const data = {
  fps: 30,
  rejected_outlier_frames: [],
  shots: [{ shot_number: 1, start_frame: 1, end_frame: 8 }],
  ball_positions: [
    accepted(1, 10, 20),
    accepted(2, 15, 25),
    accepted(4, 20, 30),
    { ...accepted(5, 25, 35), interpolated: true },
    accepted(6, 2000, 30)
  ]
};

test("frame 1 maps to video time zero", () => {
  assert.equal(videoFrameAtTime(0, 30), 1);
  assert.equal(videoFrameAtTime(1 / 30, 30), 2);
  assert.equal(videoFrameAtTime(-1, 30), null);
});

test("no future evidence is displayed", () => {
  const result = visibleBallEvidence(data, 1, 0, 100, 100);
  assert.equal(result.count, 1);
  assert.equal(result.current.frame, 1);
});

test("missing detections break the trail", () => {
  const result = visibleBallEvidence(data, 1, 3 / 30, 100, 100);
  assert.equal(result.count, 3);
  assert.deepEqual(result.segments.map(s => s.length), [2, 1]);
  assert.equal(result.current.frame, 4);
});

test("no current marker is invented for missing frames", () => {
  const result = visibleBallEvidence(data, 1, 4 / 30, 100, 100);
  assert.equal(result.current, null);
  assert.equal(result.count, 3);
});

test("out-of-bounds points and unknown shots are excluded", () => {
  assert.equal(
    visibleBallEvidence(data, 1, 5 / 30, 100, 100).count,
    3
  );
  assert.equal(
    visibleBallEvidence(data, 99, 0, 100, 100).count,
    0
  );
});
