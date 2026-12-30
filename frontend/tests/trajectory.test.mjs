
import test from "node:test";
import assert from "node:assert/strict";

import {
  observedTrajectory,
  trajectorySegments,
  trajectoryPlot
} from "../src/analysis.js";

const shot = {
  start_frame: 10,
  end_frame: 17
};

function point(frame, extra = {}) {
  return {
    frame,
    x: frame * 10,
    y: frame * 5,
    confidence: 0.8,
    provenance: "direct_detector_output",
    accepted_by_existing_outlier_filter: true,
    interpolated: false,
    ...extra
  };
}

test("keeps only accepted direct observations", () => {
  const data = {
    rejected_outlier_frames: [13],
    ball_positions: [
      point(9),
      point(10),
      point(11),
      point(12, { interpolated: true }),
      point(13),
      point(14, {
        accepted_by_existing_outlier_filter: false
      }),
      point(15),
      point(16, { provenance: "interpolated" }),
      point(17)
    ]
  };

  assert.deepEqual(
    observedTrajectory(data, shot).map((p) => p.frame),
    [10, 11, 15, 17]
  );
});

test("missing provenance or acceptance is rejected", () => {
  const data = {
    ball_positions: [
      point(10, { provenance: undefined }),
      point(11, {
        accepted_by_existing_outlier_filter: undefined
      }),
      point(12)
    ]
  };

  assert.deepEqual(
    observedTrajectory(data, shot).map((p) => p.frame),
    [12]
  );
});

test("missing frames break trajectory lines", () => {
  const segments = trajectorySegments([
    point(10),
    point(11),
    point(15),
    point(17)
  ]);

  assert.deepEqual(
    segments.map((s) => s.map((p) => p.frame)),
    [[10, 11], [15], [17]]
  );
});

test("ambiguous duplicate frames are excluded", () => {
  const data = {
    ball_positions: [
      point(10),
      point(10, { x: 999 }),
      point(11)
    ]
  };

  assert.deepEqual(
    observedTrajectory(data, shot).map((p) => p.frame),
    [11]
  );
});

test("invalid data produces no invented points", () => {
  assert.deepEqual(observedTrajectory({}, shot), []);
  assert.deepEqual(
    observedTrajectory(
      { ball_positions: [point(10)] },
      { start_frame: 20, end_frame: 10 }
    ),
    []
  );
});

test("plot preserves pixel coordinates", () => {
  const plot = trajectoryPlot([point(10), point(11)]);
  assert.equal(plot.minX, 100);
  assert.equal(plot.maxX, 110);
  assert.equal(plot.project(point(10)).x, 28);
  assert.equal(plot.project(point(11)).x, 612);
  assert.equal(trajectoryPlot([]), null);
});
