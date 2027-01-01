import test from "node:test";

import assert from "node:assert/strict";

import {
  canLabelOutcomes,

  validJobId,

  videoUrl,

  comparisonUrl,

  shotsFromMetrics,

  releaseFrame,

  safeOutcome,
  angleRows,
  formatAngle,
  measuredAngle,
  validatedOutcome,
  outcomeSummary,
  mergeVerifiedOutcomes,
  NOT_MEASURED
} from "../src/analysis.js";



const a = "b4411d9b-3294-4f1f-a220-b3753ef78b2f";

const b = "cb69dcf1-5285-45c1-adb2-3c81e5daf925";



test("validates job IDs", () => {

  assert.equal(validJobId(a), true);

  assert.equal(validJobId("../../etc/passwd"), false);

});



test("builds player video URL", () => {

  assert.equal(videoUrl(a), `/video/results/${a}/browser-video`);

});



test("comparison URL carries explicit approval", () => {

  const url = comparisonUrl(a, 1, b, 2);

  assert.match(url, /coach_approved=true/);

  assert.match(url, /reference_shot_number=2/);

});



test("reads shot boundaries without inventing release frames", () => {

  const metrics = {

    shots: [{ shot_number: 1, release_frame: 377 }]

  };

  assert.equal(shotsFromMetrics(metrics).length, 1);

  assert.equal(releaseFrame(metrics, 1), 377);

  assert.equal(releaseFrame(metrics, 2), null);

});



test("does not invent made or missed outcomes", () => {

  assert.equal(safeOutcome({ outcome: "made" }), "unknown");

  assert.equal(safeOutcome({ validated_outcome: "made" }), "made");

  assert.equal(safeOutcome({}), "unknown");

});




test("reads measured joint angles", () => {
  const player = {
    release: {
      elbow_angle: 162.19809590006875,
      hip_angle: 179.4033617905366,
      knee_angle: 155.4410429274566
    }
  };

  const reference = {
    release: {
      elbow_angle: 165.03178179525378,
      hip_angle: 178.66987110446163,
      knee_angle: 159.92840809336076
    }
  };

  const rows = angleRows(player, reference);

  const elbow = rows.find(
    (row) => row.key === "release-elbow_angle"
  );

  assert.equal(rows.length, 9);
  assert.equal(formatAngle(elbow.player), "162.2°");
  assert.equal(formatAngle(elbow.reference), "165.0°");
  assert.equal(elbow.difference.toFixed(1), "-2.8");
});

test("missing angles stay missing", () => {
  const rows = angleRows({}, {});

  assert.ok(
    rows.every((row) => row.difference === null)
  );

  assert.equal(formatAngle(null), "—");
});

test("rejects invalid joint angles", () => {
  assert.equal(
    measuredAngle(
      { release: { elbow_angle: 200 } },
      "release",
      "elbow_angle"
    ),
    null
  );
});

test("qualityWarnings returns only well-formed warnings", async () => {
  const { qualityWarnings } = await import("../src/analysis.js");
  assert.deepEqual(qualityWarnings(null), []);
  assert.deepEqual(qualityWarnings({ input_quality: { warnings: "x" } }), []);
  const good = { code: "low_ball_coverage", message: "The ball was found in only 12% of frames." };
  assert.deepEqual(
    qualityWarnings({ input_quality: { warnings: [good, { code: 1, message: "m" }, { code: "a", message: " " }, null] } }),
    [good]
  );
});


test("validated outcome accepts strings and objects, nothing else", () => {
  assert.equal(validatedOutcome({ validated_outcome: "made" }), "made");
  assert.equal(validatedOutcome({ validated_outcome: { outcome: "missed" } }), "missed");
  assert.equal(validatedOutcome({ validated_outcome: "unknown" }), "unverified");
  assert.equal(validatedOutcome({ outcome: "made" }), "unverified");
  assert.equal(validatedOutcome(null), "unverified");
});

test("made and accuracy are not measured while no outcome is verified", () => {
  const score = outcomeSummary([{}, { validated_outcome: "unknown" }, {}]);
  assert.equal(NOT_MEASURED, "—");
  assert.deepEqual(
    [score.attempts, score.unverified, score.measured],
    [3, 3, false]
  );
  assert.equal(score.madeText, NOT_MEASURED);
  assert.equal(score.missedText, NOT_MEASURED);
  assert.equal(score.accuracyText, NOT_MEASURED);
});

test("verified outcomes give counts and accuracy over verified shots only", () => {
  const score = outcomeSummary([
    { validated_outcome: "made" },
    { validated_outcome: { outcome: "missed" } },
    { validated_outcome: "made" },
    {}
  ]);
  assert.equal(score.measured, true);
  assert.equal(score.madeText, "2");
  assert.equal(score.missedText, "1");
  assert.equal(score.accuracyText, NOT_MEASURED);          // 3 verified, 5 needed
  assert.equal(score.unverified, 1);
  assert.equal(outcomeSummary(undefined).accuracyText, NOT_MEASURED);
});

test("2D release angle outside 10-75 degrees is shown as not measured", async () => {
  const { displayReleaseAngle2d, RELEASE_ANGLE_2D_RANGE } = await import("../src/analysis.js");
  assert.deepEqual({ ...RELEASE_ANGLE_2D_RANGE }, { min: 10, max: 75 });
  assert.equal(displayReleaseAngle2d(-3.005), null);   // video5, 5 Dec dev run
  assert.equal(displayReleaseAngle2d(9.99), null);
  assert.equal(displayReleaseAngle2d(75.01), null);
  assert.equal(displayReleaseAngle2d(10), 10);
  assert.equal(displayReleaseAngle2d(75), 75);
  assert.equal(displayReleaseAngle2d(47.545), 47.545);
  for (const bad of [null, undefined, NaN, Infinity, "45"]) {
    assert.equal(displayReleaseAngle2d(bad), null);
  }
});

test("shooting hand line: declared or detected per shot", async () => {
  const { shootingHandText } = await import("../src/analysis.js");
  assert.equal(shootingHandText({ shooting_hand: { value: "right", source: "declared" } }),
    "Shooting hand: Right (declared)");
  assert.equal(shootingHandText({ shooting_hand: { value: "left", source: "declared" } }),
    "Shooting hand: Left (declared)");
  for (const metrics of [null, {}, { shooting_hand: { value: null, source: "auto_detected_per_shot" } },
                         { shooting_hand: { value: "both", source: "declared" } }]) {
    assert.equal(shootingHandText(metrics), "Shooting hand: detected per shot (not declared)");
  }
});

test("mergeVerifiedOutcomes takes made/missed only from the server's verified list", () => {
  const shots = [
    { shot_number: 1, release_frame: 10 },
    { shot_number: 2, validated_outcome: "made" },
    { shot_number: 3 }
  ];
  const statistics = {
    shots: [
      { shot_number: 1, outcome: "made", verified: true },
      { shot_number: 2, outcome: "unknown", verified: false },
      { shot_number: 3, outcome: "missed", verified: false },
      { shot_number: 4, outcome: "made", verified: true }
    ]
  };
  const merged = mergeVerifiedOutcomes(shots, statistics);
  assert.deepEqual(merged.map(validatedOutcome), ["made", "unverified", "unverified"]);
  assert.equal(merged[0].release_frame, 10);
  assert.equal(shots[0].validated_outcome, undefined, "input is not mutated");

  const score = outcomeSummary(merged);
  assert.equal(score.madeText, "1");
  assert.equal(score.accuracyText, NOT_MEASURED);
  assert.equal(score.unverified, 2);
});

test("mergeVerifiedOutcomes keeps shots unchanged without statistics", () => {
  const shots = [{ shot_number: 1 }];
  assert.equal(mergeVerifiedOutcomes(shots, null), shots);
  assert.equal(mergeVerifiedOutcomes(shots, { shots: "bad" }), shots);
  assert.deepEqual(mergeVerifiedOutcomes(undefined, null), []);
});

const observed = (value, extra = {}) => ({ state: "observed", value, unit: "degrees", ...extra });

test("elbow change is set -> release, only with an observed set point", async () => {
  const { elbowSetToReleaseChange } = await import("../src/analysis.js");
  const shot = (setup, release) => ({
    mechanics: { metrics: { elbow_angle_setup: setup, elbow_angle_release: release } }
  });
  assert.equal(elbowSetToReleaseChange(shot(observed(92.5), observed(171))), 78.5);
  assert.equal(elbowSetToReleaseChange(shot(observed(110), observed(100))), -10);
  // No set point (test08): "—", never a guess.
  assert.equal(elbowSetToReleaseChange(shot(
    { state: "insufficient_evidence", value: null }, observed(172.2))), null);
  assert.equal(elbowSetToReleaseChange(shot(
    { state: "not_visible", value: 90 }, observed(172.2))), null);
  assert.equal(elbowSetToReleaseChange(shot(observed(92), { state: "not_visible", value: null })), null);
  assert.equal(elbowSetToReleaseChange(shot(observed(Infinity), observed(170))), null);
  assert.equal(elbowSetToReleaseChange(shot(observed(-1), observed(170))), null);
  assert.equal(elbowSetToReleaseChange({}), null);
  assert.equal(elbowSetToReleaseChange(undefined), null);
});

test("mechanics rows: observed first, readable labels, reasons, ball-flight angle", async () => {
  const { mechanicsRows, BALL_FLIGHT_ANGLE_LABEL } = await import("../src/analysis.js");
  const rows = mechanicsRows({
    trajectory_2d: { release_angle_2d_degrees: 52.03 },
    mechanics: { metrics: {
      ball_arc: { state: "not_assessed", value: null, reason: "Reserved for a calibrated measurement" },
      elbow_angle_setup: { state: "insufficient_evidence", value: null, reason: "Set point frame not detected" },
      elbow_angle_release: observed(176.3, { reason: "Largest observed 2D elbow angle" }),
      hip_angle_release: { state: "not_visible", value: null, reason: "No pose at release frame 187" },
      knee_angle_release: observed(167.3),
      landing_balance: { state: "something_new", value: null, reason: null }
    } }
  });
  assert.deepEqual(rows.map(r => r.key), [
    "ball_flight_angle_2d", "elbow_angle_release", "knee_angle_release",
    "ball_arc", "elbow_angle_setup", "hip_angle_release", "landing_balance"
  ]);
  const byKey = Object.fromEntries(rows.map(r => [r.key, r]));
  assert.equal(byKey.ball_flight_angle_2d.label, BALL_FLIGHT_ANGLE_LABEL);
  assert.match(BALL_FLIGHT_ANGLE_LABEL, /uncalibrated, image-space/);
  assert.equal(byKey.ball_flight_angle_2d.valueText, "52.0°");
  assert.equal(byKey.elbow_angle_release.label, "Elbow angle release");
  assert.equal(byKey.elbow_angle_release.stateLabel, "Observed");
  assert.equal(byKey.elbow_angle_release.valueText, "176.3°");
  assert.equal(byKey.elbow_angle_release.reason, "Largest observed 2D elbow angle");
  assert.equal(byKey.hip_angle_release.stateLabel, "Not visible");
  assert.equal(byKey.hip_angle_release.valueText, null);
  assert.equal(byKey.ball_arc.stateLabel, "Not measured in this version");
  assert.equal(byKey.elbow_angle_setup.stateLabel, "Insufficient evidence");
  assert.equal(byKey.landing_balance.stateLabel, "Not measured in this version");
  assert.equal(byKey.landing_balance.reason, null);
  for (const row of rows) assert.ok(!/_/.test(row.label));
});

test("mechanics rows: implausible ball-flight angle and old analyses", async () => {
  const { mechanicsRows } = await import("../src/analysis.js");
  const rows = mechanicsRows({
    trajectory_2d: { release_angle_2d_degrees: -3.0 },
    mechanics: { metrics: {
      elbow_angle_release: { state: "observed", value: 151.8, unit: "degrees", reason: "x".repeat(301) }
    } }
  });
  assert.equal(rows[0].key, "elbow_angle_release");
  assert.equal(rows[0].reason, null);              // over the schema's 300 chars
  assert.equal(rows[1].key, "ball_flight_angle_2d");
  assert.equal(rows[1].stateLabel, "Not measured");
  assert.deepEqual(mechanicsRows(undefined).map(r => r.key), ["ball_flight_angle_2d"]);
});

test("canLabelOutcomes is true only for an explicit server flag", () => {
  assert.equal(canLabelOutcomes({ role: "player", can_label_outcomes: true }), true);
  for (const account of [null, undefined, {}, { role: "coach" },
    { can_label_outcomes: false }, { can_label_outcomes: "true" }, { can_label_outcomes: 1 }]) {
    assert.equal(canLabelOutcomes(account), false);
  }
});

test("shooting % appears from 5 verified shots on", () => {
  const made = { validated_outcome: "made" };
  const missed = { validated_outcome: "missed" };
  assert.equal(outcomeSummary([made, made, made, missed, {}, {}]).accuracyText, NOT_MEASURED);
  assert.equal(outcomeSummary([made, made, made, missed, missed, {}]).accuracyText, "60.0%");
});

test("wrist vertical change is listed in the mechanics evidence when measured", async () => {
  const { mechanicsRows } = await import("../src/analysis.js");
  const row = mechanicsRows({ follow_through_2d: { wrist_vertical_change_pixels: -12.34 } })
    .find(item => item.key === "wrist_vertical_change_2d");
  assert.equal(row.valueText, "-12.3 px");
  assert.equal(row.observed, true);
  assert.equal(mechanicsRows({ follow_through_2d: { wrist_vertical_change_pixels: null } }).length, 1);
});
