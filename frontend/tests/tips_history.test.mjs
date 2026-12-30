import test from "node:test";
import assert from "node:assert/strict";

import {
  HISTORY_URL,
  TIPS_EMPTY_STATES,
  historyRows,
  tipCountText,
  tipsPanelState,
  tipsUrl
} from "../src/tips_history.js";

const ID = "0f8fad5b-d9cb-469f-a165-70867728950e";

const tip = (n, extra = {}) => ({
  shot_number: n,
  metric: "release_elbow_angle",
  label: "Elbow extension at release",
  suggestion: `Shot ${n}: You could try ...`,
  confidence: "low",
  confidence_reason: "3 shots compared",
  ...extra
});

test("urls", () => {
  assert.equal(tipsUrl(ID), `/video/results/${ID}/tips`);
  assert.equal(HISTORY_URL, "/video/history");
});

test("not enough shots is an empty state with a reason, not an error", () => {
  const state = tipsPanelState({ status: "not_enough_shots", valid_shot_count: 2, tips: [] });
  assert.equal(state.kind, "empty");
  assert.equal(state.variant, "not_enough_shots");
  assert.equal(state.title, TIPS_EMPTY_STATES.not_enough_shots.title);
  assert.match(state.reason, /at least 3 shots/);
  assert.match(state.reason, /This video had 2\./);
  assert.doesNotMatch(state.title + state.reason, /error|failed/i);
});

test("unavailable, missing or malformed reports are the unavailable empty state", () => {
  for (const report of [null, undefined, {}, { status: "unavailable" }, { status: "available" }, "x"]) {
    const state = tipsPanelState(report);
    assert.equal(state.kind, "empty");
    assert.equal(state.variant, "unavailable");
    assert.ok(state.reason.length > 0);
    assert.doesNotMatch(state.title + state.reason, /error|failed/i);
  }
});

test("available with no tips says the shots were consistent", () => {
  const state = tipsPanelState({ status: "available", tips: [] });
  assert.equal(state.variant, "consistent");
  assert.match(state.reason, /5°/);
});

test("available tips are shown with confidence; invalid tips are dropped", () => {
  const state = tipsPanelState({
    status: "available",
    tips: [tip(3), tip(0), tip(4, { confidence: "high" }), tip(5, { suggestion: " " })],
    limitations: ["2D only", 7]
  });
  assert.equal(state.kind, "tips");
  assert.deepEqual(state.tips.map(t => t.shotNumber), [3]);
  assert.equal(state.tips[0].confidence, "low");
  assert.equal(state.tips[0].confidenceReason, "3 shots compared");
  assert.deepEqual(state.limitations, ["2D only"]);
});

test("tip count text for the history list", () => {
  assert.equal(tipCountText({ state: "completed", tips_status: "available", tip_count: 2 }), "2 tips");
  assert.equal(tipCountText({ state: "completed", tips_status: "available", tip_count: 1 }), "1 tip");
  assert.equal(tipCountText({ state: "completed", tips_status: "available", tip_count: 0 }), "0 tips");
  assert.equal(tipCountText({ state: "completed", tips_status: "not_enough_shots", tip_count: null }), "Not enough shots");
  assert.equal(tipCountText({ state: "completed", tips_status: "unavailable" }), "No tips");
  assert.equal(tipCountText({ state: "running", tips_status: "available", tip_count: 2 }), "—");
  assert.equal(tipCountText(null), "—");
});

test("history rows: valid ids only, openable only when completed with results", () => {
  const rows = historyRows({
    jobs: [
      { job_id: ID, created_at: 1765900000, player_name: "Sam", state: "completed",
        results_available: true, shot_count: 4, tips_status: "available", tip_count: 2 },
      { job_id: "../etc", state: "completed" },
      { job_id: ID.replace("0f", "1f"), created_at: 1765800000, state: "failed",
        results_available: false, shot_count: null, tips_status: "unavailable", tip_count: null }
    ]
  });
  assert.equal(rows.length, 2);
  assert.deepEqual(
    rows.map(r => [r.player, r.stateText, r.shotsText, r.tipsText, r.openable]),
    [["Sam", "Done", "4", "2 tips", true], ["", "Failed", "—", "—", false]]
  );
  assert.ok(rows[0].date.length > 0);
  assert.deepEqual(historyRows(null), []);
  assert.deepEqual(historyRows({ jobs: "x" }), []);
});

test("coach audience gets neutral tips and neutral empty states", async () => {
  const { TIPS_EMPTY_STATES_COACH } = await import("../src/tips_history.js");
  const report = {
    status: "available",
    tips: [tip(3, { suggestion_neutral: "Shot 3: ... the player's usual ..." }), tip(4)]
  };
  const coach = tipsPanelState(report, "coach");
  assert.equal(coach.tips[0].suggestion, "Shot 3: ... the player's usual ...");
  assert.equal(coach.tips[1].suggestion, "Shot 4: You could try ...");   // older report: fallback
  assert.equal(tipsPanelState(report).tips[0].suggestion, "Shot 3: You could try ...");
  for (const state of [
    tipsPanelState({ status: "not_enough_shots", valid_shot_count: 1 }, "coach"),
    tipsPanelState(null, "coach"),
    tipsPanelState({ status: "available", tips: [] }, "coach")
  ]) {
    assert.doesNotMatch(state.title + " " + state.reason, /\byour?\b/i);
  }
  for (const state of Object.values(TIPS_EMPTY_STATES_COACH)) {
    assert.doesNotMatch(state.title + " " + state.reason, /\byour?\b/i);
  }
});
