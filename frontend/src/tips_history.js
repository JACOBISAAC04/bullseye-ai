// Display logic for the tips panel and the analysis history list
// (block B, 2026-12-16). Pure functions so node:test can cover them.

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function tipsUrl(jobId) {
  return `/video/results/${encodeURIComponent(jobId)}/tips`;
}

export const HISTORY_URL = "/video/history";

export const TIPS_EMPTY_STATES = Object.freeze({
  not_enough_shots: Object.freeze({
    title: "Not enough shots for tips yet",
    reason:
      "Tips compare each shot with your own other shots, so they need at " +
      "least 3 shots with the same shooting arm and measured angles."
  }),
  unavailable: Object.freeze({
    title: "No tips for this analysis",
    reason:
      "Tips were not produced for this video, for example because it was " +
      "analysed before tips were added. Your measurements are not affected."
  }),
  consistent: Object.freeze({
    title: "No tips: your shots were consistent",
    reason:
      "No measured angle differed from your usual by more than 5°."
  })
});

// Coaches read a player's analysis: same states, third person.
export const TIPS_EMPTY_STATES_COACH = Object.freeze({
  not_enough_shots: Object.freeze({
    title: "Not enough shots for tips yet",
    reason:
      "Tips compare each shot with the player's own other shots, so they " +
      "need at least 3 shots with the same shooting arm and measured angles."
  }),
  unavailable: Object.freeze({
    title: "No tips for this analysis",
    reason:
      "Tips were not produced for this video, for example because it was " +
      "analysed before tips were added. The measurements are not affected."
  }),
  consistent: Object.freeze({
    title: "No tips: the shots were consistent",
    reason:
      "No measured angle differed from the player's usual by more than 5°."
  })
});

const CONFIDENCE = new Set(["low", "moderate"]);

function validTip(tip) {
  return (
    tip && typeof tip === "object" &&
    Number.isInteger(tip.shot_number) && tip.shot_number > 0 &&
    typeof tip.suggestion === "string" && tip.suggestion.trim() !== "" &&
    CONFIDENCE.has(tip.confidence)
  );
}

// report: parsed shot_tips.json, or null when it could not be loaded
// (404 for analyses made before tips existed, or any fetch error).
// Every non-tip outcome is a deliberate empty state, never an error.
// audience: "player" (default) or "coach". Coaches get the report's
// suggestion_neutral (schema 1.1); older reports fall back to suggestion.
export function tipsPanelState(report, audience = "player") {
  const status = report && typeof report === "object" ? report.status : null;
  const states = audience === "coach" ? TIPS_EMPTY_STATES_COACH : TIPS_EMPTY_STATES;

  if (status === "not_enough_shots") {
    const count = Number.isInteger(report.valid_shot_count)
      ? report.valid_shot_count
      : null;
    const state = states.not_enough_shots;
    return {
      kind: "empty",
      variant: "not_enough_shots",
      title: state.title,
      reason: count === null
        ? state.reason
        : `${state.reason} This video had ${count}.`
    };
  }

  if (status !== "available" || !Array.isArray(report.tips)) {
    return { kind: "empty", variant: "unavailable", ...states.unavailable };
  }

  const tips = report.tips.filter(validTip);
  if (tips.length === 0) {
    return { kind: "empty", variant: "consistent", ...states.consistent };
  }

  return {
    kind: "tips",
    tips: tips.map(tip => ({
      key: `${tip.shot_number}-${tip.metric}`,
      shotNumber: tip.shot_number,
      label: typeof tip.label === "string" ? tip.label : "",
      suggestion:
        audience === "coach" &&
        typeof tip.suggestion_neutral === "string" &&
        tip.suggestion_neutral.trim() !== ""
          ? tip.suggestion_neutral
          : tip.suggestion,
      confidence: tip.confidence,
      confidenceReason:
        typeof tip.confidence_reason === "string" ? tip.confidence_reason : ""
    })),
    limitations: Array.isArray(report.limitations)
      ? report.limitations.filter(item => typeof item === "string")
      : []
  };
}

export function tipCountText(entry) {
  if (!entry || entry.state !== "completed") return "—";
  if (entry.tips_status === "available" && Number.isInteger(entry.tip_count)) {
    return entry.tip_count === 1 ? "1 tip" : `${entry.tip_count} tips`;
  }
  if (entry.tips_status === "not_enough_shots") return "Not enough shots";
  return "No tips";
}

const STATE_TEXT = Object.freeze({
  completed: "Done",
  queued: "Queued",
  running: "Analysing",
  failed: "Failed",
  interrupted: "Interrupted",
  unknown: "No results"
});

export function historyRows(body) {
  const jobs = body && Array.isArray(body.jobs) ? body.jobs : [];
  return jobs
    .filter(entry => entry && typeof entry.job_id === "string" && UUID_PATTERN.test(entry.job_id))
    .map(entry => ({
      jobId: entry.job_id,
      date: Number.isFinite(entry.created_at)
        ? new Date(entry.created_at * 1000).toLocaleString()
        : "",
      player: typeof entry.player_name === "string" ? entry.player_name : "",
      stateText: STATE_TEXT[entry.state] || "No results",
      shotsText: entry.state === "completed" && Number.isInteger(entry.shot_count)
        ? String(entry.shot_count)
        : "—",
      tipsText: tipCountText(entry),
      openable: entry.state === "completed" && entry.results_available === true
    }));
}
