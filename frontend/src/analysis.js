export function validJobId(value) {
  return /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(value.trim());
}

export function videoUrl(jobId) {
  return `/video/results/${encodeURIComponent(jobId)}/browser-video`;
}

export function metricsUrl(jobId) {
  return `/video/results/${encodeURIComponent(jobId)}/metrics`;
}

export function verticalVideoUrl(jobId) {
  return `/video/results/${encodeURIComponent(jobId)}/vertical-video`;
}

export function exportLabel(status) {
  if (status?.state === "queued") {
    return Number.isInteger(status.queue_position)
      ? `9:16 video queued (position ${status.queue_position})`
      : "9:16 video queued";
  }
  if (status?.state === "completed") return "Downloading 9:16 video…";
  return status?.state === "running" ? "Preparing 9:16 video…" : "Download 9:16 video";
}

export function comparisonUrl(player, playerShot, reference, referenceShot) {
  const params = new URLSearchParams({
    reference_job_id: reference,
    reference_shot_number: String(referenceShot),
    coach_approved: "true"
  });

  return `/video/results/${encodeURIComponent(player)}/shots/${playerShot}/comparison-video?${params}`;
}

export function shotsFromMetrics(metrics) {
  const shots = metrics?.shots ?? metrics?.shooting_metrics?.shots;
  return Array.isArray(shots) ? shots : [];
}

// Validated input-quality warnings from shooting_metrics.json (fix 2).
export function qualityWarnings(metrics) {
  const warnings = metrics?.input_quality?.warnings;
  if (!Array.isArray(warnings)) return [];
  return warnings.filter(item =>
    item &&
    typeof item.code === "string" &&
    typeof item.message === "string" &&
    item.message.trim() !== "" &&
    item.message.length <= 500
  );
}

export function shotByNumber(metrics, number) {
  return shotsFromMetrics(metrics).find(
    (shot) => Number(shot.shot_number) === Number(number)
  );
}

export function releaseFrame(metrics, number) {
  const frame = shotByNumber(metrics, number)?.release_frame;
  return Number.isInteger(frame) && frame >= 0 ? frame : null;
}

// Human-verified outcome of one shot: "made", "missed" or "unverified".
export function validatedOutcome(shot) {
  const outcome = shot?.validated_outcome;
  if (outcome === "made" || outcome === "missed") return outcome;
  if (outcome?.outcome === "made" || outcome?.outcome === "missed") {
    return outcome.outcome;
  }
  return "unverified";
}

// Puts the server's human-verified outcomes (GET .../shot-statistics) onto
// the shots from shooting_metrics.json. The server's list is the only source
// of made / missed; without it the shots are returned unchanged.
export function mergeVerifiedOutcomes(shots, statistics) {
  const list = Array.isArray(shots) ? shots : [];
  if (!statistics || !Array.isArray(statistics.shots)) return list;

  const verified = new Map();
  for (const entry of statistics.shots) {
    if (
      entry && entry.verified === true &&
      Number.isInteger(entry.shot_number) &&
      (entry.outcome === "made" || entry.outcome === "missed")
    ) {
      verified.set(entry.shot_number, entry.outcome);
    }
  }

  return list.map(shot => {
    const outcome = verified.get(Number(shot?.shot_number));
    const { validated_outcome: _ignored, ...rest } = shot ?? {};
    return outcome ? { ...rest, validated_outcome: outcome } : rest;
  });
}

export const NOT_MEASURED = "—";

// Owner, 2027-01-01: no percentage from fewer verified shots than this.
export const MIN_VERIFIED_FOR_PERCENT = 5;

// Scoreboard numbers. While no shot has a verified outcome (the detector
// returns "unknown" today, D3), made / missed / accuracy are not measured
// and are shown as "—", never as 0 or 0 %.
export function outcomeSummary(shots) {
  const outcomes = (Array.isArray(shots) ? shots : []).map(validatedOutcome);
  const made = outcomes.filter(value => value === "made").length;
  const missed = outcomes.filter(value => value === "missed").length;
  const verified = made + missed;
  const measured = verified > 0;

  return {
    attempts: outcomes.length,
    made,
    missed,
    verified,
    unverified: outcomes.length - verified,
    measured,
    madeText: measured ? String(made) : NOT_MEASURED,
    missedText: measured ? String(missed) : NOT_MEASURED,
    accuracyText: verified >= MIN_VERIFIED_FOR_PERCENT
      ? `${((made / verified) * 100).toFixed(1)}%`
      : NOT_MEASURED
  };
}

export function safeOutcome(shot) {
  // Outcome classification is intentionally not inferred from video alone.
  const evidence = shot?.validated_outcome;
  return evidence === "made" || evidence === "missed"
    ? evidence
    : "unknown";
}


export const ANGLE_PHASES = [
  ["set", "Set"],
  ["release", "Release"],
  ["follow_through", "Follow-through"]
];

export const ANGLE_JOINTS = [
  ["elbow_angle", "Elbow"],
  ["hip_angle", "Hip"],
  ["knee_angle", "Knee"]
];

export function measuredAngle(shot, phase, joint) {
  const value = shot?.[phase]?.[joint];

  return typeof value === "number" &&
    Number.isFinite(value) &&
    value >= 0 &&
    value <= 180
    ? value
    : null;
}

export function angleRows(playerShot, referenceShot) {
  return ANGLE_PHASES.flatMap(([phase, phaseLabel]) =>
    ANGLE_JOINTS.map(([joint, jointLabel]) => {
      const player = measuredAngle(playerShot, phase, joint);
      const reference = measuredAngle(
        referenceShot,
        phase,
        joint
      );

      return {
        key: `${phase}-${joint}`,
        phase: phaseLabel,
        joint: jointLabel,
        player,
        reference,
        difference:
          player === null || reference === null
            ? null
            : player - reference
      };
    })
  );
}

export function formatAngle(value) {
  return value === null
    ? "—"
    : `${value.toFixed(1)}°`;
}



export function releaseAlignment(
  playerFrame,
  playerFps,
  referenceFrame,
  referenceFps
) {
  const validFrame = (value) =>
    Number.isInteger(value) && value >= 0;

  const validFps = (value) =>
    typeof value === "number" &&
    Number.isFinite(value) &&
    value > 0 &&
    value <= 240;

  if (
    !validFrame(playerFrame) ||
    !validFrame(referenceFrame) ||
    !validFps(playerFps) ||
    !validFps(referenceFps)
  ) {
    return null;
  }

  const playerSeconds = playerFrame / playerFps;
  const referenceSeconds = referenceFrame / referenceFps;

  return {
    playerSeconds,
    referenceSeconds,
    offsetSeconds: referenceSeconds - playerSeconds
  };
}



export function observedTrajectory(data, shot) {
  if (!data || !shot) return [];

  const start = shot.start_frame;
  const end = shot.end_frame;

  if (
    !Number.isInteger(start) ||
    !Number.isInteger(end) ||
    start < 0 ||
    end < start ||
    !Array.isArray(data.ball_positions)
  ) return [];

  const rejected = new Set(
    Array.isArray(data.rejected_outlier_frames)
      ? data.rejected_outlier_frames
      : []
  );

  const candidates = data.ball_positions.filter((p) =>
    p &&
    Number.isInteger(p.frame) &&
    p.frame >= start &&
    p.frame <= end &&
    !rejected.has(p.frame) &&
    p.accepted_by_existing_outlier_filter === true &&
    p.interpolated === false &&
    p.provenance === "direct_detector_output" &&
    typeof p.x === "number" &&
    typeof p.y === "number" &&
    Number.isFinite(p.x) &&
    Number.isFinite(p.y) &&
    p.x >= 0 &&
    p.y >= 0 &&
    typeof p.confidence === "number" &&
    Number.isFinite(p.confidence) &&
    p.confidence >= 0 &&
    p.confidence <= 1
  );

  const counts = new Map();

  for (const p of candidates) {
    counts.set(p.frame, (counts.get(p.frame) || 0) + 1);
  }

  return candidates
    .filter((p) => counts.get(p.frame) === 1)
    .map((p) => ({
      frame: p.frame,
      x: p.x,
      y: p.y,
      confidence: p.confidence
    }))
    .sort((a, b) => a.frame - b.frame);
}

export function trajectorySegments(points) {
  if (!Array.isArray(points)) return [];

  const segments = [];
  let current = [];

  for (const p of points) {
    if (
      current.length &&
      p.frame !== current[current.length - 1].frame + 1
    ) {
      segments.push(current);
      current = [];
    }
    current.push(p);
  }

  if (current.length) segments.push(current);
  return segments;
}

export function trajectoryPlot(points) {
  if (!Array.isArray(points) || !points.length) return null;

  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);

  const width = Math.max(1, maxX - minX);
  const height = Math.max(1, maxY - minY);

  return {
    minX, maxX, minY, maxY,
    project: (p) => ({
      x: 28 + ((p.x - minX) / width) * 584,
      y: 24 + ((p.y - minY) / height) * 252
    })
  };
}

// 2D ball direction at release (image space, uncalibrated). Values outside
// 10-75 degrees are implausible for a jump shot and come from false or
// mistimed detections (e.g. -3 degrees on video5), so they are
// shown as "Not measured" instead of a number. Display rule only.
export const RELEASE_ANGLE_2D_RANGE = Object.freeze({ min: 10, max: 75 });

export function displayReleaseAngle2d(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return null;
  if (value < RELEASE_ANGLE_2D_RANGE.min || value > RELEASE_ANGLE_2D_RANGE.max) return null;
  return value;
}

// Shooting hand line on the results page, from shooting_metrics.json →
// shooting_hand (2026-12-16). Older analyses have no such block.
export function shootingHandText(metrics) {
  const block = metrics?.shooting_hand;
  if (block?.source === "declared" && (block.value === "right" || block.value === "left")) {
    return `Shooting hand: ${block.value === "right" ? "Right" : "Left"} (declared)`;
  }
  return "Shooting hand: detected per shot (not declared)";
}

// A mechanics-panel value only when the backend marked it observed.
export function observedMetricValue(metric) {
  if (String(metric?.state ?? "").trim().toLowerCase() !== "observed") return null;
  const value = metric?.value;
  return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 180
    ? value
    : null;
}

// Elbow angle change from the set point to release (owner, 2026-12-21).
// Uses the panel's observed set and release elbow angles (the same values as
// the video overlay and the tips). null ("—") unless both were observed, so a
// missing set point is never filled in.
export function elbowSetToReleaseChange(shot) {
  const metrics = shot?.mechanics?.metrics;
  const set = observedMetricValue(metrics?.elbow_angle_setup);
  const release = observedMetricValue(metrics?.elbow_angle_release);
  return set === null || release === null ? null : release - set;
}

// Only accounts the server marks as outcome labellers see Made/Missed buttons.
export function canLabelOutcomes(account) {
  return account?.can_label_outcomes === true;
}

export const BALL_FLIGHT_ANGLE_LABEL = "2D ball-flight angle (uncalibrated, image-space)";

// Readable labels for the mechanics schema states.
export const MECHANICS_STATE_LABELS = Object.freeze({
  observed: "Observed",
  not_visible: "Not visible",
  insufficient_evidence: "Insufficient evidence",
  not_assessed: "Not measured in this version"
});

const MAX_REASON_LENGTH = 300;

function metricLabel(name) {
  const text = String(name).replaceAll("_", " ").trim();
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function cleanReason(reason) {
  return typeof reason === "string" && reason.trim() !== "" && reason.length <= MAX_REASON_LENGTH
    ? reason.trim()
    : null;
}

function valueText(metric) {
  const value = metric?.value;
  if (typeof value === "number" && Number.isFinite(value)) {
    return metric?.unit === "degrees" ? `${value.toFixed(1)}°` : value.toFixed(2);
  }
  return typeof value === "string" && value.length <= 40 ? value : null;
}

// Rows for "All mechanics evidence": observed rows first (schema order kept
// within each group), readable state labels, each row's reason, and the 2D
// ball-flight angle from trajectory_2d as its own clearly labelled row.
export function mechanicsRows(shot) {
  const metrics = shot?.mechanics?.metrics;
  const rows = [];

  const flight = displayReleaseAngle2d(shot?.trajectory_2d?.release_angle_2d_degrees);
  rows.push({
    key: "ball_flight_angle_2d",
    label: BALL_FLIGHT_ANGLE_LABEL,
    observed: flight !== null,
    stateLabel: flight !== null ? MECHANICS_STATE_LABELS.observed : "Not measured",
    valueText: flight !== null ? `${flight.toFixed(1)}°` : null,
    reason: "Direction of the ball's first observed flight points in the image; " +
      "camera-dependent, not a calibrated launch angle"
  });

  const wrist = shot?.follow_through_2d?.wrist_vertical_change_pixels;
  if (typeof wrist === "number" && Number.isFinite(wrist)) {
    rows.push({
      key: "wrist_vertical_change_2d",
      label: "Wrist vertical change (2D)",
      observed: true,
      stateLabel: MECHANICS_STATE_LABELS.observed,
      valueText: `${wrist.toFixed(1)} px`,
      reason: "Image pixels from release to follow-through; depends on the camera's distance"
    });
  }

  if (metrics && typeof metrics === "object") {
    for (const [name, metric] of Object.entries(metrics)) {
      const state = String(metric?.state ?? "").trim().toLowerCase();
      const observed = state === "observed";
      rows.push({
        key: name,
        label: metricLabel(name),
        observed,
        stateLabel: MECHANICS_STATE_LABELS[state] ?? MECHANICS_STATE_LABELS.not_assessed,
        valueText: observed ? valueText(metric) : null,
        reason: cleanReason(metric?.reason)
      });
    }
  }

  // Array.prototype.sort is stable: schema order is kept inside each group.
  return rows.sort((a, b) => Number(b.observed) - Number(a.observed));
}

const SEQUENCE_JOINTS = Object.freeze(["knee", "hip", "shoulder", "elbow", "wrist"]);
const SEQUENCE_STATES = Object.freeze({
  not_visible: "Not visible",
  too_little_video: "Seen too briefly",
  tracking_unclear: "Tracking unclear",
  no_clear_peak: "No clear peak"
});
export const SEQUENCE_NOTE =
  "2D image-plane estimate, uncalibrated and experimental. It describes when " +
  "each joint moved fastest; it is not a score.";

// Kinematic sequence of one shot, or null for analyses made before it
// existed. The verdict is the backend's own sentence about the observed
// joints. The wrist is listed greyed: it is not part of the order.
export function kinematicSequence(shot) {
  const block = shot?.kinematic_sequence;
  if (!block || typeof block !== "object" || !block.peaks) return null;
  // Below 60 fps the peak times are not shown: they would suggest an order.
  const timed = block.status !== "frame_rate_too_low";
  const all = SEQUENCE_JOINTS.map(joint => {
    const peak = block.peaks[joint];
    const observed = peak?.observed === true
      && Number.isFinite(peak.seconds_from_release)
      && Number.isFinite(peak.degrees_per_second);
    const seconds = observed ? peak.seconds_from_release : null;
    const inOrder = joint !== "wrist";
    return {
      joint,
      label: joint.charAt(0).toUpperCase() + joint.slice(1),
      observed,
      seconds,
      speed: observed ? peak.degrees_per_second : null,
      hidden: !observed && peak?.state === "not_visible",
      greyed: !observed || !inOrder,
      valueText: observed
        ? `${timed ? `${seconds > 0 ? "+" : ""}${seconds.toFixed(2)} s · ` : ""}${Math.round(peak.degrees_per_second)}°/s`
        : (Object.hasOwn(SEQUENCE_STATES, peak?.state) ? SEQUENCE_STATES[peak.state] : "Not observed"),
      reason: observed
        ? (inOrder ? null : "Not validated, not used in the order")
        : cleanReason(peak?.reason)
    };
  });
  // Joints that were not visible share one line: "Shoulder, elbow: not visible".
  const rows = all.filter(row => !row.hidden);
  const names = all.filter(row => row.hidden).map(row => row.joint).join(", ");
  const hiddenText = names ? `${names.charAt(0).toUpperCase()}${names.slice(1)}: not visible` : null;
  const verdict = typeof block.verdict === "string" ? block.verdict.trim() : "";
  const armNote = typeof block.arm_note === "string" ? block.arm_note : null;
  return { verdict: verdict || "Order not available for this analysis", armNote, timed, rows, hiddenText };
}

// Numbers that used to be drawn on the video and had no other place on the
// results page. Only measured values are listed.
export function videoMeasurementRows(shot) {
  const number = (value, digits, unit = "") =>
    typeof value === "number" && Number.isFinite(value) ? `${value.toFixed(digits)}${unit}` : null;
  return [
    ["Arm extension at release", number(shot?.release?.arm_extension_ratio, 3)],
    ["Arm extension at follow-through", number(shot?.follow_through?.arm_extension_ratio, 3)],
    ["Deepest knee bend before release (2D)", number(shot?.kinematic_sequence?.knee_bend?.angle, 1, "°")],
    ["Ball speed at release (estimated)", number(shot?.release?.ball_velocity_meters_per_second, 2, " m/s")],
    ["Average ball speed (estimated)", number(shot?.trajectory?.average_velocity_meters_per_second, 2, " m/s")],
    ["Peak ball speed (estimated)", number(shot?.trajectory?.peak_velocity_meters_per_second, 2, " m/s")]
  ].filter(([, valueText]) => valueText !== null).map(([label, valueText]) => ({ label, valueText }));
}
