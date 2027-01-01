// Display logic for the "Arena Night" results page: gauges, power-chain bars
// and the caption on the video. Pure functions (node:test). Only values the
// backend marked observed are used; nothing here is a target or a score.
import { displayReleaseAngle2d, observedMetricValue } from "./analysis.js";
import { shotIndexAtTime } from "./current_shot.js";
import { videoFrameAtTime } from "./videoOverlay.js";

const GAUGE_LIMIT = 3;
const GAUGE_METRICS = Object.freeze([
  ["elbow_angle_release", "Elbow at release"],
  ["knee_angle_release", "Knee at release"],
  ["hip_angle_release", "Hip at release"],
  ["elbow_angle_setup", "Elbow at set point"],
  ["knee_angle_setup", "Knee at set point"],
  ["hip_angle_setup", "Hip at set point"]
]);

// Each gauge keeps its own colour from shot to shot. Only when that colour is
// already taken (a stand-in gauge such as the hip) does it get the free one.
const GAUGE_COLORS = Object.freeze(["#FF6B1A", "#3DD6F5", "#E8A35A"]);
const OWN_COLOR = Object.freeze({
  ball_flight: GAUGE_COLORS[0], elbow_angle_release: GAUGE_COLORS[1], knee_angle_release: GAUGE_COLORS[2]
});

function gaugeColors(gauges) {
  const own = gauges.map(gauge => OWN_COLOR[gauge.key] ?? null);
  const free = GAUGE_COLORS.filter(color => !own.includes(color));
  return own.map(color => color ?? free.shift());
}

// Joint colours of the chart in the rendered video: JOINT_COLORS in
// backend/app/analysis/video_layout.py (BGR there), and its GREYED for the
// wrist, as in the chart legend. Keep both the same.
export const JOINT_COLORS = Object.freeze({
  knee: "#338CED", hip: "#E76624", shoulder: "#00A888", elbow: "#D28E05", wrist: "#727B86"
});

// Up to three gauges, in a fixed order of preference. An angle without an
// observed value gets no gauge. `max` is the end of the scale, not a target.
export function shotGauges(shot) {
  const gauges = [];
  const flight = displayReleaseAngle2d(shot?.trajectory_2d?.release_angle_2d_degrees);
  if (flight !== null) gauges.push({ key: "ball_flight", label: "Ball flight", value: flight, max: 90 });

  const metrics = shot?.mechanics?.metrics;
  for (const [key, label] of GAUGE_METRICS) {
    const value = observedMetricValue(metrics?.[key]);
    if (value !== null) gauges.push({ key, label, value, max: 180 });
  }
  const shown = gauges.slice(0, GAUGE_LIMIT);
  const colors = gaugeColors(shown);
  return shown.map((gauge, index) => ({
    ...gauge,
    color: colors[index],
    valueText: `${gauge.value.toFixed(1)}°`,
    percent: (gauge.value / gauge.max) * 100
  }));
}

const STEP_SECONDS = 0.18;

// Bar length (share of the fastest joint in this shot) and start delay for
// each row of kinematicSequence(). Bars start one after another only in the
// measured order of the peaks. Without usable times (below 60 fps) they all
// start together, so the animation never suggests an order that was not
// measured. The wrist is not part of the order and comes last.
export function powerChainBars(sequence) {
  const rows = Array.isArray(sequence?.rows) ? sequence.rows : [];
  const speeds = rows.filter(row => row.observed).map(row => row.speed);
  const fastest = Math.max(0, ...speeds);
  const times = [...new Set(
    rows.filter(row => row.observed && !row.greyed).map(row => row.seconds)
  )].sort((a, b) => a - b);

  return rows.map(row => {
    if (!row.observed || !(fastest > 0)) return { ...row, percent: null, delay: 0 };
    const step = row.greyed ? times.length : times.indexOf(row.seconds);
    return {
      ...row,
      color: JOINT_COLORS[row.joint],
      percent: Math.max(0, (row.speed / fastest) * 100),
      delay: sequence.timed ? step * STEP_SECONDS : 0
    };
  });
}

// What the caption on the video says at this moment: the shot being played,
// "replay" in the slow-motion part, or null when it cannot be known.
export function videoCaption(shots, seconds, timing) {
  if (!Array.isArray(shots) || shots.length === 0) return null;
  const index = shotIndexAtTime(shots, seconds, timing);
  if (index === null) {
    const frame = timing?.fps ? videoFrameAtTime(seconds, timing.fps) : null;
    return frame !== null && timing.frameCount && frame > timing.frameCount
      ? { key: "replay", title: "Replay", detail: "Slow motion" }
      : null;
  }
  const shot = shots[index];
  const gauge = shotGauges(shot)[0];
  return {
    key: `shot-${index}`,
    title: `Shot ${shot?.shot_number ?? index + 1}`,
    detail: gauge ? `${gauge.label} ${gauge.valueText}` : ""
  };
}

// Share of the rendered video's height below the filmed picture (the chart
// strip), so the caption sits on the picture. 0 when it cannot be worked out.
export function stripPercent(source, rendered) {
  const values = [source?.width, source?.height, rendered?.width, rendered?.height];
  if (!values.every(value => Number.isFinite(value) && value > 0)) return 0;
  const footage = (source.height * rendered.width) / source.width;
  const percent = (1 - footage / rendered.height) * 100;
  return percent > 0 && percent < 60 ? percent : 0;
}

// Scoreboard text split into the whole number that counts up and the rest:
// "66.7%" -> 66 and ".7%". Text without a number ("—") is not animated.
export function countParts(value) {
  const match = /^(\d{1,6})(\D.*)?$/.exec(String(value));
  return match ? { count: Number(match[1]), rest: match[2] ?? "" } : null;
}
