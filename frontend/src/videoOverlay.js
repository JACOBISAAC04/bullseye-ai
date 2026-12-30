
import { observedTrajectory, trajectorySegments } from "./analysis.js";

export function videoFrameAtTime(seconds, fps) {
  if (!Number.isFinite(seconds) || seconds < 0 ||
      !Number.isFinite(fps) || fps <= 0) return null;
  // Persisted observations: frame 1 has time_seconds = 0.
  return Math.floor(seconds * fps + 0.000001) + 1;
}

export function visibleBallEvidence(data, shotNumber, seconds, width, height) {
  if (!data || !Array.isArray(data.shots) ||
      !Number.isFinite(width) || width <= 0 ||
      !Number.isFinite(height) || height <= 0) {
    return { current: null, segments: [], count: 0 };
  }

  const shot = data.shots.find(
    s => Number(s.shot_number) === Number(shotNumber)
  );
  const frame = videoFrameAtTime(seconds, Number(data.fps));

  if (!shot || frame === null) {
    return { current: null, segments: [], count: 0 };
  }

  const points = observedTrajectory(data, shot).filter(p =>
    p.frame <= frame &&
    p.x >= 0 && p.x <= width &&
    p.y >= 0 && p.y <= height
  );

  // Only show the current marker for an observation on this exact frame.
  const current = points.length &&
    points[points.length - 1].frame === frame
    ? points[points.length - 1] : null;

  return {
    current,
    segments: trajectorySegments(points),
    count: points.length
  };
}
