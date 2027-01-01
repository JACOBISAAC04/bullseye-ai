// Which shot's card to show next to the video. Pure functions (node:test).
import { videoFrameAtTime } from "./videoOverlay.js";

function positive(value) {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : null;
}

// Frame rate and length of the analysed video, from the input-quality block.
// Analyses made before that block existed have neither: the card then follows
// the shot buttons only.
export function videoTiming(metrics) {
  const video = metrics?.input_quality?.video;
  return { fps: positive(video?.fps), frameCount: positive(video?.frame_count) };
}

// Position in `shots` of the shot being played: the latest one that has
// started, or the first before any has. null when it cannot be known, e.g.
// during the slow-motion replays that follow the main part of the video.
export function shotIndexAtTime(shots, seconds, timing) {
  const frame = timing?.fps ? videoFrameAtTime(seconds, timing.fps) : null;
  if (frame === null || !Array.isArray(shots) || shots.length === 0) return null;
  if (timing.frameCount && frame > timing.frameCount) return null;

  let index = 0;
  shots.forEach((shot, position) => {
    if (Number.isInteger(shot?.start_frame) && shot.start_frame <= frame) index = position;
  });
  return index;
}

// Where to seek so that the shot plays from its first frame. Half a frame in,
// so that rounding never lands on the frame before.
export function shotStartSeconds(shot, timing) {
  if (!timing?.fps || !Number.isInteger(shot?.start_frame) || shot.start_frame < 1) return null;
  return (shot.start_frame - 0.5) / timing.fps;
}
