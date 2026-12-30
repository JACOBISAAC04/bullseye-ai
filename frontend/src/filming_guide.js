// Filming guide shown on the upload panel (fix 1, 2026-11-28).
// Each tip addresses a failure seen in the M1 test clips; see
// DEVELOPMENT_STATUS.md "Test-set failure diagnosis".

export const FILMING_GUIDE_TITLE = "How to film for Bullseye";

export const FILMING_TIPS = Object.freeze([
  Object.freeze({
    id: "angle",
    tip: "Film from the side, or at about 45°, not from behind the shooter.",
    why: "From behind, the ball path towards the rim is hard to follow."
  }),
  Object.freeze({
    id: "hoop",
    tip: "Keep the whole hoop (rim and backboard) inside the frame, not at the edge.",
    why: "Shots are counted only when the rim can be found."
  }),
  Object.freeze({
    id: "shooter",
    tip: "Keep the whole shooter in view, from feet to raised hands.",
    why: "Body angles need every joint to be visible."
  }),
  Object.freeze({
    id: "quality",
    tip: "Record at 720p or higher and at least 30 frames per second.",
    why: "In low-resolution video the rim and ball are too small to detect."
  }),
  Object.freeze({
    id: "light",
    tip: "Make sure the shooter is well lit. Avoid a bright window or the sky behind the hoop.",
    why: "Backlight hides the rim and the ball."
  }),
  Object.freeze({
    id: "ball",
    tip: "Use a standard orange basketball.",
    why: "Balls of other colours may not be detected."
  }),
  Object.freeze({
    id: "steady",
    tip: "Keep the phone still, on a tripod or propped up.",
    why: "Camera movement makes the hoop and the ball jump between frames."
  }),
  Object.freeze({
    id: "one",
    tip: "Film one shooter at a time, in a short clip with a few shots.",
    why: "Other players and long clips make shots harder to separate and slower to analyse."
  })
]);
