import React from "react";

const ARC = "M520 300C530 120 400 6 300 63";

/** Original line drawing: a half court (40 units = 1 m) and one shot. */
export default function CourtArt() {
  return (
    <svg className="court-art" viewBox="0 0 600 560" preserveAspectRatio="xMidYMin slice" aria-hidden="true" focusable="false">
      <rect className="court-art-paint" x="202" y="2" width="196" height="230" />
      <g className="court-art-lines">
        <path d="M2 558V2h596v556" />
        <rect x="202" y="2" width="196" height="230" />
        <circle cx="300" cy="232" r="72" />
        <path d="M36 2v118a270 270 0 0 0 528 0V2" />
        <path d="M250 63a50 50 0 0 0 100 0" />
        <path d="M2 558h596M228 558a72 72 0 0 1 144 0" />
      </g>
      <path className="court-art-board" d="M264 48h72" />
      <path className="court-art-shot" d={ARC} />
      <path className="court-art-trail" d={ARC} />
      <g className="court-art-ripples">
        <circle cx="300" cy="63" r="14" />
        <circle cx="300" cy="63" r="14" />
      </g>
      <circle className="court-art-rim" cx="300" cy="63" r="12" />
      <g className="court-art-ball" style={{ offsetPath: `path("${ARC}")` }}>
        <circle r="15" />
        <path d="M-15 0h30M0-15v30M-10.5-10.5q8 10.5 0 21M10.5-10.5q-8 10.5 0 21" />
      </g>
    </svg>
  );
}
