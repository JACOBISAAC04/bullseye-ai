import React from "react";

/**
 * Bullseye homepage hero.
 * Plain CSS placeholder: the live site's looping artwork is not part of this repository.
 */
export default function PixelBasketballScene() {
  return (
    <div className="pixel-basketball-stage bullseye-video-hero">
      <div
        className="bullseye-hero-video"
        style={{ aspectRatio: "16 / 9", background: "#05051c var(--court-placeholder) center / contain no-repeat" }}
        role="img"
        aria-label="Basketball placeholder graphic"
      />
    </div>
  );
}
