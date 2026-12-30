import React from "react";
import PixelBasketballScene from "../PixelBasketballScene.jsx";
import "./pixel-pages.css";

/** Homepage court frame: decorative only, no outcomes or scores. */
export default function CourtScene() {
  return <section className="px-court-scene" aria-label="Retro basketball court">
    <div className="px-court-scene__label" aria-hidden="true">INSERT COIN // BULLSEYE ARCADE</div>
    <PixelBasketballScene />
    <div className="px-court-scene__footer" aria-hidden="true"><span>◀ FREE THROW</span><span>READY ▶</span></div>
  </section>;
}
