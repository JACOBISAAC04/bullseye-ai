import React from "react";
import "./pixel-tokens.css";

export function PixelPanel({ children, as: Tag = "section", accent = "yellow", className = "", ...props }) {
  return <Tag className={`px-panel px-panel--${accent} ${className}`} {...props}>{children}</Tag>;
}
export function PixelButton({ children, className = "", ...props }) {
  return <button className={`px-button ${className}`} {...props}>{children}</button>;
}
// made / percentage arrive as display text ("—" while not measured).
export function Scoreboard({ made, attempts, percentage, unverified = 0, measured = true }) {
  return <section className="px-scoreboard" aria-label="Verified shooting statistics">
    <div><span>MADE</span><strong>{made}</strong></div>
    <div><span>ACCURACY</span><strong>{percentage}</strong></div>
    <div><span>SHOTS</span><strong>{attempts}</strong></div>
    <p>
      {measured
        ? <>UNVERIFIED: {unverified} · ACCURACY EXCLUDES UNVERIFIED SHOTS</>
        : <>MADE / ACCURACY: NOT MEASURED YET · SHOT OUTCOMES ARE NOT DETECTED AUTOMATICALLY</>}
    </p>
  </section>;
}
export function PixelProgress({ progress = null }) {
  const labels = {
    yolo26: "PLAYER DETECTION",
    pose: "BODY POSE",
    ball: "BALL TRACKING",
    hoop: "HOOP DETECTION",
    render: "VIDEO RENDERING"
  };

  const stage = progress?.stage;
  const percentage = progress?.percentage;
  const measured =
    progress?.scope === "current_stage" &&
    typeof percentage === "number" &&
    Number.isFinite(percentage) &&
    progress?.total_frames > 0;

  const completed = progress?.status === "completed";
  const displayPercentage = completed ? 100 : measured ? percentage : null;

  return (
    <div className="px-progress" role="status" aria-live="polite">
      <p>
        {completed
          ? "ANALYSIS COMPLETE"
          : measured
            ? labels[stage] || "FRAME PROCESSING"
            : "ANALYZING VIDEO"}
      </p>

      <div
        className="px-progress__track"
        role="progressbar"
        aria-label={completed ? "Completed analysis" : "Current measured stage"}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={displayPercentage ?? undefined}
        aria-valuetext={
          displayPercentage === null
            ? "Processing; percentage unavailable"
            : `${displayPercentage}%`
        }
      >
        {Array.from({ length: 5 }, (_, index) => (
          <span
            key={index}
            className={
              displayPercentage !== null &&
              (
                (measured &&
                  progress.completed_frames === progress.total_frames) ||
                displayPercentage >= (index + 1) * 20
              )
                ? "px-progress__lit"
                : ""
            }
          />
        ))}
      </div>

      <p>
        {displayPercentage === null
          ? "PROCESSING..."
          : `${displayPercentage}%`}
      </p>

      {measured && !completed && (
        <small>
          {progress.completed_frames} / {progress.total_frames} frames
          {" · "}CURRENT STAGE ONLY
        </small>
      )}

      {!measured && !completed && (
        <small>
          Waiting for measured frame progress.
          No overall completion estimate is available.
        </small>
      )}
    </div>
  );
}
export function DialogBox({ children, title = "COACH FEEDBACK" }) {
  return <section className="px-dialog" aria-label={title}>
    <div className="px-dialog__avatar" aria-hidden="true">★</div>
    <div><h3>{title}</h3><div className="px-dialog__body">{children}</div></div>
  </section>;
}
export function Starfield() {
  return <div className="px-starfield" aria-hidden="true" />;
}
export function Confetti({ active = false }) {
  return active ? <div className="px-confetti" aria-hidden="true">{Array.from({ length: 48 }, (_, i) =>
    <i key={i} style={{ "--i": i, "--delay": `${(i * 13) % 29 / 10}s`, "--x": `${(i * 73) % 100}%` }} />)}</div> : null;
}
