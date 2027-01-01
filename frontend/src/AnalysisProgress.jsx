import React from "react";

const STAGE_LABELS = {
  yolo26: "Finding the player",
  pose: "Reading body pose",
  ball: "Tracking the ball",
  hoop: "Finding the hoop",
  render: "Drawing the video"
};

/** Progress of the current stage only: there is no measured overall estimate. */
export default function AnalysisProgress({ progress = null }) {
  const percentage = progress?.percentage;
  const measured =
    progress?.scope === "current_stage" &&
    typeof percentage === "number" &&
    Number.isFinite(percentage) &&
    progress?.total_frames > 0;
  const completed = progress?.status === "completed";
  const shown = completed ? 100 : measured ? percentage : null;

  return (
    <div className="progress" role="status" aria-live="polite">
      <div className="progress-line">
        <span>
          {!completed && <i className="live-dot is-live" aria-hidden="true" />}
          {completed
            ? "Analysis complete"
            : measured ? STAGE_LABELS[progress.stage] || "Processing frames" : "Analyzing video"}
        </span>
        <span className="num">{shown === null ? "" : `${shown}%`}</span>
      </div>
      <div
        className={shown === null ? "progress-track is-waiting" : "progress-track"}
        role="progressbar"
        aria-label={completed ? "Completed analysis" : "Current measured stage"}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={shown ?? undefined}
        aria-valuetext={shown === null ? "Processing; percentage unavailable" : `${shown}%`}
      >
        <span style={{ width: `${Math.min(100, Math.max(0, shown ?? 0))}%` }} />
      </div>
      {!completed && (
        <small>
          {measured
            ? <><span className="num">{progress.completed_frames} / {progress.total_frames}</span> frames, this stage only</>
            : "Waiting for measured frame progress. No overall estimate is available."}
        </small>
      )}
    </div>
  );
}
