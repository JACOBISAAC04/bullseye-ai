import "./bullseye_video_frame_fix.css";
import "./bullseye_video_size.css";
import React, { useState } from "react";
import { createRoot } from "react-dom/client";
import { validateVideoFile } from "./upload.js";
import {
  uploadVideoForRole,
  fetchAnalysisProgress,
  fetchAnalysisStatus,
  failedAnalysisMessage,
  fetchShotStatistics,
  saveShotOutcome,
  requestVerticalExport,
  fetchVerticalExportStatus
} from "./secure_api.js";
import ArcadeShell from "./ArcadeShell.jsx";
import CoachPlayerPicker from "./CoachPlayerPicker.jsx";
import "./arcade_dashboard.css";
import "./bullseye_premium.css";
import "./bullseye_courtside.css";
import "./bullseye_retro_world.css";
import "./bullseye_player_layout.css";
import "./pixel/pixel-pages.css";
import "./pixel/pixel-typography.css";
import { Scoreboard, PixelProgress } from "./pixel/pixel-components.jsx";
import {
  metricsUrl,
  videoUrl,
  verticalVideoUrl,
  exportLabel,
  kinematicSequence,
  videoMeasurementRows,
  SEQUENCE_NOTE,
  shotsFromMetrics,
  qualityWarnings,
  validatedOutcome,
  outcomeSummary,
  mergeVerifiedOutcomes,
  displayReleaseAngle2d,
  shootingHandText,
  elbowSetToReleaseChange,
  mechanicsRows,
  BALL_FLIGHT_ANGLE_LABEL,
  NOT_MEASURED
} from "./analysis.js";
import { FILMING_GUIDE_TITLE, FILMING_TIPS } from "./filming_guide.js";
import { HISTORY_URL, historyRows, tipsPanelState, tipsUrl } from "./tips_history.js";

function FilmingGuide({ open = false }) {
  return (
    <details className="be-filming-guide" open={open}>
      <summary>{FILMING_GUIDE_TITLE}</summary>
      <ul>
        {FILMING_TIPS.map(item => (
          <li key={item.id}>
            <strong>{item.tip}</strong> <small>{item.why}</small>
          </li>
        ))}
      </ul>
    </details>
  );
}

function safeNumber(value) {
  return typeof value === "number" && Number.isFinite(value)
    ? value
    : null;
}

const OUTCOME_BUTTONS = [
  ["made", "Made"],
  ["missed", "Missed"],
  ["unknown", "Unknown"]
];

// Made / Missed / Unknown buttons: the owner's own check of the shot,
// saved as a human-verified outcome (Unknown removes it).
function OutcomeButtons({ shotNumber, outcome, onLabel, saving }) {
  const current = outcome === "made" || outcome === "missed" ? outcome : "unknown";
  return (
    <div className="shot-label" role="group" aria-label={`Your verdict for shot ${shotNumber}`}>
      {OUTCOME_BUTTONS.map(([value, text]) => (
        <button
          key={value}
          type="button"
          className={`shot-label-${value}`}
          aria-pressed={current === value}
          disabled={saving}
          onClick={() => current !== value && onLabel(shotNumber, value)}
        >
          {text}
        </button>
      ))}
    </div>
  );
}

function ShotCard({ shot, index, onLabel, saving }) {
  const trajectory = shot?.trajectory_2d;
  const follow = shot?.follow_through_2d;
  const mechanics = shot?.mechanics?.metrics || {};
  const rows = mechanicsRows(shot);
  const measurements = videoMeasurementRows(shot);
  const outcome = validatedOutcome(shot);

  const releaseAngle = displayReleaseAngle2d(
    trajectory?.release_angle_2d_degrees
  );

  // Set point -> release (owner, 2026-12-21); "—" without an observed set point.
  const elbowChange = elbowSetToReleaseChange(shot);

  const wristRise = safeNumber(
    follow?.wrist_vertical_change_pixels
  );

  return (
    <article className="shot-card">
      <div className="shot-heading">
        <h3>Shot {shot?.shot_number ?? index + 1}</h3>
        <span className="shot-outcome">{outcome}</span>
      </div>

      {onLabel && Number.isInteger(shot?.shot_number) && (
        <OutcomeButtons
          shotNumber={shot.shot_number}
          outcome={outcome}
          onLabel={onLabel}
          saving={saving}
        />
      )}

      <div className="shot-grid">
        <div>
          <small>{BALL_FLIGHT_ANGLE_LABEL}</small>
          <strong>
            {releaseAngle === null ? "Not measured" : `${releaseAngle.toFixed(1)}°`}
          </strong>
        </div>
        <div>
          <small>Elbow angle change, set → release (2D)</small>
          <strong>
            {elbowChange === null ? NOT_MEASURED : `${elbowChange.toFixed(1)}°`}
          </strong>
        </div>
        <div>
          <small>Wrist vertical change (2D)</small>
          <strong>
            {wristRise === null ? "Not measured" : `${wristRise.toFixed(1)} px`}
          </strong>
        </div>
        <div>
          <small>Ball trajectory</small>
          <strong>
            {trajectory?.status === "observed_descriptive_only"
              ? "Observed (2D)"
              : "Insufficient evidence"}
          </strong>
        </div>
      </div>

      <p className="shot-note">
        Finger alignment, support-thumb movement, grip and landing are
        not assessed unless supported by visible evidence.
      </p>

      <SequencePanel sequence={kinematicSequence(shot)} />

      {measurements.length > 0 && (
        <details>
          <summary>Ball speed, arm extension and knee bend</summary>
          <div className="mechanics-list">
            {measurements.map(row => (
              <div key={row.label}>
                <span>{row.label}</span>
                <span>{row.valueText}</span>
              </div>
            ))}
          </div>
        </details>
      )}

      {Object.keys(mechanics).length > 0 && (
        <details>
          <summary>All mechanics evidence (including unavailable measurements)</summary>
<p style={{fontSize:12,color:"#aab7cf",marginTop:10}}>
  Observed means the video supports a descriptive 2D measurement (image
  angles, camera-dependent). Not visible: the body landmarks were not
  clear enough on that frame. Insufficient evidence: the set point or
  follow-through could not be found. Not measured in this version: this
  version does not measure it. Signed 2D changes are not automatically
  technique faults.
</p>
          <div className="mechanics-list">
            {rows.map(row => (
              <div key={row.key} className={row.observed ? "mechanics-row is-observed" : "mechanics-row"}>
                <span className="mechanics-name">{row.label}</span>
                <span className="mechanics-state">
                  {row.valueText ? `${row.stateLabel} · ${row.valueText}` : row.stateLabel}
                </span>
                {row.reason && <small className="mechanics-reason">{row.reason}</small>}
              </div>
            ))}
          </div>
        </details>
      )}
    </article>
  );
}

function SequencePanel({ sequence }) {
  if (!sequence) return null;
  return (
    <div className="sequence-panel">
      <div className="sequence-heading">
        <strong>Kinematic sequence (2D)</strong>
      </div>
      <p className="sequence-verdict">{sequence.verdict}</p>
      {sequence.armNote && <p>{sequence.armNote}</p>}
      <div className="mechanics-list">
        {sequence.rows.map(row => (
          <div key={row.joint} className={row.greyed ? "is-greyed" : undefined}>
            <span>{row.label}</span>
            <span>{row.valueText}{row.reason && <small>{row.reason}</small>}</span>
          </div>
        ))}
      </div>
      <p className="shot-note">{sequence.timed ? "Times are relative to the release. " : "Fastest movement of each joint just before the release. "}{SEQUENCE_NOTE}</p>
    </div>
  );
}

async function saveVerticalVideo(jobId) {
  const response = await fetch(verticalVideoUrl(jobId), { cache: "no-store" });
  if (!response.ok) throw new Error("The 9:16 video could not be downloaded.");
  const url = URL.createObjectURL(await response.blob());
  const link = document.createElement("a");
  link.href = url;
  link.download = `bullseye_${jobId}_vertical.mp4`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}

function VerticalDownload({ jobId }) {
  const [status, setStatus] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const mounted = React.useRef(true);
  const active = React.useRef(false);          // one follow at a time

  // Follow a queued or running export to its end; null if the page moved on.
  async function follow(current) {
    let failures = 0;
    while (mounted.current) {
      setStatus(current);
      if (current.state === "failed") {
        throw new Error(current.error?.message || "The 9:16 video could not be created.");
      }
      if (current.state !== "queued" && current.state !== "running") return current;
      await new Promise(resolve => setTimeout(resolve, 2000));
      if (!mounted.current) return null;
      try {
        current = await fetchVerticalExportStatus(jobId);
        failures = 0;
      } catch (err) {
        failures += 1;                       // the export goes on without us
        if (failures >= 5) throw err;
      }
    }
    return null;
  }

  async function run(first, save) {
    if (active.current) return;
    active.current = true;
    setBusy(true);
    setError("");
    try {
      const done = await follow(await first());
      if (done && save) {
        if (done.state !== "completed") throw new Error("The 9:16 video could not be created.");
        await saveVerticalVideo(jobId);
      }
    } catch (err) {
      if (mounted.current) {
        setStatus(null);
        setError(err?.message || "The 9:16 video could not be created.");
      }
    } finally {
      active.current = false;
      if (mounted.current) setBusy(false);
    }
  }

  // After a reload, pick up an export that is still waiting or running.
  React.useEffect(() => {
    mounted.current = true;
    fetchVerticalExportStatus(jobId).then(found => {
      if (mounted.current && (found.state === "queued" || found.state === "running")) {
        run(async () => found, false);
      }
    }).catch(() => {});                      // the button still works
    return () => { mounted.current = false; };
  }, [jobId]);

  const waiting = busy && status?.state === "queued";
  return (
    <div className="vertical-download">
      <button type="button" onClick={() => run(() => requestVerticalExport(jobId), true)} disabled={busy}>
        {busy && !status ? "Requesting 9:16 video…" : exportLabel(busy ? status : null)}
      </button>
      {waiting && <p className="queue-note" role="status">Waiting for the server: it works on one video at a time.</p>}
      {error && <p role="alert" className="error">{error}</p>}
    </div>
  );
}

function TipsPanel({ jobId, audience }) {
  const [state, setState] = useState(null);

  React.useEffect(() => {
    let active = true;
    setState(null);
    (async () => {
      let report = null;
      try {
        const response = await fetch(tipsUrl(jobId), { cache: "no-store" });
        if (response.ok) report = await response.json();
      } catch {
        // No tips report is an empty state, not an error.
      }
      if (active) setState(tipsPanelState(report, audience));
    })();
    return () => { active = false; };
  }, [jobId, audience]);

  return (
    <section className="tips-panel" aria-live="polite">
      <h2>Tips</h2>
      {state === null && <p className="tips-loading">Loading tips…</p>}
      {state?.kind === "empty" && (
        <div className={`tips-empty tips-empty--${state.variant}`} role="status">
          <strong>{state.title}</strong>
          <p>{state.reason}</p>
        </div>
      )}
      {state?.kind === "tips" && (
        <>
          <ul className="tips-list">
            {state.tips.map(tip => (
              <li key={tip.key}>
                <div className="tip-heading">
                  <span>Shot {tip.shotNumber}{tip.label ? ` · ${tip.label}` : ""}</span>
                  <span className={`tip-confidence tip-confidence--${tip.confidence}`}>
                    {tip.confidence} confidence
                  </span>
                </div>
                <p>{tip.suggestion}</p>
                {tip.confidenceReason && (
                  <p className="tip-confidence-reason">
                    Why {tip.confidence} confidence: {tip.confidenceReason}.
                  </p>
                )}
              </li>
            ))}
          </ul>
          {state.limitations.length > 0 && (
            <details>
              <summary>What these tips can and cannot tell you</summary>
              <ul>{state.limitations.map(item => <li key={item}>{item}</li>)}</ul>
            </details>
          )}
        </>
      )}
    </section>
  );
}

function HistoryPanel({ isCoach }) {
  const [rows, setRows] = useState(null);
  const [loadError, setLoadError] = useState("");
  const [opening, setOpening] = useState("");

  const load = React.useCallback(async () => {
    setLoadError("");
    try {
      const response = await fetch(HISTORY_URL, { cache: "no-store" });
      if (!response.ok) throw new Error();
      setRows(historyRows(await response.json()));
    } catch {
      setLoadError("Your history could not be loaded right now.");
    }
  }, []);

  React.useEffect(() => {
    load();
    window.addEventListener("bullseye:analysis-finished", load);
    return () => window.removeEventListener("bullseye:analysis-finished", load);
  }, [load]);

  async function open(jobId) {
    setOpening(jobId);
    try {
      const response = await fetch(metricsUrl(jobId), { cache: "no-store" });
      if (!response.ok) throw new Error();
      const data = await response.json();
      window.dispatchEvent(new CustomEvent("bullseye:recovered", { detail: { id: jobId, data } }));
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch {
      setLoadError("That analysis could not be opened right now.");
    } finally {
      setOpening("");
    }
  }

  return (
    <section className="panel be-history">
      <span className="be-kicker">HISTORY // YOUR SESSIONS</span>
      <h2>Your analyses</h2>
      {loadError && (
        <p role="status" className="history-note">
          {loadError} <button type="button" onClick={load}>Retry</button>
        </p>
      )}
      {rows === null && !loadError && <p className="history-note">Loading history…</p>}
      {rows !== null && rows.length === 0 && (
        <p className="history-note">No analyses yet. Upload a video to start your history.</p>
      )}
      {rows !== null && rows.length > 0 && (
        <table className="history-table">
          <thead>
            <tr>
              <th>Date</th>
              {isCoach && <th>Player</th>}
              <th>Status</th>
              <th>Shots</th>
              <th>Tips</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            {rows.map(row => (
              <tr key={row.jobId}>
                <td data-label="Date">{row.date}</td>
                {isCoach && <td data-label="Player">{row.player}</td>}
                <td data-label="Status">{row.stateText}</td>
                <td data-label="Shots">{row.shotsText}</td>
                <td data-label="Tips">{row.tipsText}</td>
                <td className="history-open">
                  {row.openable && (
                    <button type="button" disabled={opening === row.jobId}
                            onClick={() => open(row.jobId)}>
                      {opening === row.jobId ? "Opening…" : "Open"}
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}

function App({ account }) {
  React.useEffect(() => {
    const restore = event => {
      const { id, data } = event.detail || {};
      if (!id || !data) return;
      setJobId(id);
      setMetrics(data);
    };

    window.addEventListener("bullseye:recovered", restore);
    return () => window.removeEventListener("bullseye:recovered", restore);
  }, []);
  const [file, setFile] = useState(null);
  const [jobId, setJobId] = useState("");
  const [metrics, setMetrics] = useState(null);
  const [busy, setBusy] = useState(false);
  const [analysisProgress, setAnalysisProgress] = useState(null);
  const [queuePosition, setQueuePosition] = useState(null);
  const uploadInProgress = React.useRef(false);
  const [error, setError] = useState("");
  const [selectedPlayerId, setSelectedPlayerId] = useState(null);
  const [shootingHand, setShootingHand] = useState("right");

  function chooseCoachPlayer(playerId) {
    if (uploadInProgress.current) return;
    setSelectedPlayerId(playerId);
    setJobId("");
    setMetrics(null);
    setError("");
  }

  const [statistics, setStatistics] = useState(null);
  const [labelSaving, setLabelSaving] = useState(false);
  const [labelError, setLabelError] = useState("");

  // Verified outcomes live on the server, not in shooting_metrics.json.
  React.useEffect(() => {
    setStatistics(null);
    setLabelError("");
    if (!jobId || !metrics) return undefined;
    let active = true;
    fetchShotStatistics(jobId)
      .then(result => { if (active) setStatistics(result); })
      .catch(() => {
        if (active) setLabelError("Your saved made/missed labels could not be loaded.");
      });
    return () => { active = false; };
  }, [jobId, metrics]);

  async function labelShot(shotNumber, outcome) {
    if (!jobId || labelSaving) return;
    setLabelSaving(true);
    setLabelError("");
    try {
      setStatistics(await saveShotOutcome(jobId, shotNumber, outcome));
    } catch (err) {
      setLabelError(err?.message || "The label could not be saved.");
    } finally {
      setLabelSaving(false);
    }
  }

  const shots = mergeVerifiedOutcomes(shotsFromMetrics(metrics), statistics);
  const score = outcomeSummary(shots);

  async function handleUpload(event) {
    event.preventDefault();

    if (uploadInProgress.current) return;

    setError("");

    if (!account || !["player", "coach"].includes(account.role)) {
      setError("Sign in before uploading a video.");
      return;
    }

    if (account.role === "coach" && !selectedPlayerId) {
      setError("Choose a named player profile before analyzing a video.");
      return;
    }

    const validationError = validateVideoFile(file);
    if (validationError) {
      setError(validationError);
      return;
    }

    uploadInProgress.current = true;
    setBusy(true);
    setMetrics(null);
    setJobId("");
    setAnalysisProgress(null);

    const requestId = crypto.randomUUID();
    let polling = true;

    const pollProgress = async () => {
      while (polling) {
        try {
          const snapshot = await fetchAnalysisProgress(requestId);

          if (polling) {
            setAnalysisProgress(snapshot);
          }

          if (snapshot.status === "completed" ||
              snapshot.status === "failed") {
            break;
          }
        } catch (error) {
          // The upload handler may not have registered its
          // request ID yet. The upload promise reports real errors.
        }

        await new Promise(resolve => setTimeout(resolve, 1000));
      }
    };

    const pollingPromise = pollProgress();

    try {
      const id = await uploadVideoForRole(
        file, account.role, selectedPlayerId, undefined, requestId, shootingHand
      );
      setJobId(id);

      // The upload is queued (HTTP 202); one analysis runs at a time on the
      // server. Wait on the job status, then load the metrics once.
      const deadline = Date.now() + 30 * 60 * 1000;
      let finished = false;

      while (Date.now() < deadline) {
        const status = await fetchAnalysisStatus(id);
        setQueuePosition(status.state === "queued" ? status.queue_position : null);

        if (status.state === "failed") {
          throw new Error(failedAnalysisMessage(status));
        }

        if (status.state === "completed") {
          finished = true;
          break;
        }

        await new Promise(resolve => setTimeout(resolve, 2000));
      }

      if (!finished) {
        throw new Error(
          "Analysis results are not ready yet. Save the job ID and try again later."
        );
      }

      const response = await fetch(metricsUrl(id), { cache: "no-store" });

      if (!response.ok) {
        throw new Error(
          `Analysis results request failed (HTTP ${response.status}).`
        );
      }

      setMetrics(await response.json());
      window.dispatchEvent(new CustomEvent("bullseye:analysis-finished"));
    } catch (err) {
      setError(err?.message || "Video analysis failed.");
    } finally {
      polling = false;
      await pollingPromise;
      setQueuePosition(null);
      uploadInProgress.current = false;
      setBusy(false);
    }
  }

  return (
    <main className="bullseye-app">
      <header className="be-game-hud">
        <div className="be-hud-copy">
          <span className="be-kicker">BULLSEYE // COURTSIDE SYSTEM</span>
          <h1>{account.role === "coach" ? "COACH COMMAND" : "PLAYER ONE"}</h1>
          <p>One video. Real shot evidence. Your basketball analysis station.</p>
          <div className="be-hud-flags">
            <span>{account.role.toUpperCase()} MODE</span>
            <span>SHOT LAB / READY</span>
            <span>NO ESTIMATED SCORES</span>
          </div>
        </div>
        
      </header>

      <div className="be-station-grid">
        {account.role === "coach" && (
          <section className="panel be-station be-station--roster">
            <span className="be-step">01 // ROSTER SELECT</span>
            <h2>Choose your athlete</h2>
            <CoachPlayerPicker
              selectedPlayerId={selectedPlayerId}
              onSelect={chooseCoachPlayer}
            />
          </section>
        )}
        <section className="panel upload-panel be-station be-station--shot">
          <span className="be-step">{account.role === "coach" ? "02" : "01"} // SHOT LAB</span>
          <h2>{account.role === "coach" ? "Analyze selected player" : "Analyze your shooting"}</h2>
          <p>Load one basketball shooting video to begin evidence-based analysis.</p>
          <form className="be-upload-form" onSubmit={handleUpload}>
          <input
            type="file"
            accept=".mp4,.mov,.avi,.mkv,video/*"
            onChange={event => setFile(event.target.files?.[0] || null)}
            disabled={busy}
          />
          <label className="be-hand-select">
            Shooting hand
            <select
              value={shootingHand}
              onChange={event => setShootingHand(event.target.value)}
              disabled={busy}
            >
              <option value="right">Right</option>
              <option value="left">Left</option>
            </select>
          </label>
          <button type="submit" disabled={busy || !file || (account.role === "coach" && !selectedPlayerId)}>
            {busy ? "Analyzing video…" : "Analyze video"}
          </button>
        </form>
        <FilmingGuide />
        {busy && <PixelProgress progress={analysisProgress} />}
        {busy && queuePosition && (
          <p className="queue-note" role="status">
            Waiting for the analyser: position {queuePosition} in the queue.
          </p>
        )}
         {busy && (
          <p role="status" aria-live="polite" style={{marginTop:14}}>
            Analyzing your video. Bullseye is processing the footage,
            detecting shots and preparing the annotated results.
            This can take a minute or longer. Keep this tab open.
          </p>
        )}
        {error && <p role="alert" className="error">{error}</p>}
        </section>
      </div>

      {jobId && (
        <section className="panel be-results">
          <span className="be-step">03 // GAME REPLAY</span>
          <h2>Analysis results</h2>
          <p className="job-id">Job ID: {jobId}</p>
          {metrics && <p className="shooting-hand">{shootingHandText(metrics)}</p>}

          {metrics && (
            <>
              <video
                controls
                playsInline
                preload="metadata"
                src={videoUrl(jobId)}
                className="result-video"
              />
              <VerticalDownload key={jobId} jobId={jobId} />

              <Scoreboard
                made={score.madeText}
                attempts={score.attempts}
                percentage={score.accuracyText}
                unverified={score.unverified}
                measured={score.measured}
              />
               <div className="stats-grid">
                <div><small>Attempts</small><strong>{shots.length}</strong></div>
                <div><small>Made</small><strong>{score.madeText}</strong></div>
                <div><small>Missed</small><strong>{score.missedText}</strong></div>
                <div><small>Unverified</small><strong>{score.unverified}</strong></div>
                <div>
                  <small>Verified shooting %</small>
                  <strong>{score.accuracyText}</strong>
                  {!score.measured && <small className="not-measured">not measured yet</small>}
                </div>
              </div>

              {qualityWarnings(metrics).filter(item => item.code !== "no_shots").length > 0 && (
                <div className="be-quality-warnings" role="note">
                  <h3>Video quality</h3>
                  <ul>
                    {qualityWarnings(metrics)
                      .filter(item => item.code !== "no_shots")
                      .map(item => <li key={item.code}>{item.message}</li>)}
                  </ul>
                </div>
              )}

              <TipsPanel jobId={jobId} audience={account.role === "coach" ? "coach" : "player"} />

              <h2>Shot-by-shot breakdown</h2>
              {shots.length > 0 && (
                <p className="shot-label-help">
                  Watch each shot and mark it Made or Missed. Only your
                  marks count towards made, missed and shooting %; Bullseye
                  does not decide makes from the video yet.
                </p>
              )}
              {labelError && <p role="alert" className="error">{labelError}</p>}

              {shots.length === 0
                ? (
                    <>
                      <p>No shooting attempts were identified in this video.
                        The rim or the ball may not have been visible enough.
                        Check the filming guide and try another clip.</p>
                      <FilmingGuide open />
                    </>
                  )
                : shots.map((shot, index) => (
                    <ShotCard
                      key={`${shot?.shot_number ?? index}-${index}`}
                      shot={shot}
                      index={index}
                      onLabel={statistics ? labelShot : null}
                      saving={labelSaving}
                    />
                  ))
              }

              <p className="disclaimer">
                Measurements are descriptive 2D video evidence, not
                calibrated 3D biomechanics. Unverified outcomes are
                excluded from shooting percentage.
              </p>
            </>
          )}
        </section>
      )}
    </main>
  );
}

const style = document.createElement("style");
style.textContent = `
  :root {
    color-scheme: dark;
    font-family: Inter, system-ui, sans-serif;
    background: #0b0e14;
    color: #f2f4f8;
  }
  * { box-sizing: border-box; }
  body { margin: 0; }
  .bullseye-app { max-width: 1080px; margin: auto; padding: 28px 20px 80px; }
  .hero { padding: 55px 0 32px; }
  .eyebrow { color: #f59e0b; letter-spacing: .2em; font-weight: 800; font-size: 12px; }
  h1 { font-size: clamp(36px, 7vw, 66px); line-height: 1.05; margin: 16px 0; }
  h2 { margin: 0 0 20px; }
  p { line-height: 1.6; color: #aab2c2; }
  .panel { background: #151b26; border: 1px solid #2a3445; border-radius: 18px; padding: 24px; margin-top: 24px; }
  .upload-panel form { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; }
  input[type=file] { flex: 1; min-width: 230px; }
  button { background: #f59e0b; border: 0; border-radius: 10px; padding: 14px 22px; font-weight: 800; cursor: pointer; }
  button:disabled { opacity: .55; cursor: wait; }
  .error { color: #ff8f8f; }
  .job-id { font-family: monospace; font-size: 12px; overflow-wrap: anywhere; }
  .result-video { width: 100%; max-height: min(88vh, 920px); background: black; border-radius: 12px; margin-bottom: 22px; }
  .stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 12px; margin-bottom: 36px; }
  .stats-grid > div, .shot-grid > div { background: #202938; border-radius: 12px; padding: 16px; }
  small { display: block; color: #9ba8bb; margin-bottom: 9px; }
  strong { font-size: 24px; }
  .shot-card { border-top: 1px solid #344054; padding: 22px 0; }
  .shot-heading { display: flex; justify-content: space-between; align-items: center; gap: 12px; }
  .shot-outcome { text-transform: capitalize; color: #fbbf24; }
  .shot-label { display: flex; gap: 8px; margin: 10px 0 4px; flex-wrap: wrap; }
  .shot-label button { padding: 6px 14px; opacity: 0.75; }
  .shot-label button[aria-pressed="true"] { opacity: 1; outline: 2px solid #fbbf24; }
  .shot-label-help { color: #aab7cf; font-size: 14px; }
  .shot-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }
  .shot-note, .disclaimer { font-size: 13px; }
  details { margin-top: 16px; }
  summary { cursor: pointer; }
  .be-hand-select { display: flex; align-items: center; gap: 8px; color: #dbe3ef; font-size: 14px; }
  .be-hand-select select { padding: 10px 12px; border-radius: 8px; background: #202938; color: #f2f4f8; border: 1px solid #344054; }
  .shooting-hand { margin: 4px 0 14px; color: #dbe3ef; font-weight: 700; }
  .vertical-download { margin-bottom: 22px; }
  /* Disabled here means "queued" or "preparing": keep the text readable. */
  .arcade-shell .bullseye-app .vertical-download button:disabled { opacity: 1; background: #202938 !important; color: #dbe3ef !important; cursor: progress; }
  .sequence-panel { background: #202938; border-radius: 12px; padding: 14px 16px; margin-top: 16px; }
  .sequence-panel p { margin: 8px 0; }
  .sequence-panel small { margin: 4px 0 0; }
  .sequence-panel .mechanics-list span:last-child { text-align: right; }
  .sequence-panel .sequence-verdict { color: #f2f4f8; }
  .sequence-panel .is-greyed { color: #98a5ba; }
  .sequence-heading { display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; color: #dbe3ef; }
  .sequence-heading strong { font-size: 17px; }
  .tips-panel { margin-bottom: 32px; }
  .tips-empty { border: 1px dashed #3b475c; border-radius: 12px; padding: 16px 18px; background: #182030; }
  .tips-empty strong { font-size: 17px; color: #dbe3ef; }
  .tips-empty p { margin: 6px 0 0; }
  .tips-list { list-style: none; padding: 0; margin: 0; display: grid; gap: 12px; }
  .tips-list li { background: #202938; border-radius: 12px; padding: 14px 16px; }
  .tips-list p { margin: 6px 0 0; color: #dbe3ef; }
  .tip-heading { display: flex; justify-content: space-between; gap: 12px; font-weight: 700; flex-wrap: wrap; }
  .tip-confidence { font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: #9ba8bb; }
  .tip-confidence--moderate { color: #fbbf24; }
  .tips-list p.tip-confidence-reason { font-size: 13px; color: #9ba8bb; margin-top: 4px; }
  .history-table { width: 100%; border-collapse: collapse; }
  .history-table th, .history-table td { text-align: left; padding: 10px 8px; border-bottom: 1px solid #2a3445; }
  .history-table th { color: #9ba8bb; font-size: 13px; font-weight: 600; }
  .history-table button { padding: 8px 14px; }
  .history-note button { padding: 6px 12px; margin-left: 8px; }
  @media (max-width: 640px) {
    .history-table thead { display: none; }
    .history-table, .history-table tbody, .history-table tr, .history-table td { display: block; width: 100%; }
    .history-table tr { border-bottom: 1px solid #2a3445; padding: 10px 0; }
    .history-table td { border: 0; padding: 4px 0; display: flex; justify-content: space-between; gap: 12px; }
    .history-table td::before { content: attr(data-label); color: #9ba8bb; font-size: 12px; }
    .history-table td.history-open { justify-content: flex-end; }
    .history-table td.history-open::before { content: none; }
  }
  .mechanics-list > div { display: flex; justify-content: space-between; gap: 20px; padding: 9px 0; border-bottom: 1px solid #344054; }
`;
document.head.appendChild(style);

function PreviousAnalysisRecovery({ onRecovered }) {
  const [savedJobId, setSavedJobId] = React.useState("");
  const [recoveryError, setRecoveryError] = React.useState("");
  const [recovered, setRecovered] = React.useState(null);

  async function recover() {
    const id = savedJobId.trim();

    if (!/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(id)) {
      setRecoveryError("Enter a valid analysis job ID.");
      return;
    }

    setRecoveryError("");

    try {
      const response = await fetch(metricsUrl(id), { cache: "no-store" });

      if (!response.ok) {
        throw new Error("Completed analysis not found for this job ID.");
      }

      const data = await response.json();
      setRecovered({ id, data });
      onRecovered(id, data);
    } catch (error) {
      setRecoveryError(error.message);
    }
  }

  return (
    <section className="be-archive">
      <span className="be-kicker">ARCHIVE // SAVED REPLAY</span>
      <h3>Load previous analysis</h3>
      <p>Enter a completed job ID to access its saved results.</p>
      <input
        value={savedJobId}
        onChange={event => setSavedJobId(event.target.value)}
        placeholder="Analysis job ID"
        aria-label="Analysis job ID"
      />
      <button type="button" onClick={recover}>Find analysis</button>
      {recoveryError && <p role="alert">{recoveryError}</p>}
      {recovered && (
        <div>
          <p>Analysis found: {recovered.id}</p>
          <a href={metricsUrl(recovered.id)} target="_blank" rel="noreferrer">
            View saved metrics
          </a>
          {" / "}
          <a href={videoUrl(recovered.id)} target="_blank" rel="noreferrer">
            View analyzed video
          </a>
        </div>
      )}
    </section>
  );
}
function AuthenticatedDashboard({ account }) {
  return (
    <>
      <App account={account} />
      <HistoryPanel isCoach={account.role === "coach"} />
      <PreviousAnalysisRecovery
        onRecovered={(id, data) => window.dispatchEvent(
          new CustomEvent("bullseye:recovered", {
            detail: { id, data }
          })
        )}
      />
    </>
  );
}

createRoot(document.getElementById("root")).render(
  <ArcadeShell renderDashboard={account => <AuthenticatedDashboard account={account} />} />
);