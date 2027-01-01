import "./arena_night.css";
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
import AnalysisProgress from "./AnalysisProgress.jsx";
import { shotIndexAtTime, shotStartSeconds, videoTiming } from "./current_shot.js";
import { countParts, powerChainBars, shotGauges, stripPercent, videoCaption } from "./arena_results.js";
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
  shootingHandText,
  elbowSetToReleaseChange,
  canLabelOutcomes,
  mechanicsRows,
  MIN_VERIFIED_FOR_PERCENT
} from "./analysis.js";
import { FILMING_GUIDE_TITLE, FILMING_TIPS } from "./filming_guide.js";
import { HISTORY_URL, historyRows, tipsPanelState, tipsUrl } from "./tips_history.js";

function FilmingGuide({ open = false }) {
  return (
    <details className="filming-guide" open={open}>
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

// A scoreboard number that counts up once (CSS only, see arena_night.css).
function Score({ label, value }) {
  const parts = countParts(value);
  return (
    <div className="score">
      <small>{label}</small>
      <strong>
        {parts ? (
          <>
            <span className="sr-only">{value}</span>
            <span key={value} className="count" style={{ "--to": parts.count }} aria-hidden="true" />
            <span aria-hidden="true">{parts.rest}</span>
          </>
        ) : value}
      </strong>
    </div>
  );
}

// Semicircle from 0 to the end of the scale. No target zone: Bullseye does
// not claim ideal angles.
function Gauge({ gauge }) {
  return (
    <div className="gauge">
      <svg viewBox="0 0 120 68" aria-hidden="true" focusable="false">
        <path className="gauge-track" d="M10 60a50 50 0 0 1 100 0" />
        <path
          className="gauge-value"
          d="M10 60a50 50 0 0 1 100 0"
          pathLength="100"
          style={{ "--value": gauge.percent, stroke: gauge.color }}
        />
      </svg>
      <strong>{gauge.valueText}</strong>
      <span className="gauge-scale" aria-hidden="true"><span>0°</span><span>{gauge.max}°</span></span>
      <small>{gauge.label}</small>
    </div>
  );
}

function ShotCard({ shot, index, onLabel, saving }) {
  const trajectory = shot?.trajectory_2d;
  const mechanics = shot?.mechanics?.metrics || {};
  const rows = mechanicsRows(shot);
  const measurements = videoMeasurementRows(shot);
  const outcome = validatedOutcome(shot);

  const gauges = shotGauges(shot);

  // Set point -> release (owner, 2026-12-21); null without an observed set point.
  const elbowChange = elbowSetToReleaseChange(shot);

  const trajectoryObserved = trajectory?.status === "observed_descriptive_only";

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

      {/* Shown only when there is a value; the rest is in the evidence list. */}
      {gauges.length > 0 && (
        <div>
          <div className="gauges">
            {gauges.map(gauge => <Gauge key={gauge.key} gauge={gauge} />)}
          </div>
          <p className="shot-note">2D image angles, uncalibrated. The scale is not a target.</p>
        </div>
      )}
      {(elbowChange !== null || trajectoryObserved) && (
        <div className="mechanics-list">
          {elbowChange !== null && (
            <div className="is-observed">
              <span>Elbow angle change, set → release (2D)</span>
              <span>{elbowChange.toFixed(1)}°</span>
            </div>
          )}
          {trajectoryObserved && (
            <div className="is-observed"><span>Ball trajectory</span><span>Observed (2D)</span></div>
          )}
        </div>
      )}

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
          <p className="shot-note">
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
        <h3>Power chain</h3>
        <small>Kinematic sequence (2D)</small>
      </div>
      <p className="sequence-verdict">{sequence.verdict}</p>
      {sequence.armNote && <p>{sequence.armNote}</p>}
      <div className="chain">
        {powerChainBars(sequence).map(row => (
          <div key={row.joint} className={row.greyed ? "chain-row is-greyed" : "chain-row"}>
            <span>{row.label}</span>
            <span className="chain-value">{row.valueText}</span>
            {row.percent !== null && (
              <span className="chain-track" aria-hidden="true">
                <span style={{ width: `${row.percent}%`, background: row.color, "--delay": `${row.delay}s` }} />
              </span>
            )}
            {row.reason && <small>{row.reason}</small>}
          </div>
        ))}
        {sequence.hiddenText && <p className="chain-hidden">{sequence.hiddenText}</p>}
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
      <h2>Coach's corner</h2>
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
      // The results section exists only after React has shown the analysis.
      setTimeout(() => document.getElementById("results")?.scrollIntoView(), 0);
    } catch {
      setLoadError("That analysis could not be opened right now.");
    } finally {
      setOpening("");
    }
  }

  return (
    <section className="panel">
      <h2>Game log</h2>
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
              <th aria-label="Open"></th>
            </tr>
          </thead>
          <tbody>
            {rows.map(row => (
              <tr key={row.jobId}>
                <td className="num" data-label="Date">{row.date}</td>
                {isCoach && <td data-label="Player">{row.player}</td>}
                <td data-label="Status">{row.stateText}</td>
                <td className="num" data-label="Shots">{row.shotsText}</td>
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

function Scoreboard({ shots }) {
  const score = outcomeSummary(shots);
  return (
    <div>
      <section className="scoreboard" aria-label="Verified shooting statistics">
        <Score label="Attempts" value={score.attempts} />
        <Score label="Made" value={score.madeText} />
        <Score label="Missed" value={score.missedText} />
        <Score label="Unverified" value={score.unverified} />
        <Score label="Verified shooting %" value={score.accuracyText} />
      </section>
      <p className="session-note">
        {score.measured
          ? (score.verified < MIN_VERIFIED_FOR_PERCENT
            ? `Shooting % appears after ${MIN_VERIFIED_FOR_PERCENT} verified shots.`
            : "Shooting % leaves out unverified shots.")
          : "Made, missed and shooting % are not measured yet: shot outcomes are not detected automatically."}
      </p>
    </div>
  );
}

// The video with the card of the shot being played beside it.
function ShotReplay({ jobId, metrics, shots, onLabel, saving, labelError, children }) {
  const [current, setCurrent] = useState(0);
  const video = React.useRef(null);
  const holding = React.useRef(false);  // the pointer is on the card
  const timing = React.useMemo(() => videoTiming(metrics), [metrics]);
  const [seconds, setSeconds] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [size, setSize] = useState(null);   // of the rendered video
  // The caption follows the video itself, also while the card is held still.
  const caption = videoCaption(shots, seconds, timing);
  const index = Math.min(current, Math.max(0, shots.length - 1));

  function followVideo() {
    if (video.current) setSeconds(video.current.currentTime);
    // Never swap the card under the pointer: a click on Made or Missed must
    // land on the shot the user is looking at.
    if (holding.current || !video.current) return;
    const playing = shotIndexAtTime(shots, video.current.currentTime, timing);
    if (playing !== null) setCurrent(playing);
  }

  function choose(position) {
    setCurrent(position);
    const seconds = shotStartSeconds(shots[position], timing);
    if (seconds !== null && video.current) video.current.currentTime = seconds;
  }

  return (
    <>
    <Scoreboard shots={shots} />
    <div className="replay">
      <div className="replay-video">
        <div className="screen" style={size ? { "--ratio": size.width / size.height } : undefined}>
          <video
            ref={video}
            controls
            playsInline
            preload="metadata"
            src={videoUrl(jobId)}
            className="result-video"
            onTimeUpdate={followVideo}
            onPlay={() => setPlaying(true)}
            onPause={() => setPlaying(false)}
            onLoadedMetadata={event => setSize({
              width: event.currentTarget.videoWidth,
              height: event.currentTarget.videoHeight
            })}
          />
          {size && caption && (
            <div
              key={caption.key}
              className={playing ? "lower-third is-live" : "lower-third"}
              style={{ "--strip": `${stripPercent(metrics?.input_quality?.video, size)}%` }}
              aria-hidden="true"
            >
              <strong><i className="live-dot" />{caption.title}</strong>
              {caption.detail && <span>{caption.detail}</span>}
            </div>
          )}
        </div>
        <VerticalDownload jobId={jobId} />
      </div>

      <div className="shot-side">
        {shots.length === 0 ? (
          <>
            <p>No shooting attempts were identified in this video.
              The rim or the ball may not have been visible enough.
              Check the filming guide and try another clip.</p>
            <FilmingGuide open />
          </>
        ) : (
          <>
            <div className="shot-tabs" role="group" aria-label="Choose a shot">
              {shots.map((shot, position) => (
                <button
                  key={`${shot?.shot_number ?? position}-${position}`}
                  type="button"
                  aria-label={`Shot ${shot?.shot_number ?? position + 1}`}
                  aria-current={position === index}
                  onClick={() => choose(position)}
                >
                  {shot?.shot_number ?? position + 1}
                </button>
              ))}
            </div>
            <div
              onPointerEnter={() => { holding.current = true; }}
              onPointerLeave={() => { holding.current = false; }}
              onPointerCancel={() => { holding.current = false; }}
            >
              <ShotCard
                key={index}
                shot={shots[index]}
                index={index}
                onLabel={onLabel}
                saving={saving}
              />
            </div>
            {labelError && <p role="alert" className="error">{labelError}</p>}
            {onLabel && (
              <p className="shot-note">
                Watch each shot and mark it Made or Missed. Only your
                marks count towards made, missed and shooting %; Bullseye
                does not decide makes from the video yet.
              </p>
            )}
          </>
        )}
      </div>

      <div className="replay-more">{children}</div>
    </div>
    </>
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
  const [shootingHand, setShootingHand] = useState("");   // no default: it must be chosen

  function chooseCoachPlayer(playerId) {
    if (uploadInProgress.current) return;
    if (playerId !== selectedPlayerId) setShootingHand("");   // another shooter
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
        if (active) setLabelError("The verified made/missed results could not be loaded.");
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

  // Made/Missed buttons: owner/admin labelling only (server allowlist,
  // BULLSEYE_OUTCOME_LABELLERS); the PUT route enforces it as well.
  const canLabel = canLabelOutcomes(account);
  const shots = mergeVerifiedOutcomes(shotsFromMetrics(metrics), statistics);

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

    if (!shootingHand) {
      setError("Choose the shooting hand: right or left.");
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
    <main className="stack">
      <header className="dash-head">
        <h1>{account.role === "coach" ? "Coach dashboard" : "Your shot lab"}</h1>
        <p>Upload one video and see what it shows about each shot. What it cannot show stays unmeasured.</p>
      </header>

      {account.role === "coach" && (
        <section className="panel">
          <h2>Choose a player</h2>
          <CoachPlayerPicker
            selectedPlayerId={selectedPlayerId}
            onSelect={chooseCoachPlayer}
          />
        </section>
      )}

      <section className="panel">
        <h2>{account.role === "coach" ? "Analyze the selected player" : "Analyze your shooting"}</h2>
        <p>Load one basketball shooting video. MP4, MOV, AVI or MKV.</p>
        <form className="upload-form" onSubmit={handleUpload}>
          <label>
            Video file
            <input
              type="file"
              accept=".mp4,.mov,.avi,.mkv,video/*"
              onChange={event => setFile(event.target.files?.[0] || null)}
              disabled={busy}
            />
          </label>
          <label>
            Shooting hand
            <select
              value={shootingHand}
              onChange={event => setShootingHand(event.target.value)}
              disabled={busy}
              required
            >
              <option value="" disabled>Choose…</option>
              <option value="right">Right</option>
              <option value="left">Left</option>
            </select>
          </label>
          <button
            type="submit"
            className="primary"
            disabled={busy || !file || !shootingHand || (account.role === "coach" && !selectedPlayerId)}
          >
            {busy ? "Analyzing video…" : "Analyze video"}
          </button>
        </form>
        <FilmingGuide />
        {busy && <AnalysisProgress progress={analysisProgress} />}
        {busy && queuePosition && (
          <p className="status-note" role="status">
            Waiting for the analyser: position {queuePosition} in the queue.
          </p>
        )}
        {busy && (
          <p className="status-note" role="status" aria-live="polite">
            Analyzing your video. Bullseye is processing the footage,
            detecting shots and preparing the annotated results.
            This can take several minutes. Keep this tab open.
          </p>
        )}
        {error && <p role="alert" className="error status-note">{error}</p>}
      </section>

      {jobId && (
        <section className="panel" id="results">
          <div className="results-head">
            <h2>Analysis results</h2>
            <div className="results-meta">
              {metrics && <span>{shootingHandText(metrics)}</span>}
              <small className="job-id">Job ID: <span className="num">{jobId}</span></small>
            </div>
          </div>

          {!metrics && busy && <p>The results appear here when the analysis finishes.</p>}
          {metrics && (
            <>
              <ShotReplay
                key={jobId}
                jobId={jobId}
                metrics={metrics}
                shots={shots}
                onLabel={statistics && canLabel ? labelShot : null}
                saving={labelSaving}
                labelError={labelError}
              >
                {qualityWarnings(metrics).filter(item => item.code !== "no_shots").length > 0 && (
                  <div className="quality-note" role="note">
                    <h3>Video quality</h3>
                    <ul>
                      {qualityWarnings(metrics)
                        .filter(item => item.code !== "no_shots")
                        .map(item => <li key={item.code}>{item.message}</li>)}
                    </ul>
                  </div>
                )}

                <TipsPanel jobId={jobId} audience={account.role === "coach" ? "coach" : "player"} />
              </ShotReplay>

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
    <section className="panel">
      <h2>Load a previous analysis</h2>
      <p>Enter a completed job ID to access its saved results.</p>
      <div className="archive-form">
        <input
          value={savedJobId}
          onChange={event => setSavedJobId(event.target.value)}
          placeholder="Analysis job ID"
          aria-label="Analysis job ID"
        />
        <button type="button" onClick={recover}>Find analysis</button>
      </div>
      {recoveryError && <p role="alert" className="error status-note">{recoveryError}</p>}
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
    <div className="stack">
      <App account={account} />
      <HistoryPanel isCoach={account.role === "coach"} />
      <PreviousAnalysisRecovery
        onRecovered={(id, data) => window.dispatchEvent(
          new CustomEvent("bullseye:recovered", {
            detail: { id, data }
          })
        )}
      />
    </div>
  );
}

createRoot(document.getElementById("root")).render(
  <ArcadeShell renderDashboard={account => <AuthenticatedDashboard account={account} />} />
);