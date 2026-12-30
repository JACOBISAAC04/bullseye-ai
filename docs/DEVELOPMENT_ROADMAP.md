# Bullseye — Development Roadmap

> Written during private development. Commit hashes, branches and PR numbers refer to that private repository.

Based on the 2026-11-22 audit of `phase-6-player-feedback` @ `1da8dbe`. Each item is tagged with one of:
**[Existing unfinished]** · **[Bug fix]** · **[Technical improvement]** · **[New feature]** · **[Optional]**.
Audit IDs (C1, H2…) refer to `docs/PROJECT_AUDIT.md`. When a milestone is done, mark it with the commit hash. Do not delete it.

**Update 2026-11-22 (second pass):** M0.1 and M0.2 are done; M5 and M6 are partly present as experimental or unmounted code; D3 and D6 were revised (see `DEVELOPMENT_STATUS.md`).

```mermaid
flowchart LR
    M0[M0 Stabilise] --> M1[M1 Evaluation set]
    M1 --> M2[M2 Metrics & phases]
    M1 --> M3[M3 Ball detector + tracking]
    M1 --> M4[M4 Pose]
    M3 --> M5[M5 Make/miss]
    M2 & M3 & M4 --> M5
    M0 --> M6[M6 Async jobs & access]
    M5 & M6 --> MVP((MVP))
    MVP --> M7[M7 Actionable feedback]
    M7 --> M8[M8 Profiles & progress]
    M8 --> M9[M9 LLM coaching assistant]
    MVP --> M10[M10 Performance & deploy]
```

## MVP definition
A player uploads a shooting video and, within a few minutes, gets:
- every shot detected (shot recall ≥ 90 % on the evaluation set);
- made/missed per shot;
- correct set, release and follow-through frames (median error ≤ 3 frames);
- validated per-shot metrics plus a consistency summary;
- the annotated video in a browser page.

It runs as an async job with a per-job access token. Voice is optional.

**Long-term version:** multi-session player profiles, progress tracking, actionable source-linked cues, drill plans, and an LLM assistant that explains trends. Optionally mobile capture and cloud deployment.

---

## Priority 0 — Critical

### M0. Stabilise the existing project
| Field | Detail |
|---|---|
| Objective | A fresh clone builds, tests pass, and `main` holds the latest work |
| Tasks | 0.1 **[Existing unfinished]** Recover and commit `identity_bound_queue.py`, `leased_job_worker.py`, `coaching_explainer_v4.py` and `gemini_tts.py` (C1), or, with owner approval, delete the dependent modules and tests. 0.2 **[Bug fix]** Fix `requirements.txt`: one OpenCV package, add `imageio-ffmpeg`, add `requirements-dev.txt` with pytest, state the Python version (H6). 0.3 **[Bug fix]** Delete the frame 255–280 debug block (M1) and fix or remove the two crashing root scripts (M9). 0.4 Run the full suite on Windows and one real video through the API; record timings and shot counts in `DEVELOPMENT_STATUS.md`. 0.5 Open a PR `phase-6-player-feedback → main` and merge it (C2). 0.6 **[Technical improvement]** Add GitHub Actions CI running pytest (M11) |
| Dependencies | Owner access to the local working copy |
| Deliverables | Merged `main`, green CI, updated status doc |
| Acceptance | `git clone` → `pip install -r requirements.txt -r requirements-dev.txt` → `pytest tests` passes with 0 collection errors; `video3.mp4` → 2 shots, `video8.mp4` → 1 shot |
| Testing | full pytest; manual API run on 2 known clips; visual check of the rendered video |
| Complexity / risk | Low / the missing files may be lost |
| **Status (2026-11-22)** | **0.1 DONE `820192b`** (files existed locally). **0.2 DONE `e4d99f3`**: one OpenCV, numpy 1.26.4, argon2-cffi/imageio-ffmpeg/pytest added, Python 3.11 stated; no separate dev file, and `openvino` still missing (audit H8). **0.3 partial:** frame 255–280 block removed in `42cdc4f`; root scripts still crash. **0.4 partial:** full suite green on Windows (1510 backend + 56 frontend tests), real-video run not yet done. 0.5 open: push and PR need owner approval and must target `origin/main`. 0.6 open. **0.7 [Bug fix] DONE `789c4e7`:** the default ball runtime is loadable from a clone (audit H8) |

### M1. Ground-truth evaluation set and harness
| Field | Detail |
|---|---|
| Objective | Measure accuracy so every later change is evidence-based (C3) |
| Tasks | **[New feature]** 1.1 Collect 20–30 clips (side-on and 45°, near and far, indoor and outdoor, left- and right-handed shooters, several shots each). 1.2 Label `backend/eval/labels/<clip>.shots.json` per clip (tool: `python -m tools.label_shots`): start, set, release, end frames, made/missed, shooting arm. 1.3 Label ball boxes on about 300 frames, including in-flight ones. 1.4 `backend/tools/evaluate.py`: shot precision/recall (match by release frame ±5), release/set error, ball detection precision/recall at IoU 0.5, per-stage timings, results to `backend/eval/results/<date>_<commit>.json`. 1.5 Store the clips outside Git (`path/to/clips`) with relative names and checksums in `backend/eval/manifest.json` |
| Dependencies | M0 |
| Deliverables | dataset manifest, labels, harness, baseline report for the current models |
| Acceptance | one command produces a baseline report; numbers recorded in `README.md` §25 |
| Testing | unit tests for the matching and metric code in the harness |
| Complexity / risk | Medium (labelling time) / label consistency |
| Status (2026-11-22, branch `m1-evaluation`) | **In progress.** Done: label format + manifest (`01d9282`), labelling tool (`fa043e2`), saved-results harness with shot P/R/F1, release/start/end error, arm and outcome tables (`23439ff`), `run_full_analysis(output_root=...)` (`90266cf`), B6 fix (`77c87e3`), 2 clips labelled (video3, video8), a first 2-clip result (`14d83f7`) and `evaluate.py --run` (`8677ad5`, per-clip timings included). Open: collect and label clips (1.1–1.2), ball boxes (1.3), ball P/R (1.4), baseline report |

---

## Priority 1 — High

### M2. Fix metric semantics and per-shot phase detection
| Field | Detail |
|---|---|
| Objective | Each metric measures what its name says (H2, H4, M3) |
| Tasks | **[Bug fix]** 2.1 Trajectory velocities: use only observed points at or after release. 2.2 Store `{side}_hip_angle` in pose frames. 2.3 Unify `time = (frame-1)/fps`. **[Technical improvement]** 2.4 A per-shot phase detector: set = minimum ball y / maximum knee flexion in [start, release]; follow-through = peak elbow extension within 0.5 s after release (reuse `follow_through_evidence.py`). *Progress: set and follow-through detected per shot (`5fdbd93`); follow-through refined to the onset of the extension plateau, within 5° of the peak (`244e353`). Provisional on M1 dev with unverified Claude-draft labels; not yet validated.* 2.5 Remove `ShootingPhaseDetector` from the pipeline, or make it non-fatal. **[New feature]** 2.6 Release time (set→release ms), knee-bend depth and lead time, consistency summary across shots. 2.7 Wire `single_video_shot_analysis` output into the job folder as `shot_evidence.json` **[Existing unfinished]** |
| Files | `shooting_metrics.py`, `pose_analyzer.py`, `ball_analyzer.py`, `video.py`, the renderer, new `phase_detection.py`; coaching modules may need key updates |
| Dependencies | M1 |
| Acceptance | median set/release/follow-through error ≤ 3 frames on M1; the coaching pipelines still pass; schema versions bumped where output shapes change |
| Testing | new unit tests with `PoseAnalyzer`-shaped fixtures; M1 harness before and after |
| Complexity / risk | Medium / downstream coaching modules read these keys |
| Status (2026-11-22, branch `m1-evaluation`) | **In progress.** 2.1 done (`78b41be`), 2.3 done (`057190e`); M1 `--run` unchanged for shots and release. 2.2 was done earlier (`42cdc4f`). Open: 2.4 per-shot phases (B3) |

### M3. Ball detection and tracking
| Field | Detail |
|---|---|
| Objective | Reliable ball positions for small, fast, partially occluded balls (H5) |
| Tasks | **[New feature]** 3.1 Build a dataset from your footage (start from the ~480 frames plus M1 frames; add hard negatives such as heads and lights). 3.2 Train YOLO26s and YOLO11s at imgsz 960 (about 80 epochs, early stopping) on Colab; also evaluate the current `ball.pt`. 3.3 Pick a model by M1 recall/precision **and** CPU latency. 3.4 Write `MODEL_CARD.md` and commit the training notebook. **[Technical improvement]** 3.5 Keep the top-k candidates; add a Kalman (constant-acceleration) tracker to replace `remove_ball_outliers`; fill flight gaps with a parabolic fit; add confidence decay |
| Dependencies | M1 |
| Acceptance | ball recall ≥ 85 % in flight frames at IoU 0.5 on M1 (provisional target; set it properly once the baseline is known); shot recall does not drop |
| Testing | M1 harness; tracker unit tests on synthetic parabolas with dropouts and decoys |
| Complexity / risk | Medium–High / Colab free-tier limits |

### M4. Pose estimation robustness
| Field | Detail |
|---|---|
| Objective | Correct shooter, stable keypoints, future-proof API (H3) |
| Tasks | **[Bug fix]** 4.1 Remove the hard-coded `video3.mp4` crop. **[Technical improvement]** 4.2 Shooter selection = the person box closest to the ball during possession. 4.3 One-Euro smoothing on keypoints. 4.4 Prototype the MediaPipe Tasks port and YOLO26-pose behind one `PoseBackend` interface producing the same frame dict. 4.5 Compare them on M1 (keypoint visibility at release, release-frame agreement, speed). **Decision D5:** YOLO26-pose is the default pick unless the MediaPipe Tasks port is measurably better |
| Dependencies | M1 |
| Acceptance | same pose-frame contract; the chosen backend is at least as good as the current one on every M1 metric |
| Complexity / risk | Medium / angle values shift and need re-baselining |

### M5. Make/miss classification
| Field | Detail |
|---|---|
| Objective | Shot outcome per shot (H7) |
| Tasks | **[New feature]** a rule-based classifier: after an observed near-rim point, the ball passes below the rim center inside the rim's x-range within N frames → make; it rises or exits sideways → miss; otherwise unknown. Report a confidence. Optional later: a small classifier on a rim crop |
| Dependencies | M3 (ball tracking), hoop detection |
| Acceptance | ≥ 90 % accuracy on M1 shots with a visible rim; "unknown" reported instead of guessing when the rim is not visible |
| Note | Changes `shot_outcome: "unknown"` in the evidence contract. **Approved as decision D3** (2026-11-22): output `made | missed | unknown` |
| Status (2026-11-22) | **`EXPERIMENTAL` code present (`5e87da3`):** rim-crossing and post-crossing evidence, a detector that currently returns only `unknown`, and statistics over human-verified labels (`GET /api/jobs/{id}/shot-statistics`). M5 now means: enable made/missed in the detector and validate it on M1 |

---

## Priority 2 — Medium

### M6. Async jobs and access control
**[Existing unfinished]** Wire `atomic_job_submission`, `single_attempt_queue`, `safe_job_status` and `job_access_capabilities` (after M0.1). `POST /video/analyze` returns 202 with `{job_id, access_token}`; a worker process runs the pipeline; add `GET /jobs/{id}` with status; result routes require the token; add an upload size/duration cap and a retention cleanup job.
*Acceptance:* two concurrent uploads do not block the API; results return 401 without a token; a crashed worker leaves the job in `needs_review`, never silently retried.
*Status (2026-11-22):* access control is **done differently**: session accounts with an ownership guard on result routes and authenticated uploads with a 250 MiB cap (`efd46fb`, `42cdc4f`). The queue and worker modules are restored and tested but **not mounted**; analysis is still synchronous. **Update 2026-12-02:** analysis is queued (`a3c6576`, new `analysis_jobs.py`, one in-process worker; the older prototypes stay unmounted).

### M7. Visualisation and actionable feedback
**[Technical improvement]** Build a single results page (extend `voice_player.html` or a small frontend) showing the video, per-shot cards, metrics and consistency. **[New feature]** Add a rules table that converts metrics plus the player's own baseline into specific cues, each source-linked and carrying a confidence; keep the "unknown when unobserved" behaviour. Freeze and consolidate the existing Phase 4/5 modules into it (audit M7). Consolidate the voice paths into one cross-platform TTS backend (audit M4).
*Acceptance:* every cue traces to a metric value, an evidence frame and a source; no cue is emitted when the evidence state is not `observed`. **Approved as decision D4** (evidence-gated corrections only, compared to the player's baseline or a sourced range; no universal ideal angles). The results page follows **D6 (revised 2026-11-22)**: the existing Vite frontend with local accounts; security review of auth before any non-local deployment.

### M8. Player profiles and progress tracking
**[New feature]** Store player, session, shot and metric records (SQLite first, with migrations); attach jobs to a player; add a trends API (make %, release time, release-angle consistency over sessions); show charts on the results page.
*Acceptance:* uploading three sessions shows correct per-session aggregates and trend lines.

### Technical debt bundle (do these alongside M2–M8 as files are touched)
- `logging` instead of `print` (audit M1)
- `config.py` with absolute paths (M5)
- shared geometry and id helpers (M8)
- move legacy files to `backend/legacy/` (M9)
- pose frames saved to a file instead of embedded in the response (M6)
- drop the `_pose.mp4` side file (M2)

---

## Priority 3 — Long term

### M9. LLM coaching assistant
**[Optional]** One LLM step that turns structured findings and history into explanations, using the existing approved-facts validation pattern. Later, a tool-using assistant that can query history and assemble drill plans from a curated drill library. No multi-agent system unless a concrete need appears.

### M10. Performance and deployment
**[Technical improvement]**
- Decode each video once and share frames across stages.
- Run person detection every N frames with tracking.
- Use GPU when available.
- Batch YOLO inference.
- Export the detector to ONNX or OpenVINO for CPU.
- Write a Dockerfile. **Done 2026-12-02** (`0140899`: `backend/Dockerfile`, `frontend/Dockerfile`, `compose.yaml`).
- Pick a hosting target (approval needed).

*Target:* a 30-second 1080p clip analysed in under 60 s on a mid-range GPU (to be confirmed against measured baselines).

---

## Recommended next steps

1. ~~**First task:** M0.1, recover the four missing modules from your laptop and push them.~~ Done `820192b` (not yet pushed).
2. **Next tasks (2026-11-22):** real-video run (M0.4) → push and PR to `origin/main` (M0.5) → M1 build the evaluation set.
3. **Do not change yet:** model weights, MediaPipe version, ShotTracker thresholds, coaching contracts. Wait until M1 can measure the effect.
4. **Test before further development:** full pytest; `video3.mp4` (2 shots) and `video8.mp4` (1 shot) through the API; watch the rendered videos.
5. **Decisions:** made on 2026-11-22 as D1–D7 (see `DEVELOPMENT_STATUS.md`). Still open: how much labelling effort to put into ball-detector retraining, and deployment.
6. **Sequence:** M0 → M1 → (M2 ∥ M3 ∥ M4) → M5 → M6 → MVP → M7 → M8 → M9/M10.
