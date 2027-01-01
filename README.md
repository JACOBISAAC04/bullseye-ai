# Bullseye — AI Basketball Shooting Analysis & Coaching

**Bullseye analyses a basketball shooting video and gives feedback limited to what it actually measured.** Upload a short side-view clip of a jump shot; Bullseye finds each shot, tracks the ball, measures the shooting arm and legs at set point and release, and shows an annotated replay with per-shot numbers and evidence-gated suggestions. When it cannot see something, it says so instead of guessing.

> **Live demo: <https://bullseye-jacob.centralindia.cloudapp.azure.com>** (may be offline between demos) · Status: student project, MVP deployed 2026-12 · Not validated for coaching use · Licence: [AGPL-3.0](LICENSE), third-party credits in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
>
> **The ball detector is not included in this repository**, so a fresh clone cannot analyse a video until you train one: see [Ball model](#ball-model-not-included).

Screenshots (2027-01-01, local build showing saved analysis results; the player shown is the author):

| Welcome | Results (annotated replay) | Results on a phone |
|---|---|---|
| ![Welcome page](docs/screenshots/welcome_1280.png) | ![Results page with annotated replay](docs/screenshots/results_1280.png) | ![Results page at 390 px](docs/screenshots/results_390.png) |

### What it does
- **Shot detection:** splits a clip into shots (start, release, end frame) from ball flight towards the rim.
- **Form measurement:** elbow, knee and hip angles at set point and release on the declared shooting side (pose from MediaPipe; an angle is left empty when a joint is not clearly visible, not guessed).
- **Evidence-gated tips (`EXPERIMENTAL`):** a suggestion appears only when the metric was observed (never interpolated), compared with the median of the same player's shots in that video (at least 3 shots, deviation over 5°), shown with its confidence and worded as a suggestion. No "ideal angle" claims.
- **Accounts:** player and coach roles (a coach uploads for named player profiles); each account sees only its own analyses and history.
- **Shot outcome (made/missed):** in the code but `EXPERIMENTAL`; it reports `unknown` today because it has not met the 80 % accuracy bar (decision D3).

### Stack
Python 3.11 · FastAPI · MediaPipe 0.10.21 (pose) · Ultralytics YOLO (YOLO26 person and rim detectors; a project ball detector, not included, run as an OpenVINO export) · OpenCV · SQLite (accounts, job queue) · React 19 + Vite 7 · Docker Compose with Caddy (HTTPS) on an Ubuntu VM. Full versions: [§5](#5-technology-stack).

### Architecture
```
Browser (React) ──HTTPS──► Caddy ──► FastAPI ──► SQLite job queue ──► one worker: run_full_analysis
                                       │                                   │
                                accounts, ownership              orientation → quality gate → person boxes
                                guard on every result            → pose → ball → rim → shot tracker
                                route                            → metrics → annotated video (H.264)
                                                                 → coaching reports → tips
                                                                 (JSON + MP4 per job, read by the results page)
```
One pipeline, one queued worker; coaching modules read the saved JSON and never re-run detectors. Details: [§7](#7-system-architecture) and [§8](#8-end-to-end-workflow).

### Measured results
All numbers come from the M1 evaluation harness (`python -m tools.evaluate --run`, shots matched by release frame within ±5 frames). Nothing here is validated on a large or independent dataset. **These numbers were measured with the original ball detector, which is not in this repository; a ball model you train yourself will give different results.** The evaluation clips are not included either.

| What | Result | Data | Source |
|---|---|---|---|
| Shot detection, dev set | precision **1.00**, recall **0.65** (11/17), F1 0.79; release-frame error median 1, p90 3 frames | 8 clips, 17 owner-verified shots; also used for tuning, so optimistic | `backend/eval/results/2026-12-05_081715_112bd23_e9c4881f.json` |
| Shot detection, test set | precision **0.83**, recall **0.36** (10/28), F1 0.50; release-frame error median 1, p90 3 frames | 11 clips, 28 shots; **provisional**: only 5 shots are owner-verified, 23 are unverified drafts | `backend/eval/results/2026-12-05_084013_112bd23_90586c41.json` |
| Shot detection, two side-view clips with declared hand | 7/7 shots, 0 false positives; release-frame error median 1, max 2 | video1 (owner-verified) + test08 (unverified draft labels) | `backend/eval/results/2026-12-16_095544_44fb0c0_884ccdda.json` |
| Shot outcome (made/missed) | **not measured as accurate**: the detector returns `unknown` | — | [`DEVELOPMENT_STATUS.md`](DEVELOPMENT_STATUS.md) (D3) |
| Analysis time | 115–344 s for a 21 s clip on a laptop CPU (8-CPU Docker: 155 s); test08 took 131 s on the VM with another job running | video3, test08; single runs, treat as ranges | development log, no saved report |
| Automated tests | backend 2033 passed, 1 skipped; (2026-12-31) and frontend 121 passed (2027-01-01), on this export, without the ball model | — | `pytest tests -q`, `npm test` |

### Limitations
- **Camera view matters.** Works best on a steady side view with the rim in frame. Behind-the-shooter clips (player2: 0 of 6 shots), backlit, very small or low-resolution rims are mostly missed; recall on the test set is 0.36.
- **No made/missed yet** and **no progress tracking** across sessions beyond the history list.
- **Single shooter, short clips:** uploads are limited to 30 s; game footage with several players is not supported.
- **Angles are 2D** from a single camera, so they depend on the camera angle; set-point timing is approximate (README L8).
- **The deployed (Linux CPU) site and local Windows runs are not bit-identical**; one known false positive appears only on the VM (player2).
- **Shooting hand is declared by the uploader** (default right) because automatic arm detection fails when the shooting arm is the far one.
- More: [§27](#27-known-issues-limitations--technical-debt).

### Ball model (not included)
`backend/app/models/ball_detector/ball.pt` is left out because its training images were not cleared for redistribution. The older hoop model `best.pt` and an experimental hybrid ball model are left out too. The rim model `rim_yolo26s.pt` is included (Git LFS, about 20 MB; trained on CC BY 4.0 datasets, see the [model card](docs/model_cards/hoop_ball_retrain.md)).

To train a ball detector:
1. Open `backend/colab/Bullseye_train_hoop_ball_yolo26s.ipynb` in Google Colab. It downloads three CC BY 4.0 Roboflow datasets and trains YOLO26s; you need a free Roboflow API key, stored in Colab Secrets as `ROBOFLOW_API_KEY`.
2. The notebook asks for `frame_hashes.json`, which keeps your evaluation clips out of the training data. Create it from at least one clip of your own (from `backend/`):
   ```powershell
   python -m tools.eval_manifest --manifest my_manifest.json add --clips-dir path/to/clips my_clip.mp4
   python -m tools.eval_frame_hashes --manifest my_manifest.json --clips-dir path/to/clips
   ```
3. Run the setup and dataset cells, then `train("ball")` (30 epochs, image size 640). You can skip `train("rim")`.
4. Copy the resulting `ball/weights/best.pt` to `backend/app/models/ball_detector/ball.pt`, then run `python -m tools.export_ball_openvino` from `backend/`.

Any Ultralytics detection model works if **class 0 is the basketball**. Expect weaker results on small, distant balls: a model trained this way found more shots on the test clips but fewer on the dev clips (6 of 17 instead of 11, with 4–5 false positives), so it did not replace the original. Details are in the model card.

### How to run
Local (Windows, Python 3.11, Node 24, Git LFS):
```powershell
git lfs install; git lfs pull            # rim model
cd backend; py -3.11 -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m tools.export_ball_openvino     # needs your own ball.pt, see above
uvicorn app.main:app --reload            # run from backend/
# second terminal
cd frontend; npm install; npm run dev    # http://127.0.0.1:5173
```
Docker (any Linux VM): add your `ball.pt` first (the image build stops without it), then `cp .env.example .env` and `docker compose up -d --build`. See [`docs/DEPLOY.md`](docs/DEPLOY.md). Tests need no ball model: `python -m pytest tests -q` (from `backend/`) and `npm test` (from `frontend/`).

### Licence
Bullseye is released under the [GNU AGPL-3.0](LICENSE), because it builds on Ultralytics YOLO (AGPL-3.0). If you run a modified version as a network service, you must offer its source code to the users. Third-party software, dataset credits and fonts: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

## Technical reference

> **About this reference:** it was written during development (mostly November–December 2026) in a private repository. This public repository starts from a clean export, so the commit hashes, branch names and pull request numbers quoted here and in `docs/` refer to that private history and cannot be opened. Statements about `ball.pt`, `best.pt` and `hybrid_yolo26_step28ci_best.pt` describe the original setup; those files are [not included](#ball-model-not-included).

| File | Purpose |
|---|---|
| [`DEVELOPMENT_STATUS.md`](DEVELOPMENT_STATUS.md) | Short public status: done, experimental, decisions, next |
| [`docs/PROJECT_AUDIT.md`](docs/PROJECT_AUDIT.md) | Engineering audit from November 2026, every issue with priority and fix |
| [`docs/DEVELOPMENT_ROADMAP.md`](docs/DEVELOPMENT_ROADMAP.md) | Milestones with acceptance criteria |
| [`CLAUDE.md`](CLAUDE.md) | Rules for AI coding sessions |
| `backend/README_*.md` | Historical per-phase notes; some install steps are obsolete |

**Status labels used everywhere:** `IMPLEMENTED` (in code and wired into the running app) · `PARTIALLY IMPLEMENTED` · `LIBRARY ONLY` (code + tests exist but nothing calls it) · `BROKEN IN REPO` (imports a file that is not in Git) · `EXPERIMENTAL` (in code and reachable, but unvalidated; do not present results as measured) · `NOT IMPLEMENTED` · `NEEDS VERIFICATION` · `DEPRECATED` · `PROPOSED`.

---

## Table of contents

1. [Project overview & vision](#1-project-overview--vision)
2. [Problem statement & objectives](#2-problem-statement--objectives)
3. [Current status at a glance](#3-current-status-at-a-glance)
4. [Feature inventory (implemented vs planned)](#4-feature-inventory)
5. [Technology stack](#5-technology-stack)
6. [Repository structure](#6-repository-structure)
7. [System architecture](#7-system-architecture)
8. [End-to-end workflow: one video through the pipeline](#8-end-to-end-workflow)
9. [Module reference](#9-module-reference)
10. [Computer vision: pose estimation](#10-pose-estimation)
11. [Computer vision: ball, hoop and person detection](#11-ball-hoop-and-person-detection)
12. [Ball tracking & shot segmentation](#12-ball-tracking--shot-segmentation)
13. [Shooting analysis methodology & metrics](#13-shooting-analysis-methodology--metrics)
14. [Coaching layer (Phases 4–5)](#14-coaching-layer-phases-45)
15. [Player feedback & voice layer (Phases 6–7)](#15-player-feedback--voice-layer-phases-67)
16. [Job infrastructure prototypes (unwired)](#16-job-infrastructure-prototypes-unwired)
17. [API documentation](#17-api-documentation)
18. [Outputs & generated files](#18-outputs--generated-files)
19. [Database, authentication, frontend](#19-database-authentication-frontend)
20. [Datasets, model weights & training](#20-datasets-model-weights--training)
21. [Google Colab workflow](#21-google-colab-workflow)
22. [Installation & environment](#22-installation--environment)
23. [Running the backend](#23-running-the-backend)
24. [Testing](#24-testing)
25. [Results & experimental history](#25-results--experimental-history)
26. [Git history & milestones](#26-git-history--milestones)
27. [Known issues, limitations & technical debt](#27-known-issues-limitations--technical-debt)
28. [Security considerations](#28-security-considerations)
29. [Independent technical assessment (summary)](#29-independent-technical-assessment)
30. [Roadmap (summary)](#30-roadmap-summary)
31. [Troubleshooting](#31-troubleshooting)
32. [References](#32-references)

---

## 1. Project overview & vision

Bullseye analyses a basketball shooting video and reports, per shot, what the camera actually observed: the player's 2D joint angles at key moments, the basketball's path, release timing and image-space velocities. It renders an annotated video and produces conservative, source-linked "review" prompts, plus optional English voice narration of those observations.

**Long-term vision (stated by the owner, not yet implemented):** an *adaptive, agentic* AI shooting coach that understands a player's recurring weaknesses across sessions and recommends targeted improvements.

**Coaching reference style:** the coaching layer is organised around publicly documented teaching from **SeeMikeDunn** (YouTube channel / *Ground Up* course outline), with a small amount of Hustle Training material. Every report states `official_endorsement: false` and `intended_form_match: "not_assessed"`. Source records carry explicit verification levels (`backend/app/coaching/shooting_coaching_references.json`, `coaching_source_evidence.json`).

**Design philosophy visible throughout the code ("evidence-first"):** never interpolate missing pose data for judgments, never invent angles or outcomes, never claim a mistake, always say what is unknown. This is a deliberate project-wide constraint and should be preserved (see `CLAUDE.md`).

## 2. Problem statement & objectives

Amateur players rarely get frame-accurate feedback on shooting mechanics. A phone video contains enough information to measure release timing, arm extension, knee/hip loading and ball path—*if* the player, ball and hoop can be detected reliably.

Objectives evidenced in the code and per-phase READMEs:

1. Detect every shot attempt in an uploaded single-camera video. — `IMPLEMENTED` (heuristic; see §12)
2. Measure per-shot form at set, release and follow-through. — `PARTIALLY IMPLEMENTED` (phase definitions are approximate; see §13)
3. Visualise trajectories, skeleton and metrics on the video. — `IMPLEMENTED`
4. Produce honest, source-linked coaching feedback. — `IMPLEMENTED` as non-prescriptive review prompts; no corrections by design
5. Deliver feedback as voice. — `IMPLEMENTED` (Windows-only TTS)
6. Personalised, adaptive, multi-session coaching. — `NOT IMPLEMENTED` (accounts and coach–player profiles exist; no progress tracking)
7. Made/missed per shot. — `EXPERIMENTAL` (detector returns `unknown` only; see F22)

## 3. Current status at a glance

| Area | Status | Where |
|---|---|---|
| Vite + React frontend (login, coach player picker, upload with live progress, results with video overlay) | `IMPLEMENTED` | `frontend/` |
| Local accounts (player/coach), sessions + CSRF, login/registration rate limits | `IMPLEMENTED` (local only; security review required before deployment) | `app/api/accounts.py`, `app/auth_storage.py` |
| Upload authentication (before multipart parsing), 250 MiB cap, result ownership guard | `IMPLEMENTED` | `upload_boundary.py`, `video.py`, `result_access.py` |
| FastAPI upload → full analysis → downloadable results, live progress | `IMPLEMENTED` | `backend/app/api/video.py` |
| Person detection (YOLO26n, local CPU) | `IMPLEMENTED` | `backend/tools/detect_yolo26_local.py` |
| Pose estimation (MediaPipe Pose, legacy `mp.solutions` API), elbow/hip/knee angles in image pixels, gated by visibility ≥ 0.5 on all three landmarks (knee included since `angle-unify`) | `IMPLEMENTED` | `pose_analyzer.py`, `joint_angles.py` |
| Ball detection | `IMPLEMENTED`: OpenVINO export of `ball.pt` on `intel:gpu`, falling back to `intel:cpu`, then PyTorch `ball.pt` (H8 fixed in `789c4e7`); provenance `NEEDS VERIFICATION` | `ball_analyzer.py`, `tools/export_ball_openvino.py` |
| Hoop detection (YOLO26s rim model `rim_yolo26s.pt`, top-band box; legacy `best.pt` kept) + scene cuts | `IMPLEMENTED` (rim model since 2026-12-05; see model card) | `hoop_detector.py` |
| Shot segmentation (possession → release → flight → rim), temporal release, zero-shot shooter recovery | `IMPLEMENTED` (heuristic state machine) | `shot_tracker.py`, `temporal_release.py`, `shooter_pose_recovery.py` |
| Per-shot metrics | `IMPLEMENTED` with semantic issues (B3; B2 fixed in `78b41be`) | `shooting_metrics.py` |
| Phase 30 mechanics evidence (follow-through, 2D arc, hand landmarks near release, support hand/thumb/finger, body displacement, evidence quality) merged into metrics | `IMPLEMENTED` | `single_video_follow_through_report.py` and helpers |
| Annotated video (chart panel, 0.5× replays, 9:16 export) + browser H.264 copy | `IMPLEMENTED` | `shooting_analysis_renderer.py`, `video_layout.py`, `vertical_export.py`, `browser_video.py` |
| Side-swap filter (joints that jump to the other arm or leg) | `EXPERIMENTAL` | `side_swap_filter.py` |
| Kinematic sequence (2D joint angular velocities, peak order) | `EXPERIMENTAL` | `kinematic_sequence.py` |
| Phase 4 & 5 coaching reports (non-prescriptive) | `IMPLEMENTED` | `backend/app/coaching/*` |
| Shot evidence, post-window evidence, shot review, player shot summary endpoints | `IMPLEMENTED` | `video.py`, `shot_evidence_api.py`, `post_window_evidence.py`, `player_shot_summary.py` |
| Coach reference comparison + side-by-side / synchronised comparison video | `IMPLEMENTED` | `coach_reference_comparison.py`, `job_comparison_video.py` |
| Make/miss (`made | missed | unknown`) | `EXPERIMENTAL`: the detector returns `unknown` only; statistics count made/missed only from human-verified labels. On branch `made-missed` (not merged): the job's owner marks each shot Made / Missed / Unknown on the results page | `shot_outcome_detector.py`, `verified_shot_statistics.py`, `api/shot_statistics.py` |
| Player voice (Windows SAPI, Gemini chooses style/order) | `IMPLEMENTED`; Windows-only | `voice_playback.py`, `voice_player.html` |
| Coach voice v4 (Gemini TTS, Windows fallback, quota handling) | `IMPLEMENTED`, mounted; Windows voice by default, Gemini TTS opt-in (`use_gemini=true`; L7 fixed in `0731ed6`) | `coach_voice_browser.py` |
| Leased / persistent job queues, workers, job-status routers, per-job access tokens | `LIBRARY ONLY` (restored in `820192b`; not mounted) | `identity_bound_queue.py`, `leased_job_*.py`, `background_job_*.py`, `job_access_capabilities.py` |
| Ball ROI/crop recovery and hybrid YOLO26 fallback | `IMPLEMENTED`, opt-in via env flags, visualisation only | `ball_roi_recovery.py`, `ball_hybrid_fallback.py` |
| Progress tracking across sessions, agentic/personalised coaching | `NOT IMPLEMENTED` | — |
| Ground-truth evaluation set (M1) | `PARTIAL`: label format, labelling tool and harness (run and saved-results modes, `--split`) exist; 20 manifest clips (13 dev, 8 labelled; 7 test, 6 with unverified claude-draft labels, 14 shots); provisional test baseline 2026-11-28: shot recall 0.07 (1/14), see `DEVELOPMENT_STATUS.md` | `tools/shot_labels.py`, `tools/label_shots.py`, `tools/evaluate.py`, `eval/` |
| CI, Docker, deployment | `NOT IMPLEMENTED` | — |

**Branch state:** `origin/main` stops at Phase 5 (PR #4). `phase-6-player-feedback` is 14 commits ahead of it (6 not yet pushed), with no pull request. Local `main` (`5abb03a`) is a pre-history-rewrite copy unrelated to `origin/main`; never push it.

## 4. Feature inventory

Each feature below is traced to code. Smaller utilities are covered in §9.

### F1. Video upload & full analysis — `IMPLEMENTED`
- **Purpose:** one HTTP call turns a raw video into shots, metrics, annotated video and coaching JSON.
- **Files:** `backend/app/api/video.py` (`analyze_video`, `run_full_analysis`).
- **Input:** multipart file, extension in `.mp4 .mov .avi .mkv`.
- **Processing:** 7 CV stages + browser transcode + two coaching pipelines (§8).
- **Output:** JSON response (§17) and ~13 files under `backend/data/analyzed/<job_id>/` (§18).
- **Error handling:** any exception in the main pipeline → upload and job folder deleted, HTTP 500 `"Analysis failed. Check backend logs."`. Browser transcode and Phase 5 coaching failures are caught and reported as `"unavailable"` without failing the job.
- **Access:** requires a logged-in session and CSRF token (checked before the multipart body is parsed); coaches **must** pass `player_id` (one of their player profiles); players must not. Upload limit 250 MiB (HTTP 413).
- **Limitations:** synchronous (request stays open for the full run; progress via `GET /video/progress/{request_id}`), CPU-only person detection.

### F2. Pose analysis with player-box crop fallback — `IMPLEMENTED`
- **Files:** `pose_analyzer.py`, `tools/detect_yolo26_local.py`.
- Full-frame MediaPipe first; if it fails and a YOLO26 person box exists for the frame, re-run MediaPipe on a padded crop (×0.75 width, ×0.25 height padding) and map landmarks back. With no detections file, a **hard-coded right-side crop** (x≥52 %, y≥30 %) written for `video3.mp4` is used.

### F3. Whole-video shooting-phase detector — `IMPLEMENTED` but output unused
- **File:** `shooting_phase_detector.py`. Picks one shooting arm and one release for the *entire* video from wrist movement, then set/follow-through at a fixed ±`max(8, n/20)` pose-frame window. Stored as `analysis.shooting_phases` in the response; no downstream module reads it. Raises (failing the whole job) if fewer than 20 pose frames.

### F4. Ball detection, filtering and gap interpolation — `IMPLEMENTED`
- **Files:** `ball_analyzer.py`, `shot_tracker.py` (`remove_ball_outliers`, `interpolate_ball_gaps`).

### F5. Hoop detection with scene-cut awareness — `IMPLEMENTED`
- **File:** `hoop_detector.py`. **Model (2026-12-05, owner-approved):** `app/models/hoop_detector/rim_yolo26s.pt` (YOLO26s, class `rim`; `docs/model_cards/hoop_ball_retrain.md`). The rim box covers rim + net, so it is reported as its **top band** (same x, w and top edge; h = 0.32 w) to match the old `hoop` box that `ShotTracker` was tuned on. The box mode follows the model's class name (`rim` → top band, `hoop` → full box; other classes are rejected on load); the legacy YOLOv8s `best.pt` (`LEGACY_HOOP_WEIGHTS`) still works with `HoopDetector(weights=...)`. YOLO every 5th frame (API setting) and at every scene cut; HSV-histogram cut detection on every frame; scene-aware median smoothing. Input size `imgsz` (default 960) is set by `BULLSEYE_HOOP_IMGSZ` (int, 320–1920, multiple of 32; invalid values fail the analysis); 1280 was evaluated on 2026-11-28 (dev identical, hoop stage ~1.8× slower, no extra test shots) and not adopted; revisit after the hoop retrain.
- **Sanity filter** (`hoop_sanity.py`, fix 4, `IMPLEMENTED`): after the hoop stage, a frame's rim is dropped when its centre is lower in the image than the shooter's lower hip (pose); frames without a pose keep their rim. Removes ground shadows picked as rims (test06_t). A shoulder line was tried first and rejected: on video4 (low camera, shooter near it) the shoulders are above the real rim (105 of 216 rim frames dropped; shots unchanged). The count is in `hoop_observations.json` → `sanity_filter.dropped_frame_count`.

### F6. Shot segmentation — `IMPLEMENTED`
- **File:** `shot_tracker.py` (`ShotTracker.detect`). State machine WAITING → POSSESSION → FLIGHT; per-shot arm chosen as the wrist closest to the ball at release.

### F7. Shooting metrics — `IMPLEMENTED` (see §13 for semantic caveats)
### F8. Annotated video rendering — `IMPLEMENTED` (`shooting_analysis_renderer.py`)
**Video v2 (2026-12-30).** The source video is on top and a chart panel is below it (`video_layout.py`). One large caption per phase: SET (only when the set point was found), RELEASE, FOLLOW-THROUGH (only when its frame was found). The stat panels and release cards are gone from the video; their numbers are on the results page (angles in the mechanics panel, ball speed and arm extension in "Ball speed and arm extension").
- **Chart:** the five joints' angular velocity for the current shot (F33), from 0.8 s before to 0.5 s after release, with a legend, a letter at each observed peak and a moving playhead; curves ahead of the playhead are dimmed. Gaps in a curve = joint not visible. Joints hidden for most of the shot are greyed in the legend and not drawn; the wrist curve is grey (not part of the order). The verdict covers visible joints only.
- **Skeleton:** thin limbs between landmarks with visibility ≥ 0.5; the shooting side uses the chart's joint colours, the other side is grey. **Shooter only:** tracking starts at each release and drops poses whose torso jumps or changes size implausibly (`shooter_frames`; thresholds not validated).
- **Rim:** thin ellipse. **Arm note:** a line under the chart when the shooting arm is hidden.
- **Replays:** each fades in over its own first 0.25 s. After the main part, every release is repeated at 0.5× (0.8 s before to 0.7 s after, each frame twice). The main part still has one output frame per source frame, so saved frame numbers match it. `overlay_data.json` → `layout` gives `main_frames` and `video_rect`; the coach comparison video uses them to crop the chart and ignore the replays.
- **9:16 export:** 1080×1920, with the verdict above the video and two numbers below the chart (elbow at release, deepest knee bend), made on request from `overlay_data.json` and the source video, without detectors (`vertical_export.py`, `POST …/vertical-video` to queue it (§16), button on the results page with a queued state, or `python -m app.analysis.vertical_export --job … --source …`). Only for analyses made since video v2.
- **Render time** (test08, 454 frames, 3 shots, owner's PC, median of 4): 1.96 s before, 3.58 s now (702 output frames with replays); 9:16 export 6.88 s (median of 2). On the VM (one run each): 22 s for test08, 46 s for video1.

Unchanged: each shot's ball path is drawn from release to end in its own colour, without fading (`FADED_PATH_ALPHA = 1.0`, owner 2026-12-21); the current shot has the ball marker dot; dashed segments = an interpolated end; H.264 CRF 20 with faststart. Results page: MADE / MISSED / ACCURACY show "—" with "not measured yet" while no shot has a verified outcome (`0fd83a7`).
### F9. Browser-compatible H.264 copy — `IMPLEMENTED` (`browser_video.py`, needs `imageio-ffmpeg`, in `requirements.txt` since `e4d99f3`)
### F10. Ball observation provenance report — `IMPLEMENTED` (`ball_observation_store.py`)
### F11. Phase 4 coaching report — `IMPLEMENTED` (`coaching_pipeline.py` + 3 modules)
### F12. Phase 5 measured coaching report — `IMPLEMENTED` (`measurement_coaching_pipeline.py` + 7 modules)
### F13. Player feedback cards, replay times & evidence explanations — `IMPLEMENTED` (used by voice routes)
### F14. Voice replay page & English narration — `IMPLEMENTED` on phase-6; WAV synthesis is **Windows-only** (PowerShell + System.Speech); Gemini only chooses style/order of pre-validated sentences.
### F15. Coach-style voice v4 with Gemini TTS & quota handling — `IMPLEMENTED`, mounted (modules restored in `820192b`). Windows voice by default; Gemini TTS only with `use_gemini=true` (`0731ed6`).
### F16. Evidence-first single-video mechanics schema, 2D arc fit, follow-through evidence — `IMPLEMENTED` (called by the Phase 30 block in `run_full_analysis`).
### F17. Per-job bearer capabilities — `LIBRARY ONLY` (superseded in practice by session accounts, F20).
### F18. Leased single-attempt job queue, atomic submission, protected status route — `LIBRARY ONLY` (modules restored in `820192b`; routers not mounted).
### F19. Colab YOLO26 export + importer — `IMPLEMENTED` as an offline workflow; superseded in the API by local YOLO26 (F2) but still usable with `test_shooting_analysis_video.py`.
### F20. Local accounts — `IMPLEMENTED` (`efd46fb`)
- **Files:** `app/auth_storage.py` (SQLite `users`, sessions, coach-owned player profiles; argon2 hashes), `app/api/accounts.py`, `app/login_rate_limit.py`, `app/registration_rate_limit.py`, `app/api/upload_boundary.py`, `app/api/result_access.py`.
- Roles `player` and `coach`. Session cookie `bullseye_session` (7 days, HttpOnly, SameSite=Lax; `Secure` only with `BULLSEYE_SECURE_COOKIES=1`) and a CSRF cookie `bullseye_csrf` bound to the session. Login limit: 5 failures per email+IP and 30 per IP in 15 min; registration limit: 10 per 15 min.
- **Limitation:** local use only. A security review is required before any non-local deployment (decision D6).
### F21. Vite + React frontend — `IMPLEMENTED` (`b273a86`)
- `frontend/`: React 19, Vite 7, dev server on `127.0.0.1` proxying `/video`, `/auth`, `/coach` to `127.0.0.1:8000`. Screens: login/registration, coach player picker, upload with live progress, results with a video overlay of observed ball points, comparison video. Calls `/metrics`, `/browser-video` and `comparison-video`; other result endpoints have no UI yet. 9 test files (56 tests, `npm test`).
- **"Arena Night" design (2027-01-01, `127cbe1`; replaces "Court Night"):** one stylesheet, `frontend/src/arena_night.css` (background `#07090F`, surface `#121622`, borders `#2A3247`; orange `#FF6B1A` for actions, cyan `#3DD6F5` for measured data, hardwood `#E8A35A` for the court and the coach's corner). Anton (headings), Inter and JetBrains Mono (numbers) are served from `frontend/src/fonts/` (SIL OFL 1.1, licences next to them). The court and ball arc are an original SVG (`CourtArt.jsx`).
- **Arena Night results (`frontend/src/arena_results.js`):** scoreboard strip; caption on the video (shot on screen, or "Replay"; hidden when the frame rate is unknown); up to three gauges of observed angles (ball flight, then elbow, knee and hip at release, then at the set point; the scale is not a target; orange, cyan and hardwood); "Power chain" = the kinematic sequence as bars, relative to the fastest joint of that shot, in the joint colours of the video's chart legend (`JOINT_COLORS`); "Coach's corner" = the tips; "Game log" = the history. The bars start one after another only in the measured order; below 60 fps they start together, so no order is suggested.
- **Motion** is CSS only and is switched off under `prefers-reduced-motion`; resting styles are the finished state.
- **Results page:** the video is on the left, one shot card on the right. The card follows the video (`current_shot.js`: `start_frame` and `input_quality.video.fps`); numbered buttons choose a shot and move the video there. It does not change while the pointer is on it, so a Made/Missed click never lands on another shot, and it stays put during the replays. Analyses without a saved frame rate use the buttons only. History is a table on desktop and cards below 640 px.
- **Results page rules (2027-01-01):** shooting % shows "—" until 5 shots are verified (`MIN_VERIFIED_FOR_PERCENT`). A shot card hides tiles without a value; the wrist's vertical change is listed under "All mechanics evidence". Joints that were not visible share one line. On desktop, video quality and tips sit under the stats in the left column; on a phone they follow the shot card. The shooting hand must be chosen before each upload (no default), and again when a coach changes player.
### F22. Shot outcome — `EXPERIMENTAL` (`5e87da3`)
- `shot_outcome_detector.py` validates persisted observations, aligns 1-based ball frames with 0-based hoop arrays, and computes rim-crossing (`rim_crossing_evidence.py`, `rim_geometry.py`) and post-crossing trajectory evidence. **It returns `unknown` for every shot until the rim-crossing logic is validated.** `verified_shot_statistics.py` and `GET /api/jobs/{job_id}/shot-statistics` count made/missed **only** from human-verified labels (`verification.source == "human_review"`). Branch `made-missed` (2026-12-19, not merged): the labels are stored in `shot_outcome_labels` (in `auth.sqlite3`; one row per `(job_id, shot_number)`, `made|missed` only, "unknown" = no row; deleted with the job's ownership row or the account) and entered by the job's owner with the Made / Missed / Unknown buttons on each shot card. A label counts only for a shot in `shooting_metrics.json` with valid `start_frame`/`end_frame` (used as the evidence frames); an `outcome` field inside the report is ignored.
- **Labeller allowlist (written 2026-12-21, merged with `ui-refresh`):** only accounts whose email is in `BULLSEYE_OUTCOME_LABELLERS` (backend `.env`, comma-separated; empty = nobody) may save labels; others get 403. `/auth/me` (and login/register) return `can_label_outcomes`, and the results page shows the Made / Missed / Unknown buttons only when it is `true`. Everyone still sees verified made/missed counts for their own jobs.
### F23. Phase 30 mechanics evidence — `IMPLEMENTED`
- After Phase 5, `run_full_analysis` extracts MediaPipe hand landmarks near each release (`release_window_hands.py`) and runs `single_video_follow_through_report.analyze_shots_with_follow_through`. It merges `mechanics`, `trajectory_2d`, `follow_through_2d`, `support_thumb_evidence`, `shooting_finger_evidence`, `support_arm_evidence`, `support_hand_ball_evidence`, `setup_to_release_body_2d`, `release_to_end_body_2d` and `evidence_quality` into each shot in `shooting_metrics.json`. Non-fatal since `4cf41a0`: on failure it is logged, `shooting_metrics.json` is left unchanged, and the response reports `phase30_mechanics_status: "unavailable"`.
- **Results page (branch `angle-unify`, 2026-12-21):** each shot card shows the 2D ball-flight angle (uncalibrated, image-space), **"Elbow angle change, set → release (2D)"** = observed `elbow_angle_release` − observed `elbow_angle_setup` from `mechanics.metrics` (the same values as the overlay and tips; "—" unless both are observed, e.g. no set point on test08; before, it was `follow_through_2d.elbow_extension_change_degrees`, now removed), wrist vertical change and ball trajectory status. "All mechanics evidence" (`mechanicsRows` in `frontend/src/analysis.js`) lists Observed rows first, then the rest in schema order, with readable states (Observed / Not visible / Insufficient evidence / Not measured in this version), the value for observed rows, each row's `reason`, and the 2D ball-flight angle as its own row.
### F30. Evidence-gated tips (D4) — `EXPERIMENTAL` (2026-12-16)
- `app/coaching/evidence_tips.py` (`build_tips`, CLI `python -m app.coaching.evidence_tips --input … --output …`) reads the saved `shooting_metrics.json` only. Metrics: elbow and knee angle at release (elbow = max in the release window), elbow and knee angle at the set point; observed pose angles only. Each shot is compared with the **median of the same player's shots with the same shooting arm** in that video (median, not mean, so one bad pose reading cannot flag the good shots when there are only 3). **Gates (owner, 2026-12-16):** a tip only when the deviation is **> 5°** (above the 4.8° Linux/Windows angle difference); fewer than **3 valid shots** in every arm group → no tips, `status: "not_enough_shots"` with a message. A metric observed on fewer than 3 shots is listed in `skipped_metrics`. Confidence `low` / `moderate` (moderate only with ≥ 5 shots, |deviation| ≥ 10° and the other shots within 5°); never `high`, not validated. Wording is a suggestion to repeat the player's own usual pattern; no ideal angles; shot outcome not used. Output `shot_tips.json` (`schema_version` 1.0, `corrections_generated` = tip count, `official_endorsement: false`, `intended_form_match: "not_assessed"`, `limitations`). Runs in `run_full_analysis` after Phase 30, non-fatal (`tips_status`: `available` / `not_enough_shots` / `unavailable`), never overwrites. Served at `GET /video/results/{job_id}/tips` (ownership guard; 25 guarded routes). Schema 1.1 adds `suggestion_neutral` (third person, "the player's usual"): the results page shows it, and neutral empty-state text, to **coach** accounts; older reports fall back to `suggestion`. On the saved 5 Dec eval runs only video1 (4 shots) and test08 (3 shots) get tips; every other clip has < 3 valid shots.
### F31. Tips panel and per-user history — `IMPLEMENTED` (2026-12-16)
- **Tips panel** on the results page (`TipsPanel` in `frontend/src/main.jsx`, display logic in `frontend/src/tips_history.js`): loads `/video/results/{job_id}/tips`. `not_enough_shots`, `unavailable` (including a 404 for analyses made before tips existed, or any load failure) and "available with 0 tips" are shown as **neutral empty states with a short reason**, never as errors. Tips show shot, metric, suggestion, confidence and the confidence reason as visible text (not hover-only, for mobile), plus the report's limitations.
- **History**: `GET /video/history` (`backend/app/api/history.py`; `AuthStorage.list_user_jobs`) lists the signed-in account's own 50 newest analyses (coach uploads include the player name) with queue state, shot count, `tips_status` and `tip_count`, read from saved job files (no new database, no detector re-run). It is not a `/video/results/` route: it is scoped to the session user. `HistoryPanel` shows date, player (coaches), status, shots and **tip count** ("2 tips" / "Not enough shots" / "No tips"); "Open" loads a completed analysis into the results view; the list refreshes after each finished upload. Below 640 px the table stacks into labelled cards (tip count and Open stay visible on phones).
### F32. Declared shooting hand — `IMPLEMENTED` (2026-12-16)
- Arm auto-detection picks the arm nearest the ball and fails when the shooting arm is the far one (video1: owner-verified right, detected left on shots 1–3). The upload form has a **Shooting hand: Right / Left** selector (default Right) → form field `shooting_hand` on `POST /video/analyze` (400 unless `right`/`left`; a missing or empty field means `right`) → stored in `analysis_jobs.shooting_hand` (column added in place on existing databases; returned by `/status`) → `run_full_analysis(..., shooting_hand=)`. `app/analysis/shooting_hand.py::apply_declared_hand` sets every shot's `arm` to the declared hand **after** shot detection (and recovery) and before the ball-observation report and `ShootingMetrics`, so shot detection is unchanged and every saved report carries the same arm (B17 fix, 2026-12-19: before it, `ball_observations.json` kept the detected arm and Phase 5 failed with `mismatched arm`); set point, per-side angles, Phase 30, tips and the overlay follow the declared side. `shooting_metrics.json` → `shooting_hand` {`value`, `source` (`declared` / `auto_detected_per_shot`), `auto_detected_arms`, `overridden_shots`}. The results page shows "Shooting hand: Right (declared)" (older analyses: "detected per shot (not declared)"). `tools.evaluate --run` passes each clip's manifest `shooting_hand` tag (recorded per clip in the run block); other tag values mean auto-detection.
### F34. Side-swap filter — `EXPERIMENTAL` (2026-12-31)
- `app/analysis/side_swap_filter.py` (`reject_side_swaps`), run in `run_full_analysis` after shot detection (detected shots cannot change) and before every measurement. The pose model sometimes puts a joint on the other arm or leg for 1–3 frames at visibility ~0.99. An elbow, wrist, index, knee or ankle that moves about halfway or more towards the other side's joint and comes back within 0.1 s is marked **not visible** (`visibility: 0.0`, `model_visibility`, `rejected: "side_swap"`) and the frame's angles are recomputed. Never interpolated. Report: `shooting_metrics.json` → `side_swap_filter`. Non-fatal.
- Before/after on four clips: shot counts and release frames unchanged; test08 and video8 measurements and tips identical. video1 shot 3: set point 489 → 483, set elbow 79° → 100°, knee 153° → 143°, hip 174° → 149°, and two false tips gone (4 → 2). video3 shot 2: follow-through 398 → 400, release elbow 173° → 171°; tips identical.
- Limits: swaps longer than 0.1 s, hips and shoulders are not handled; between two swapped frames a correct one can be hidden too (legs while walking). Thresholds were set on these four clips, not validated.
### F33. Kinematic sequence — `EXPERIMENTAL` (2026-12-30)
- `app/analysis/kinematic_sequence.py` (`analyze_sequence`, CLI `python -m app.analysis.kinematic_sequence --input …/overlay_data.json`): for the shooting side, 2D angular velocity of knee, hip, shoulder, elbow and wrist from pixel-space angles (visibility ≥ 0.5 on all three landmarks), differentiated with Savitzky–Golay (0.23 s = 7 frames at 30 fps, order 3). Missing frames are never filled. Signed angles keep a joint that passes through straight from folding at 180°.
- Peak = the **last local maximum** of the extension speed in the 0.3 s up to the release, and after the set point when one was found (schema 1.2, 2026-12-31; before that the largest peak in a longer window, which often picked the lift of the ball). Needs ≥ 80 % of that window observed, both neighbouring frames measured, and 60–3000 °/s. Next to hidden frames an extra half filter window is dropped, because landmarks that only just pass the visibility gate give fake spikes (test08: 411–776 °/s). **Thresholds are starting values, not validated.**
- Also per shot: `peak_window`, `arm_note` ("Arm hidden before release", plus "(far side of camera)" only when the other arm is clearer) and `knee_bend` (smallest observed 2D knee angle in the 0.8 s before release; none when the clip starts too late or the knee was still bending at the start).
- **Below 60 fps no order is given** (schema 1.3): status `frame_rate_too_low`, verdict "Frame rate too low to resolve order (30 fps)"; the chart shows the curves without peak letters and the shot cards show speeds without times. 59.94 counts as 60. The verdicts below apply from 60 fps.
- The order covers knee → hip → shoulder → elbow, and only the joints whose peak was observed (schema 1.1): `in_sequence` (all four), `partial_in_sequence` (two or three), `different_order`, `order_not_resolved` (two peaks on one frame), `insufficient_evidence` (fewer than two). `verdict` is the sentence shown in the video and on the page, and names what was left out ("Knees → Hips in order; shoulder and arm not visible"). `different_order` is worded "Order differs (unvalidated)". Each peak has a `state`: `observed`, `not_visible`, `too_little_video`, `tracking_unclear` (rejected by F34), `no_clear_peak`, `not_analyzed`. Hidden joints are greyed in the legend and not drawn. The **wrist** is measured and drawn in grey but never used in the order until it is validated. Saved without curves in `shooting_metrics.json` → `shots[].kinematic_sequence`, shown on each shot card. Non-fatal.
- Seen on real clips: all four (24–30 fps) are now below the frame-rate limit; no clip of 60 fps has been tested yet.
- **Checked frame by frame on video1 (Claude, 2026-12-31; not owner-verified):** no shot picks the lift any more, and the limbs follow the body on shots 1, 2 and 4. **Shot 3 was wrong** (elbow on the other arm on frames 485, 489 and 490); fixed by F34. Shot 2's shoulder peak is a weak bump (132 °/s). Peaks are mostly 0–3 frames apart and the raw and smoothed peaks differ by about a frame, so 30 fps is too coarse to separate most joints.

### F24. Shot evidence, review and summary endpoints — `IMPLEMENTED`
- `GET …/shot-evidence`, `…/shots/{n}/post-window-evidence`, `…/shots/{n}/review`, `…/shots/{n}/player-summary` (read-only views over saved job files).
### F25. Coach reference comparison & comparison videos — `IMPLEMENTED`
- `GET …/{player_job_id}/coach-reference-comparison` and `…/shots/{n}/comparison-video` (release-aligned, side by side; queued like the 9:16 export since 2026-12-31, §16; written to `data/comparisons/`; no screen uses it yet).
### F26. Ball recovery (ROI/crop, hybrid YOLO26 fallback) — `IMPLEMENTED`, opt-in (`BULLSEYE_CROP_VISUALIZATION=1`, `BULLSEYE_HYBRID_VISUALIZATION=1`), for visualisation candidates only; never fed to `ShotTracker`.
### F27. Job execution prototypes — `LIBRARY ONLY`: `persistent_job_queue`, `background_job_worker`, `guarded_analysis_worker`, `isolated_real_analysis`, `worker_adapter`, `video_output_guard`, `measured_progress`, `frame_progress`.
### F28. Rotation-tagged video normalisation — `IMPLEMENTED` (`10b38fa`): `video_orientation.normalize_analysis_video` runs first in `run_full_analysis`; 90/180/270° metadata rotations become an upright `<job>/orientation_normalized.mp4` (same frame count and fps, no rotation metadata) that every stage reads, so the renderer does not rotate twice. Unrotated video keeps its original path. The re-encode uses `-fps_mode passthrough` (fix 2026-12-05) so every source frame keeps its timestamp: the Linux build of the bundled ffmpeg (7.0.2) otherwise forced constant frame rate and turned player2's 873 frames into 874, failing the deployed analysis. Failures caused by the video (unsupported rotation, ffmpeg error, changed frame count, fps or size) raise `VideoQualityError` (codes `unsupported_rotation`, `orientation_failed`) with an "export it upright" message instead of the generic failure; internal errors (missing folder, refusing to overwrite) stay generic. Before this, every detection stage read phone video sideways (player2: hoop found in 19/873 frames sideways vs 844/873 upright).

### F29. Input-quality checks and filming guide — `IMPLEMENTED` (fix 2 and fix 1, 2026-11-28; thresholds are starting values from 20 eval clips, not validated)
- **Gate** (`input_quality.py`), runs in `run_full_analysis` right after orientation normalisation and before any detector: rejects a short side < 360 px or < 20 fps; then runs the hoop model on 12 evenly spaced frames (about 4 s on CPU PyTorch at imgsz 960; 30 frames took 5–17 s) and **warns** (`rim_hard_to_find`) when the rim is found in < 20 % of them; it never rejects for the rim (owner decision 2026-11-28: rejecting dropped the owner's own clips test08–test11, whose rim the hoop model scores at 0.02–0.44, although the pipeline still finds 5 of their 11 shots without the check). A rejection raises `VideoQualityError`; `/video/analyze` returns **HTTP 422** `{"detail": {"code", "message"}}` (codes `unreadable_video`, `resolution_too_low`, `frame_rate_too_low`; orientation normalisation (F28) adds `unsupported_rotation` and `orientation_failed`; queued jobs show the same message in their status), deletes the upload and job folder, and the frontend shows the message. Timing key `INPUT_QUALITY_PRECHECK`.
- **Warnings** in `shooting_metrics.json` → `input_quality` (schema 1.0: `video`, `rim_precheck`, `thresholds`, `warnings[{code,message}]`, `limitations`): `low_resolution` (< 720 px), `rim_hard_to_find` (rim pre-check < 20 %), `low_frame_rate` (< 24 fps), `low_rim_coverage` (rim in < 50 % of frames after the sanity filter), `low_ball_coverage` (accepted ball detections in < 30 % of frames), `no_shots`. The results page lists them.
- **Filming guide** (`frontend/src/filming_guide.js`): collapsible "How to film for Bullseye" on the upload panel, opened automatically when no shots are found. Side or 45° view, whole hoop in frame, whole shooter, ≥ 720p and ≥ 30 fps, good light (no sky/window behind the hoop), orange ball, steady phone, one shooter, short clip.

### Planned / discussed but not present (do not assume these exist)
Documented, reproducible **YOLO26** ball-detector training (proposed YOLO26s, ~80 epochs, imgsz 960; a `hybrid_yolo26_step28ci_best.pt` candidate exists without a training record) · **YOLO26-pose** evaluation · validated made/missed · progress tracking · personalised drills · agent architecture · deployment.

## 5. Technology stack

Versions from `backend/requirements.txt` (pinned `pip freeze`). "Used" means imported by application code.

| Technology | Version | Used where | Role | Essential? |
|---|---|---|---|---|
| Python | **3.11** (tested 3.11.9 in `backend/.venv`; stated in `requirements.txt`) | everywhere | — | yes |
| FastAPI | 0.141.1 | `app/main.py`, `app/api/*` | HTTP API | yes |
| Starlette | 1.7.0 | `run_in_threadpool` | threadpool for blocking pipeline | yes |
| uvicorn | 0.53.0 | run command | ASGI server | yes |
| python-multipart | 0.0.32 | `UploadFile` | uploads | yes |
| python-dotenv | 1.2.3 | `coaching_audio_pipeline.py`, `coaching_explanation_voice_v4.py` | loads `backend/.env` | for Gemini |
| MediaPipe | **0.10.21 (pin is load-bearing)** | `pose_analyzer.py` | BlazePose 33-landmark pose via legacy `mp.solutions.pose` | yes |
| Ultralytics | 8.4.160 | ball, hoop, person detection | YOLO inference | yes |
| torch / torchvision | 2.14.1 / 0.29.1 | via Ultralytics | inference backend (CPU) | yes |
| OpenCV | `opencv-contrib-python` 4.11.0.86 only (required by MediaPipe 0.10.21; fixed in `e4d99f3`) | video I/O, drawing | — | yes |
| NumPy | 1.26.4 (MediaPipe 0.10.21 needs < 2) | hoop smoothing, geometry | — | yes |
| imageio-ffmpeg | 0.6.0 | `browser_video.py`, comparison videos | FFmpeg binary for H.264 | optional |
| argon2-cffi | 25.1.0 | `auth_storage.py` | password hashing | yes (accounts) |
| OpenVINO | 2026.4.1 in the venv, **not in `requirements.txt`** (H8) | Ultralytics OpenVINO export for the default ball runtime | ball inference on `intel:gpu` | currently yes |
| Gemini REST API (stdlib `urllib`) | model `gemini-3.5-flash-lite` (default; `NEEDS VERIFICATION`) | `gemini_coaching_writer.py` | picks narration style/order | optional |
| Windows System.Speech (SAPI) via PowerShell | OS | `english_voice_sapi.ps1` | WAV synthesis | for voice |
| SQLite (stdlib) | — | `data/auth.sqlite3`, `data/login_rate_limits.sqlite3`, `data/registration_rate_limits.sqlite3`; unwired queue modules | accounts, rate limits | yes |
| pytest / unittest | pytest 9.1.1 | `backend/tests` | tests | dev |
| React / Vite / Node | React ^19, Vite ^7, Node 24 tested | `frontend/` | web UI | yes (UI) |
| roboflow 1.5.1, polars, matplotlib, scipy, jax, sounddevice | listed | **not imported by app code** (several are transitive deps of mediapipe/ultralytics; roboflow was used for dataset prep historically) | — | no |
| Google Colab | — | `backend/colab/*.ipynb` | free GPU for YOLO26 person export | optional |
| Git LFS | — | `*.pt`, `*.mp4` (`.gitattributes`) | model weights | yes, to get weights |

No ORM, external auth provider, CI system, container or hosting platform is present.

## 6. Repository structure

Tree of `phase-6-player-feedback` as of `1da8dbe` (118 tracked files; excludes `.git`). `main` lacks the files marked ⁶. **Since then (2026-11-22) about 200 files were added; they are listed after the tree.** The status notes inside the tree (BROKEN IN REPO, NOT MOUNTED) are superseded by §3.

```
Bullseye.Ai/
├── .gitattributes                 # *.pt via Git LFS
├── .gitignore                     # root ignores incl. "PHASE 35F PRIVACY RULES" (uploads, sqlite, frontend/.env)
├── README.md / CLAUDE.md / DEVELOPMENT_STATUS.md / docs/   # documentation
└── backend/
    ├── .gitignore                 # datasets, runs/, yolo*.pt, data/videos/*, *.zip
    ├── requirements.txt           # pip freeze (Windows dev env)
    ├── README_PHASE2.md … README_VOICE_PLAYBACK.md   # 16 per-phase notes
    ├── app/
    │   ├── main.py                # FastAPI app; mounts video + voice_playback⁶ routers
    │   ├── api/
    │   │   ├── video.py           # POST /video/analyze + 5 result downloads; run_full_analysis()
    │   │   ├── voice_playback.py⁶ # replay page, stream, local-only voice generation
    │   │   ├── voice_player.html⁶ # static page template (__JOB_ID__ placeholder)
    │   │   ├── coach_voice_browser.py⁶  # NOT MOUNTED; depends on missing modules
    │   │   └── leased_job_status.py⁶    # NOT MOUNTED; depends on missing module
    │   ├── analysis/
    │   │   ├── pose_analyzer.py               # MediaPipe pose + crop fallback
    │   │   ├── shooting_phase_detector.py     # whole-video set/release/follow (output unused)
    │   │   ├── ball_analyzer.py               # YOLO ball detector (ball.pt)
    │   │   ├── hoop_detector.py               # YOLO26s rim (rim_yolo26s.pt, top band) + scene cuts + smoothing
    │   │   ├── shot_tracker.py                # outlier filter, gap interpolation, ShotTracker
    │   │   ├── shooting_metrics.py            # per-shot metrics
    │   │   ├── shooting_analysis_renderer.py  # annotated output video
    │   │   ├── browser_video.py⁶              # H.264/yuv420p copy via FFmpeg
    │   │   ├── single_video_mechanics_schema.py⁶  # LIBRARY ONLY
    │   │   ├── single_video_evidence_adapter.py⁶  # LIBRARY ONLY
    │   │   ├── single_video_shot_analysis.py⁶     # LIBRARY ONLY
    │   │   ├── observed_ball_arc.py⁶              # LIBRARY ONLY
    │   │   ├── follow_through_evidence.py⁶        # LIBRARY ONLY
    │   │   ├── job_access_capabilities.py⁶        # LIBRARY ONLY
    │   │   ├── atomic_job_submission.py⁶          # BROKEN IN REPO
    │   │   ├── single_attempt_queue.py⁶           # BROKEN IN REPO
    │   │   ├── safe_job_status.py⁶                # works alone; only used by broken router
    │   │   ├── shot_detector.py                   # DEPRECATED (Phase-0 detector, unused)
    │   │   └── trajectory_renderer.py             # DEPRECATED (only used by a root script)
    │   ├── coaching/
    │   │   ├── coaching_pipeline.py               # Phase 4.5 orchestrator
    │   │   ├── form_comparison.py                 # Phase 4 descriptive angle comparison
    │   │   ├── coaching_feedback.py               # Phase 4.3 source-linked review
    │   │   ├── temporal_form_analyzer.py          # Phase 4.4 per-shot angle series + quality gates
    │   │   ├── measurement_coaching_pipeline.py   # Phase 5 orchestrator
    │   │   ├── ball_observation_store.py          # Phase 5.4 detector-only ball evidence
    │   │   ├── ball_evidence_adapter.py           # Phase 5.5
    │   │   ├── mechanics_signals.py               # Phase 5.2
    │   │   ├── technique_validator.py             # Phase 5.1
    │   │   ├── technique_signal_integration.py    # Phase 5.3
    │   │   ├── coaching_reference_registry.py     # Phase 5.6
    │   │   ├── coaching_review_generator.py       # Phase 5.7
    │   │   ├── measurement_coaching_feedback.py   # Phase 5.8
    │   │   ├── player_feedback.py⁶                # Phase 6.1/6.2
    │   │   ├── player_evidence_explanations.py⁶   # Phase 6.3
    │   │   ├── english_voice.py⁶ / english_voice_sapi.ps1⁶ / concise_english_voice.py⁶
    │   │   ├── coaching_script_validator.py⁶ / gemini_coaching_writer.py⁶ / coaching_audio_pipeline.py⁶
    │   │   ├── coaching_explanation_voice_v4.py⁶  # BROKEN IN REPO
    │   │   └── *.json                             # rules, principles, references (22 topics), source evidence
    │   └── models/
    │       ├── ball_detector/ball.pt   # NOT INCLUDED, train your own
    │       └── hoop_detector/rim_yolo26s.pt   # LFS, 20,361,127 bytes; default (legacy best.pt not included)
    ├── tools/
    │   ├── detect_yolo26_local.py # YOLO26n person boxes → detections.json (used by API)
    │   └── import_yolo26.py       # validates Colab ZIP, optional --run
    ├── colab/Bullseye_YOLO26_AnyVideo_Free.ipynb
    ├── colab/Bullseye_train_hoop_ball_yolo26s.ipynb   # PLANNED: fix 3 retrain (rim + ball)
    ├── tests/                     # 32 test files (unittest + pytest styles)
    ├── test_*.py (7 files)        # manual scripts, not unit tests; 2 are broken (§27)
    ├── extract_ball_frames.py     # 40 evenly spaced frames per video → data/ball_frames
    ├── extract_frames.py          # every Nth frame → folder (used for hoop frames)
    └── thin_frames.py             # subsample hoop_frames → hoop_frames_sample (~200)
```

**Added on 2026-11-22 (`820192b` … `e4d99f3`), about 320 tracked files in total:**
- `frontend/`: Vite + React app (`src/`, `tests/`).
- `backend/app/`: `auth_storage.py`, `login_rate_limit.py`, `registration_rate_limit.py`; `api/accounts.py`, `result_access.py`, `upload_boundary.py`, `shot_statistics.py`, `background_job_status.py`.
- `backend/app/analysis/`: outcome (`shot_outcome_detector`, `rim_crossing_evidence`, `rim_geometry`, `post_crossing_trajectory`, `post_window_evidence`, `shot_evidence_api`, `verified_shot_statistics`); mechanics evidence (`single_video_follow_through_report`, `release_window_hands`, `hand_landmark_extraction`, `hand_pose_association`, `support_*`, `finger_rim_alignment`, `body_displacement_2d`, `shot_evidence_quality`, `joint_angles`); tracking (`temporal_release`, `shooter_pose_recovery`, `ball_roi_recovery`, `ball_hybrid_fallback`, `ball_recovery_validation`); comparison (`job_comparison_video`, `side_by_side_review`, `synchronized_comparison_video`, `player_shot_summary`); progress (`live_progress`, `measured_progress`, `frame_progress`); jobs (`identity_bound_queue`, `leased_job_queue`, `leased_job_worker`, `persistent_job_queue`, `background_job_worker`, `guarded_analysis_worker`, `isolated_real_analysis`, `isolated_subprocess_probe`, `worker_adapter`, `video_output_guard`, `video_orientation`).
- `backend/app/coaching/`: `coaching_explainer_v3`, `coaching_explainer_v4`, `coaching_decision_engine`, `gemini_tts`, `batch_coaching_validation`, `coach_reference_comparison`.
- `backend/legacy_auth_client.py` (test helper), `backend/shot_tracker_gate_diagnostic.py` (read-only diagnostic).
- `backend/tests/`: 127 test files in total.

**Not in Git but expected locally** (ignored): `backend/data/*.sqlite3` (auth and rate-limit DBs), `backend/.bullseye_cloud_benchmark/` (benchmarks), `backend/app/models/ball_detector/ball_openvino_model/` (generated export) and `*.onnx`, `backend/local_diagnostics/`, `backend/data/comparisons/`, backup copies (`*.bak`, `*.backup*`, `*.original`, `*.before_*`, backup folders), `frontend/node_modules/`, `frontend/dist/`, `backend/.env`, `backend/data/videos/`, `backend/data/analyzed/`, `backend/data/ball_frames/`, `backend/data/ball_dataset/`, `backend/data/hoop_dataset/`, `backend/runs/`, `yolo26n.pt` (auto-downloaded), Colab ZIPs, `.venv/`.

## 7. System architecture

Monolithic FastAPI process; all analysis work happens synchronously inside the request (in a threadpool). A Vite dev server serves the React UI and proxies API calls. State is the filesystem plus three SQLite files (accounts, login and registration limits). Two middlewares wrap the app: `upload_boundary` (authenticates `POST /video/analyze` before parsing) and `result_access` (job ownership on result routes).

```mermaid
flowchart LR
    U[Client: Vite React UI / Swagger UI / voice_player.html] -->|session + CSRF<br/>POST /video/analyze| API[FastAPI app/main.py<br/>accounts, upload boundary, result guard]
    API --> V[api/video.py run_full_analysis]
    V --> P1[YOLO26n person boxes<br/>tools/detect_yolo26_local.py]
    P1 --> P2[PoseAnalyzer<br/>MediaPipe + crop fallback]
    P2 --> P3[ShootingPhaseDetector<br/>whole video, unused downstream]
    V --> B[BallAnalyzer ball.pt]
    B --> BF[remove_ball_outliers → interpolate_ball_gaps]
    V --> H[HoopDetector rim_yolo26s.pt<br/>+ scene cuts + smoothing]
    P2 & BF & H --> S[ShotTracker state machine]
    S --> BO[ball_observation_store]
    S --> M[ShootingMetrics]
    M --> R[ShootingAnalysisRenderer → MP4]
    R --> BV[browser_video H.264]
    M --> C4[CoachingReportPipeline Phase 4]
    M & BO --> C5[MeasurementCoachingPipeline Phase 5]
    V --> FS[(data/analyzed/job_id/*.json, *.mp4)]
    API2[api/voice_playback.py] --> FS
    API2 --> PF[PlayerFeedbackBuilder + PlayerEvidenceExplainer]
    PF --> GW[GeminiCoachingWriter optional]
    GW --> TTS[Windows SAPI via PowerShell]
    TTS --> FS
```

Layers:
- **API layer** (`app/api`): authentication, request validation (extension, size, UUID path params), orchestration, file responses. No controllers/services split; `run_full_analysis` is a single function of about 3,400 lines (`video.py` is 7,167 lines).
- **Analysis layer** (`app/analysis`): stateful classes per CV task; pass plain dicts/lists between stages.
- **Coaching layer** (`app/coaching`): pure functions/classes over saved JSON; each module also has a CLI (`python -m app.coaching.<module> …`) for offline reruns on saved reports.
- **Persistence:** JSON + MP4 + WAV files under `backend/data/`; SQLite for accounts and rate limits.
- **External services:** Gemini REST (optional), Ultralytics asset download for `yolo26n.pt` on first run.

## 8. End-to-end workflow

The actual flow (differs from the originally envisioned flow: there is no separate frame-extraction step, phases are not used for metrics, and no coaching recommendations are produced):

`Session + CSRF check → upload (≤250 MiB) → save data/videos/<uuid>.<ext> → orientation normalisation → input-quality gate (format check, 422 on rejection; sampled rim pre-check warns only) → YOLO26 person boxes → MediaPipe pose (+crop fallback; elbow/knee/hip angles) → whole-video phase guess → ball detection (OpenVINO) → outlier rejection → gap interpolation → hoop detection + scene cuts → rim sanity filter (below hips) → shot segmentation (+ shooter recovery if zero shots) → ball-observation report → metrics → annotated MP4 → H.264 copy → Phase 4 report → Phase 5 measured report → Phase 30 mechanics evidence merged into metrics → JSON response`. Progress is published to `live_progress`. Voice, shot evidence, reviews and comparison videos are separate, later requests. The sequence diagram below predates the accounts and Phase 30 stages.

```mermaid
sequenceDiagram
    participant C as Client
    participant A as POST /video/analyze
    participant P as run_full_analysis (threadpool)
    participant FS as data/
    C->>A: multipart video
    A->>A: check extension, uuid4 job_id
    A->>FS: stream to data/videos/{job}.{ext} (1 MiB chunks)
    A->>P: run_in_threadpool
    P->>FS: detections.json (YOLO26n, every frame, CPU)
    P->>P: PoseAnalyzer (+ writes {job folder}/{job}_pose.mp4 overlay)
    P->>P: ShootingPhaseDetector (raises if <20 pose frames)
    P->>P: BallAnalyzer → outliers(3.0×) → interpolate(≤35 frames)
    P->>P: HoopDetector(detect_every=5)
    P->>P: ShotTracker.detect
    P->>FS: ball_observations.json, shooting_metrics.json, shooting_analysis.mp4
    P->>FS: shooting_analysis_browser.mp4 (optional)
    P->>FS: coaching_report.json (must match shot count or job fails)
    P->>FS: 6 Phase-5 JSON files (optional)
    P-->>A: result dict
    A-->>C: 200 JSON (includes every pose frame)
    Note over A,FS: On exception: delete upload + job folder, 500
```

Stage timings are printed as `TIMING <stage>: Xs` and returned in `stage_timings`.

## 9. Module reference

### 9.1 `app/api/video.py`
| Symbol | Purpose |
|---|---|
| `UPLOAD_DIR = data/videos`, `ANALYZED_DIR = data/analyzed` | created at import; **relative to CWD** → run from `backend/` |
| `run_full_analysis(video_path, job_id, progress_callback=None)` | the whole pipeline (§8). Returns `analysis` (pose result incl. all frames + `shooting_phases`), `shot_count`, `shots` summary, `metrics`, `processing_time_seconds`, `stage_timings`, `browser_video_status`, `measured_coaching_summary`, `coaching_summary` |
| `analyze_video` | `POST /video/analyze` (auth, 250 MiB cap, optional `player_id`) |
| result handlers | see §17 |

### 9.2 `app/analysis`
| Module | Class / function | Input → Output | Status |
|---|---|---|---|
| `pose_analyzer.py` | `PoseAnalyzer.analyze_video(video_path, player_detections_path=None)` | video (+detections.json) → `{total_frames, pose_detected_frames, pose_detection_rate, fps, frames[], analyzed_video}`; each frame: `frame` (1-based), `time` (=frame/fps), `pose_detected`, `{left,right}_{elbow,knee,hip}_angle` (`None` below 0.5 visibility), 12 landmarks `{x,y}` in **pixels** + `z` | IMPLEMENTED |
| | `load_player_boxes(...)` | validates filename/size/frame count; highest-confidence person per frame; carries box across ≤2-frame gaps | |
| `shooting_phase_detector.py` | `ShootingPhaseDetector.detect(frames)` | → `{shooting_arm, set, release, follow_through}` each `{frame,time,elbow_angle,knee_angle,wrist}` | IMPLEMENTED, unused |
| `ball_analyzer.py` | `BallAnalyzer(imgsz=640, runtime="pytorch" \| "openvino_cpu" \| "openvino_gpu").analyze_video(path, progress_callback, enable_crop_recovery, enable_hybrid_fallback)`; the API requests `openvino_gpu`. `.runtime` is the effective runtime after fallback (`.requested_runtime` the requested one) | → `{fps,total_frames,ball_detected_frames,ball_detection_rate,frames[]}`; frame: `frame` (1-based), `time` (=(frame-1)/fps), `ball_detected`, `ball{x,y,x1,y1,x2,y2,confidence}` | IMPLEMENTED |
| `hoop_detector.py` | `HoopDetector(weights=DEFAULT_WEIGHTS, conf=0.25, imgsz=960).analyze_video(path, smooth_radius=7, detect_every=3)`; `detect_frame(frame)` (one frame, used by the rim pre-check); `imgsz_from_env(environ)` | → `{rim_frames: [ {x,y,w,h} | None ] (0-indexed), scene_cuts: [bool]}` | IMPLEMENTED |
| `hoop_sanity.py` | `filter_rims_below_hips(rim_frames, pose_frames)` | → `(filtered_rim_frames, dropped_indices)`; inputs not mutated | IMPLEMENTED |
| `input_quality.py` | `probe_video`, `check_video_format`, `sample_rim_presence`, `check_rim_presence`, `coverage_warnings`, `build_report`; `VideoQualityError(code, user_message)` | see F29 | IMPLEMENTED |
| `shot_tracker.py` | `remove_ball_outliers(frames, max_speed_factor=3.0)` (**mutates input**), `interpolate_ball_gaps(frames, max_gap=35)` (sets `interpolated: True`, `confidence: 0.0`), `ShotTracker.detect(pose, ball, rim, cuts, fps)` | → `{shots:[{shot_number,start_frame,release_frame,end_frame,arm,color,trajectory:[{frame,x,y,interpolated,confidence}]}]}` | IMPLEMENTED |
| `shooting_metrics.py` | `ShootingMetrics.analyze(shot_result, pose_result, ball_result, rim_frames, fps)` | → `{shot_count, pixels_per_meter, shots:[{…set, release, follow_through, trajectory}]}` | IMPLEMENTED |
| `shooting_analysis_renderer.py` | `ShootingAnalysisRenderer.render(video, shots, metrics, out, rim_frames, pose_frames, sequence_report, layout)` | annotated MP4: H.264 (frames piped to FFmpeg libx264, CRF 20, `veryfast`, yuv420p, faststart) since 2026-12-19; falls back to OpenCV mp4v without FFmpeg or with an odd frame size | IMPLEMENTED |
| `browser_video.py` | `ensure_browser_video(source, destination=None, ffmpeg_exe=None, timeout_seconds=180)` | verified H.264 copy, atomic publish, reuse if valid; CLI `python -m app.analysis.browser_video --input …` | IMPLEMENTED |
| `single_video_mechanics_schema.py` | `new_shot_mechanics`, `set_phase_frame`, `set_metric` | strict schema (`schema_version` 1.1): 5 phases, 20 metrics (`knee_angle_setup/release/follow_through` added in `angle-unify`), 4 states; observed values require evidence frames | IMPLEMENTED (via Phase 30) |
| `single_video_evidence_adapter.py` | `adapt_shot(s)(…, fps=, ball_frames=)` | fills elbow/hip/knee angles at setup (= `set_frame`), release (the release rule) and follow-through (= `follow_through_frame`) with the same frames and values as `shooting_metrics.json` (overlay, tips). Every row carries a `reason`; a missing angle is `not_visible`, an undetected set/follow-through frame `insufficient_evidence`, a row no code fills `not_assessed` | IMPLEMENTED (via Phase 30); shared rules since `angle-unify` |
| `observed_ball_arc.py` | `analyze_observed_arc(ball_frames, release_frame, end_frame, max_release_gap=2)` | 2D release direction + quadratic y(t) fit on non-interpolated detections. The results card and the mechanics panel label it **"2D ball-flight angle (uncalibrated, image-space)"** (was "2D image angle (uncalibrated)" before `angle-unify`) and shows values outside **10–75°** as "Not measured" (display rule, 2026-12-16; e.g. video5 −3.0°). No accuracy measurement exists (no angle labels). The video overlay labels ball velocities "(estimated)" | IMPLEMENTED (via Phase 30) |
| `single_video_shot_analysis.py` | `analyze_single_video_shots(job_id, shots, pose_frames, ball_frames, *, fps=None)` | combines the two above; `shot_outcome: "unknown"` | IMPLEMENTED (via Phase 30) |
| `follow_through_evidence.py` | `analyze_follow_through(pose_frames, release_frame, end_frame, shooting_hand, follow_through_frame, fps=None)` | `follow_through_2d`: release-rule elbow (`elbow_angle_release_degrees`, `release_angle_frame`), elbow at the shared `follow_through_frame` and wrist displacement (release frame → follow-through frame). `elbow_extension_change_degrees` was removed on `angle-unify` (≈ 0 under the shared release rule; the card shows set → release instead). Before `angle-unify` it used the release-frame elbow and the latest observed frame within 12 frames | IMPLEMENTED (via Phase 30) |
| `job_access_capabilities.py` | `JobAccessCapabilities.initialize/issue/verify/revoke` | 64-hex bearer tokens; SHA-256 digests in SQLite; constant-time compare | LIBRARY ONLY |
| `safe_job_status.py` | `public_job_status(record, now)` | queued/processing/needs_review/completed/failed projection | works; only caller is broken |
| `single_attempt_queue.py` | `SingleAttemptLeasedQueue.claim_next` | subclass of `IdentityBoundLeasedJobQueue` (restored `820192b`) | LIBRARY ONLY |
| `atomic_job_submission.py` | `AtomicJobSubmission.initialize/submit/verify/revoke` | job row + capability in one transaction | LIBRARY ONLY |
| `shot_detector.py`, `trajectory_renderer.py` | early prototypes | — | DEPRECATED |
| Modules added 2026-11-22 | see §4 F20–F27 and §6 | — | per §3 |

### 9.3 `app/coaching` — see §14–15. Every module there exposes a CLI and is covered by unit tests.

### 9.4 `tools/`
- `detect_yolo26_local.py` — `detect_video(video_path, output_path)`: `YOLO("yolo26n.pt")`, `device="cpu"`, `imgsz=640`, `conf=0.25`, `classes=[0]` (person), every frame. Output schema: `{video:{filename,width,height,fps,frame_count}, frames:[{frame, detections:[{class_id,class_name,confidence,bbox_xyxy}]}]}`.
- `shot_labels.py` — M1 label format (`eval/labels/<clip_id>.shots.json`, schema 1.1; 1.0 files stay valid). 1.1 adds an optional per-shot `follow_through_frame` (null or after `release_frame`; marked with `f` in `label_shots`; drafted by Claude for all 17 dev shots on 2026-11-23 as the onset of full extension, **not yet verified by the owner**). Rules: 1-based inclusive frames, `start <= set <= release <= end`, `set_frame` may be `null`, no overlapping shots, `outcome` ∈ `made|missed|unknown` and must be `unknown` unless `rim_visible`, `arm` ∈ `left|right`, clip SHA-256. Validation plus atomic no-overwrite saves; `python -m tools.shot_labels <files>` validates.
- `eval_manifest.py` — `eval/manifest.json`: clips kept outside Git (`path/to/clips`, or `BULLSEYE_CLIPS_DIR`) recorded by relative name, SHA-256, size, fps, frame count and hand-entered tags. `python -m tools.eval_manifest add <file> --tag camera_angle=side` / `check`.
- `eval_frame_hashes.py` — training leak guard: 64-bit dHashes (8 orientations) of every 5th frame of every manifest clip → `eval/frame_hashes.json` (gitignored, refuses to overwrite). The retrain notebook drops public-dataset images within Hamming 8 of any. `python -m tools.eval_frame_hashes --clips-dir path/to/clips`.
- `label_shots.py` — OpenCV labelling window. `python -m tools.label_shots <clip>` (`--resume` to edit; `--rotate 90|180|270` rotates the display clockwise for sideways phone video without changing frame numbers). Decodes every frame once so frame numbers are decoded counts. Keys: `a/d` ±1, `A/D` ±10, space play, `n` new shot, `s/t/r/e` mark start/set/release/end, `m/x/u` outcome, `v` rim visible, `L/R` arm, `[`/`]` select shot, `1–4` jump to marks, `Del` twice delete, `w` save, `q` quit, `h` help.
- `evaluate.py` — M1 harness. **Run mode** (preferred): `python -m tools.evaluate --run --clips-dir path/to/clips [--split dev|test] [--clip <id> ...]` checks each labelled manifest clip's SHA-256 against the manifest and its label (`--split` keeps only clips with that manifest `split` tag; a report mixing splits says so in its limitations), runs `run_full_analysis(output_root=eval/runs/<run_id>/<clip_id>)` with a fresh UUID4 `job_id` per clip (Phase 30 mechanics requires one) (no upload, no account, no database row; gitignored), scores it, and records per-clip seconds, stage timings, the ball runtime actually used (`ball_runtime`: requested/effective/device), the three `BULLSEYE_*` behaviour flags and Python/platform; a clip the pipeline fails on is reported `failed` and its labelled shots count as missed. **Saved-results mode**: `--job <clip_id>=data/analyzed/<job_id>` (or `--jobs-map`) scores existing job folders. Both match predicted to labelled shots one-to-one by release frame (±5 default, closest first) and report shot precision/recall/F1, release/start/end frame error (median/mean/p90/max of \|error\|, signed bias, predicted − labelled), set and follow-through frame error where both label and prediction have the frame (predictions without a per-shot `set_frame` fall back to the legacy `set.frame` = `start_frame`, recorded as `predicted_set_basis`), arm agreement and a made/missed confusion table. Reports (schema 1.4) go to `eval/results/` (`<run_id>.json` or `<date>_<commit>.json`) and are never overwritten.
- `import_yolo26.py` — validates a Colab ZIP against the original video (filename, resolution, FPS, frame count, per-frame sequence, SHA-256 for schema v2, size limits) and optionally runs `test_shooting_analysis_video.py`.

## 10. Pose estimation

| Item | Implementation |
|---|---|
| Model | MediaPipe Pose (BlazePose), `model_complexity=1`, video mode for full frame, `static_image_mode=True` for crops; detection/tracking confidence 0.5 |
| API | legacy `mp.solutions.pose` and `mp.solutions.hands`. **Removed in newer MediaPipe** (verified: 0.10.32 has no `mp.solutions`). Do not upgrade MediaPipe without porting both to the Tasks API. |
| Keypoints stored | shoulders, elbows, wrists, hips, knees, ankles (L/R) as pixel `x,y` + MediaPipe `z`. Hand and finger landmarks are extracted **only near shot releases** by `release_window_hands.py` (legacy `mp.solutions.hands`), not stored per pose frame. |
| Angles stored per frame | `left/right_elbow_angle` (shoulder-elbow-wrist), `left/right_knee_angle` (hip-knee-ankle), `left/right_hip_angle` (shoulder-hip-knee, since `42cdc4f`), and since video v2 `left/right_shoulder_angle` (hip-shoulder-elbow) and `left/right_wrist_angle` (elbow-wrist-index knuckle), computed in **image pixels** by `joint_angles.stored_angles` and `None` when any of the three landmarks has visibility below 0.5 (knee included). Every landmark carries `visibility` (all since `angle-unify`; before, only wrists and hips, and the angles were computed on normalised 0–1 coordinates, which distorts them on non-square video). This is the **only** angle source: `shooting_metrics` (overlay, tips), the Phase 30 panel and `follow_through_2d` read these values and never recompute angles from landmarks. Shooter-pose recovery stores the same. |
| Player selection | YOLO26 highest-confidence person per frame, used **only when full-frame MediaPipe fails**. MediaPipe itself tracks whichever person it finds. |
| Phase detection | Per-shot events come from the ShotTracker (start=possession, release=ball leaves hand, end=near rim). The pose-based `ShootingPhaseDetector` is a single whole-video guess and is not used. |
| Side effect | writes a MediaPipe overlay video `<stem>_pose.mp4` on every run. `analyze_video(..., output_dir=None)`: the pipeline passes the job folder, so it lands in `data/analyzed/<job>/<job>_pose.mp4` and is removed with the job folder (B6, fixed on `m1-evaluation`). Standalone scripts that omit `output_dir` still write `data/analyzed/<stem>_pose.mp4`. Nothing reads the file. |
| Limitations | single person; 2D only (perspective-dependent angles); hand/finger mechanics impossible with stored landmarks; crop fallback tied to one video when no detections file; legacy API pin. |

Historical (not verifiable in repo): an earlier run on one clip reported 791 frames, 664 with pose (83.94 %), 29.97 FPS, left arm, set/release/follow at frames 548/581/614. The "wrist-only release" and "fixed windows" limitations noted then **still apply** to `shooting_phase_detector.py`.

## 11. Ball, hoop and person detection

| Detector | Weights | Classes | Inference settings | Training provenance |
|---|---|---|---|---|
| Person | `yolo26n.pt` (COCO, auto-downloaded) | person (0) | CPU, imgsz 640, conf 0.25, every frame | pretrained, not fine-tuned |
| Ball | **API default:** OpenVINO export `app/models/ball_detector/ball_openvino_model` (generated from `ball.pt` by `python -m tools.export_ball_openvino`, gitignored) on `intel:gpu` → `intel:cpu` → PyTorch `ball.pt` fallback. Class default: `backend/app/models/ball_detector/ball.pt` (not included). Optional hybrid fallback: `hybrid_yolo26_step28ci_best.pt` (not included) | `ball` = class 0 | imgsz 640, conf 0.25, `max_det=1`, every frame | **NEEDS VERIFICATION** — no training script, dataset YAML, metrics or notebook in Git. File size is consistent with an "s"-size YOLOv8/YOLO11 model, but architecture is unverified. |
| Hoop | **Default (2026-12-05):** `backend/app/models/hoop_detector/rim_yolo26s.pt` (LFS, 20.4 MB, YOLO26s, Colab, public CC BY 4.0 datasets; epoch 19 of a planned 30, val mAP50 0.848). Legacy: `best.pt` (not included, YOLOv8s) | `rim` = class 0 (legacy: `hoop`); highest-confidence box, reported as its top band (h = 0.32 w) for `rim` | imgsz 960 (`BULLSEYE_HOOP_IMGSZ`), conf 0.25, every 5th frame + cuts; rims below the shooter's hips dropped | Rim: training data, licences and dev/test evaluation in `docs/model_cards/hoop_ball_retrain.md`. Legacy `best.pt`: **NEEDS VERIFICATION** (custom-labelled set suggested by `extract_frames.py`/`thin_frames.py`) |

Dataset tooling present: `extract_ball_frames.py` takes 40 evenly spaced frames from each `data/videos/*.mp4` into `data/ball_frames/` (12 videos × 40 = 480 matches the historical "~480 frames"). Roboflow (single class `ball`, auto-annotation explored) was used outside the repo; no export or API usage is committed.

## 12. Ball tracking & shot segmentation

**Cross-frame association:** there is no tracker (no Kalman filter, no IoU matching). Each frame keeps at most one detection (`max_det=1`), then:

1. **Outlier rejection** (`remove_ball_outliers`): reject a detection if its distance from the last *accepted* detection exceeds `3.0 × ball_diameter × frames_elapsed`. A first false positive becomes the anchor and can cause real detections to be rejected.
2. **Gap interpolation** (`interpolate_ball_gaps`): linear fill for gaps ≤35 frames bounded on both sides; marked `interpolated: True`. Downstream evidence modules exclude interpolated points; the ShotTracker uses them, but requires an **observed** point to end a shot at the rim.

**ShotTracker state machine** (all thresholds are multiples of the ball's pixel diameter `d`):

| Constant | Value | Meaning |
|---|---|---|
| `HAND_NEAR` | 2.5 d | wrist within this → possession candidate |
| `MIN_POSSESSION_FRAMES` | 3 | consecutive close frames to enter POSSESSION |
| `RELEASE_DIST` | 1.5 d | hand must be farther than this at release |
| `UP_STEP` / `UP_TOTAL` | 0.15 d / 0.30 d | upward movement over 1 / 2 frames to call release |
| `LOST_POSSESSION` | 4.0 d | reset if ball this far from hand during POSSESSION |
| `RIM_X/Y_TOLERANCE` | 1.0 w / 1.5 h | "near rim" box |
| `HEADING_RATIO` | 0.7 | distance to rim must shrink to <70 % of release distance |
| `FALL_LIMIT` | 4.0 d | fall below apex → reset (kept as shot if ≥10 flight frames and approached rim) |
| `FLIGHT_TIMEOUT_SECONDS` | 3.0 | abandon flight |

Scene cuts reset the state. Each shot gets the arm whose wrist is nearest the ball at release; release timing is refined by `temporal_release.py`. If the tracker finds zero shots, `shooter_pose_recovery.py` may re-run pose for other detected players without replacing any tracker shot. The tracker makes **no make/miss decision** (see F22). The frame 255–280 debug block was removed in `42cdc4f`.

## 13. Shooting analysis methodology & metrics

Per shot (`ShootingMetrics._analyze_shot`), using the shot's arm:

Each shot also carries `set_frame`, `follow_through_frame` (int or null) and a `phase_detection` block (methods, windows, usable pose-frame counts, an observed-ball `ball_pause_frame` for comparison only, limitations). The whole-video `ShootingPhaseDetector` is informational and non-fatal (`c8dabae`).

| Metric | Frame used | Implemented | Caveat |
|---|---|---|---|
| Elbow / hip / knee angle at "set" | per-shot `set_frame` (B3, `5fdbd93`): maximum shooting-elbow flexion with the wrist above the shoulder in [max(start, release − 0.7 s), release − 1] | yes | `set: {"frame": null, "status": ...}` when fewer than 3 visible pose frames. On M1 dev (11 matched shots): median \|error\| 3 frames (n = 9; 2 null), bias −4.6, max 11; before (start_frame) median 32 |
| Wrist position, ball position at set | `set_frame` | yes | pixels |
| Torso lean (`body_alignment.torso_lean_angle`) | set | yes | shoulder-center vs hip-center, 2D |
| Elbow angle at release | **`release.angle_frame`** (`8a1a40f`, owner-approved 2026-12-02): the frame with the largest elbow angle in [release_frame, release_frame + 0.15 s] (`floor(0.15·fps + 0.5)` frames: 5 at 30 fps; clipped to end_frame; ties → earliest). Recorded with `release.angle_window` and `release.release_frame_elbow_angle` (the old value at the release frame) | yes | the arm is still extending at the detected release (test08 shot 3: 90° at the release frame, 159° three frames later). Since `angle-unify` the rule lives in `joint_angles.release_angles` and Phase 30 `mechanics.metrics.elbow_angle_release` (evidence frame = `angle_frame`) and `follow_through_2d` use it too |
| Hip / knee at release | `release_frame` | yes | |
| Arm extension ratio | release (`angle_frame`, same frame as the release elbow), follow-through | yes | shoulder→wrist ÷ (upper arm + forearm) |
| Release height (px from top, relative to hip) | release | yes | pixels; ball may be interpolated |
| Ball velocity at release (px/s, m/s) | release | yes | `None` if release ball is interpolated; uses nearest observed point within 10 frames |
| Follow-through angles, extension, balance (hip-center vs ankle-center offset) | per-shot `follow_through_frame`: first frame in (release, release + 0.5 s] whose elbow angle is within 5° of the window maximum (onset of the extension plateau, `244e353`; was the raw maximum) | yes | **not validated** (labels are unverified Claude drafts; provisional M1 dev error median 1 frame, bias +0.9); null when fewer than 2 visible pose frames. Before `5fdbd93` this used `end_frame` (ball near rim) |
| Trajectory avg / peak / initial velocity | detector-observed ball points at or after release, paired only across adjacent frames (B2, `78b41be`) | yes | omitted when no such pair exists (e.g. the ball leaves the frame in flight); the block also reports `flight_point_count`, `observed_flight_point_count`, `velocity_pair_count` and `velocity_basis`. Before `78b41be` it used all points, including possession and interpolated ones |
| Pixel→metre scale | mean rim box width ÷ 0.4572 m | yes | ignores perspective and that the box includes rim thickness |
| Shoulder alignment to hoop, knee-bend depth/timing, release time (set→release ms), jump height, shot arc/entry angle, make/miss, consistency across shots | — | **NOT IMPLEMENTED** in metrics (Phase 4 `form_comparison` reports descriptive cross-shot angle ranges; `observed_ball_arc` gives a 2D direction in an unwired module) | |

## 14. Coaching layer (Phases 4–5)

All modules are deterministic, LLM-free and refuse to grade technique.

**Phase 4 — `CoachingReportPipeline`** (→ `coaching_report.json`)
- `FormComparisonAnalyzer`: per-phase elbow/hip/knee values and cross-shot ranges; no ideal angles.
- `CoachingFeedbackEngine`: maps the above to 4 rules (`preparation`, `connection`, `balance`, `guide_hand`) from `coaching_rules.json`; only trusts `seemikedunn.com` / `hustletraining.com` hosts; `first_review_suggestion` like *"Compare release frames for elbow angle: X degree observed range. This does not imply incorrect technique."*
- `TemporalFormAnalyzer`: per-shot angle series for set→release etc. with quality gates `MIN_COVERAGE 0.80`, `MAX_MISSING_RUN 3`, `MIN_CONSECUTIVE_PAIRS 5` → `sufficient_for_descriptive_timing` / `insufficient_for_reliable_timing`.

**Phase 5 — `MeasurementCoachingPipeline`** (→ 6 JSON files)
`TemporalFormAnalyzer` → `BallEvidenceAdapter` (joins detector-only ball evidence from `ball_observation_store`) → `TechniqueSignalIntegrator` (+ `TechniqueEvidenceValidator`, `MechanicsSignalExtractor`) → `CoachingReferenceRegistry` (22-topic catalog + curated evidence overlay; preserves verification levels) → `CoachingReviewGenerator` (review questions only) → `MeasurementCoachingFeedback` (attaches frame-numbered measurements). The orchestrator asserts that shot counts never change, `intended_form_match == "not_assessed"`, `official_endorsement is False`, `corrections_generated == 0`.

**What the player actually gets:** observations and questions, e.g. "how does your hip angle change between frames A and B", never "bend your knees more".

## 15. Player feedback & voice layer (Phases 6–7)

`IMPLEMENTED`:
- `PlayerFeedbackBuilder` (`player_feedback.py`): display cards from the measured report with replay seconds computed from the real FPS.
- `PlayerEvidenceExplainer`: adds evidence-limit explanations, keeps old fields.
- `GeminiCoachingWriter` + `coaching_script_validator`: Gemini receives only IDs and pre-written sentences and returns `{style, evidence_ids}`; the script is assembled locally from approved sentences (≤85 words, fixed safety line). Without `GEMINI_API_KEY` a local plan is used.
- `english_voice.synthesize_windows_wav`: PowerShell `System.Speech` → WAV; refuses to overwrite. **Fails on Linux/macOS.**
- `run_pipeline` writes `voice_manifest.json` last so a partial run is never advertised.
- `voice_player.html`: video + per-shot audio; calls `POST /voice?use_gemini=true`.

`IMPLEMENTED` (modules restored in `820192b`, router mounted): `coach_voice_browser.py` + `coaching_explanation_voice_v4.py` ("Phase 7: persistent voice checkpoints and quota handling"). Gemini TTS (`gemini_tts.py`, default model `gemini-3.8-flash-lite-tts`, `NEEDS VERIFICATION`), voice "Kore", Windows fallback, HTTP 429 quota parsing, output in the `coach_voice_v4/` folder. `POST …/coach-voice` is loopback-only and **defaults to the Windows voice** (`use_gemini=false`, also used by the replay page); Gemini TTS is opt-in, per D7 (`0731ed6`).

`LIBRARY ONLY` (CLIs, no route), summarised from the uncommitted local notes `README_NATURAL_COACHING_VOICE.md` and `README_COACHING_FOCUSES_AND_TEN_VIDEOS.md`:
- `coaching_decision_engine.py`: picks a coaching focus per shot from saved evidence; never labels unvalidated hand or hip technique as wrong and never guesses made/missed.
- **Removed 2026-12-21 (branch `cleanup-voice`, owner):** the Gemini CLI-only voice scripts `natural_coaching_voice.py` (Phase 6.6), `coaching_focus_voice.py` and `coaching_explanation_voice_v3.py`, with their tests. No route or app module imported them; the voice routes use `coaching_audio_pipeline.py` and `coaching_explanation_voice_v4.py`, which are unchanged.
- `batch_coaching_validation.py`: reruns the decision engine over saved reports for up to ten local videos (posting missing ones to the local API), with no Gemini or TTS calls, and reports per-video errors explicitly.

## 16. Job infrastructure

**Live since `a3c6576` (2026-12-02):** `app/analysis/analysis_jobs.py` (`AnalysisJobStore`, `AnalysisWorker`, `AnalysisJobService`). `POST /video/analyze` queues the upload in SQLite (`data/analysis_jobs.sqlite3`, `BULLSEYE_JOBS_DB`) and one in-process worker thread runs `run_full_analysis` in upload order. Limits, checked before the upload is read and again atomically on submit: one active job per user (409 `job_in_progress`), `BULLSEYE_DAILY_JOB_LIMIT` (default 10) jobs per user per 24 h (429 `daily_limit`), `BULLSEYE_QUEUE_LIMIT` (default 5) waiting jobs (503 `queue_full`). A job that was running when the process stopped is marked failed (`interrupted`; outputs are never overwritten, so it is not re-run). The worker starts on first use, or at startup with `BULLSEYE_JOB_WORKER_AUTOSTART=1` (set in `compose.yaml`). **9:16 exports use the same worker (2026-12-31):** they wait in their own table `export_jobs` in the same database, in one first-come, first-served order with the analyses, so an export never runs next to an analysis or another export. At most `BULLSEYE_QUEUE_LIMIT` exports wait (503 `queue_full`); they do not count towards the per-user limits. An export interrupted by a restart is marked failed and can be requested again. **Coach comparison videos (2026-12-31)** follow the same rules in their own table `comparison_jobs`, with their own cap of `BULLSEYE_QUEUE_LIMIT` waiting jobs; the same pair of shots is made once and reused. **Requires one uvicorn worker process.** The older prototypes below were not reused (leases/reclaiming target separate worker processes).

**Prototypes (unwired).** Groundwork for asynchronous, access-controlled jobs. **All modules are in Git** (restored in `820192b`/`42cdc4f`) **and tested, but none is mounted or called by `/video/analyze`.** `single_attempt_queue.py` and `atomic_job_submission.py` build on `identity_bound_queue.py` → `leased_job_queue.py`; `leased_job_worker.py` processes one leased job; `persistent_job_queue.py` + `background_job_worker.py`, `guarded_analysis_worker.py`, `isolated_real_analysis.py` (subprocess isolation via `worker_adapter.py`, `video_output_guard.py`) are alternative worker paths. Routers `leased_job_status.py` (`GET /api/leased-jobs/{job_id}/status`, `BULLSEYE_LEASED_STATUS_TOKEN`, `BULLSEYE_LEASED_STATUS_DB`) and `background_job_status.py` (`GET /api/background-jobs/{job_id}/status`, `BULLSEYE_JOB_STATUS_TOKEN`, `BULLSEYE_LEASED_JOB_DB`) are not included in `main.py`. Roadmap M6 decides which path to wire and which to delete.

## 17. API documentation

Base: `http://127.0.0.1:8000`. Interactive docs: `/docs`. List generated from the app's OpenAPI schema on 2026-11-22 (33 routes).

**Authentication:** `/auth/*` and `/coach/*` manage sessions. `POST /video/analyze` and every `/video/results/...` route require the `bullseye_session` cookie (state-changing requests also need the `bullseye_csrf` cookie echoed in the `X-Bullseye-CSRF` header) and job ownership: a player owns their jobs; a coach owns jobs attached to their player profiles. Voice generation routes are additionally loopback-only.

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | health: `{"project":"Bullseye","status":"running"}` |
| POST | `/auth/register` | create a `player` or `coach` account (rate-limited) |
| POST | `/auth/login` · `/auth/logout` | session cookies (login rate-limited) |
| GET | `/auth/me` | current user |
| GET/POST | `/coach/players` | list / create the coach's player profiles |
| GET | `/coach/players/{player_id}/jobs` | jobs attached to a player |
| POST | `/video/analyze` | upload (≤ 30 s, ≤ 250 MiB) and queue the analysis; 202 `{job_id, state, status_url}` (form field `player_id` required for coaches, rejected for players) |
| GET | `/video/results/{job_id}/status` | `queued` / `running` / `completed` / `failed`, queue position, safe error `{code, message}` |
| GET | `/video/progress/{request_id}` | live progress of a running analysis |
| GET | `/video/results/{job_id}/video` · `/stream` · `/browser-video` | annotated MP4 (download / inline / H.264) |
| GET | `/video/results/{job_id}/metrics` · `/coaching` · `/ball-observations` · `/measured-coaching` | saved JSON reports |
| GET | `/video/history` | the signed-in account's own analyses with shot and tip counts (F31) |
| GET | `/video/results/{job_id}/tips` | evidence-gated tips `shot_tips.json` (F30; 404 if missing) |
| POST | `/video/results/{job_id}/vertical-video` | queue the 9:16 export (202, CSRF; §16); 404 for analyses before video v2, 503 when too many wait |
| GET | `/video/results/{job_id}/vertical-video/status` | `not_requested`, `queued` (with `queue_position`), `running`, `completed` or `failed` |
| GET | `/video/results/{job_id}/vertical-video` | the finished 9:16 MP4 (F8); never renders, 404 until it is ready |
| GET | `/video/results/{job_id}/shot-evidence` | outcome evidence per shot (`EXPERIMENTAL`) |
| GET | `/video/results/{job_id}/shots/{n}/post-window-evidence` · `/review` · `/player-summary` | per-shot evidence views |
| GET | `/video/results/{player_job_id}/coach-reference-comparison` | compare with a coach reference job |
| POST | `/video/results/{player_job_id}/shots/{n}/comparison-video?reference_job_id=…&reference_shot_number=…&coach_approved=true` | queue the coach comparison MP4 (202, CSRF; §16); 404 / 422 when the two shots cannot be compared, 503 when too many wait |
| GET | `…/comparison-video/status` (same query) | same states as the 9:16 export |
| GET | `…/comparison-video` (same query) | the finished comparison MP4; never renders, 404 until it is ready |
| GET | `/video/results/{job_id}/player` | HTML replay + voice page |
| GET | `/video/results/{job_id}/coach-feedback` | coach feedback JSON |
| POST | `/video/results/{job_id}/voice?use_gemini=false` | player narration (loopback only) |
| GET | `/video/results/{job_id}/voice/manifest` · `/voice/player-feedback` · `/voice/shot/{n}` | player voice outputs |
| POST | `/video/results/{job_id}/coach-voice?use_gemini=false` | coach voice v4 (loopback only; Gemini TTS only with `use_gemini=true`) |
| GET | `/video/results/{job_id}/coach-voice/manifest` · `/coach-voice/shot/{n}` | coach voice outputs |
| GET | `/api/jobs/{job_id}/shot-statistics` | made/missed totals from human-verified labels only (`outcome_policy: human_review_only` on branch `made-missed`) |
| PUT | `/api/jobs/{job_id}/shots/{shot_number}/outcome` | branch `made-missed`: body `{"outcome": "made"|"missed"|"unknown"}`; job owner only (ownership guard, CSRF); 404 for an unknown shot, 422 for a shot without evidence frames; returns the updated statistics |
| GET | `/api/leased-jobs/{job_id}/status`, `/api/background-jobs/{job_id}/status` | **not mounted** |

`job_id` path params are typed `UUID`, so malformed IDs return 422 and paths cannot traverse.

### POST /video/analyze
Request: `multipart/form-data`, field `file`.

Requires a logged-in session and the CSRF token (use the frontend, or log in via `/docs` first). Without them the upload boundary returns 401/403 before the body is read.

**Since `a3c6576` the analysis is queued.** Response **202** `{"job_id": "uuid4", "state": "queued", "status_url": "/video/results/{job_id}/status"}`. Poll the status route; when it says `completed`, read the results routes (`/metrics`, `/video`, …). Upload refusals: 409 `job_in_progress`, 429 `daily_limit`, 503 `queue_full`, 422 `video_too_long` / `unreadable_video` (length is checked at upload against `BULLSEYE_MAX_VIDEO_SECONDS`, default 30). Pipeline rejections and failures now appear in the status route (`error.code`, `error.message`; unexpected errors give `analysis_failed` with a generic message).

The dict below is what `run_full_analysis` returns (no longer sent to the client; kept for reference):
```json
{
  "job_id": "uuid4", "filename": "uuid4.mp4",
  "analysis": {"total_frames": 0, "pose_detected_frames": 0, "pose_detection_rate": 0.0, "fps": 0.0,
               "frames": ["…every frame…"], "analyzed_video": "data/analyzed/uuid4/uuid4_pose.mp4",
               "shooting_phases": {"shooting_arm": "right", "set": {}, "release": {}, "follow_through": {}}},
  "shot_count": 2,
  "shots": [{"shot_number": 1, "arm": "right", "start_frame": 0, "release_frame": 0, "end_frame": 0, "trajectory_points": 0}],
  "metrics": {"shot_count": 2, "pixels_per_meter": 0.0, "shots": ["…§13…"]},
  "processing_time_seconds": 0.0,
  "stage_timings": {"YOLO26": 0.0, "POSE_AND_PHASES": 0.0, "BALL_DETECTION": 0.0, "HOOP_DETECTION": 0.0,
                    "SHOT_TRACKING": 0.0, "METRICS": 0.0, "RENDERING": 0.0, "BROWSER_H264": 0.0,
                    "MEASURED_COACHING": 0.0, "TOTAL_PIPELINE": 0.0},
  "browser_video_status": "available | unavailable",
  "measured_coaching_summary": {"status": "available", "intended_form_match": "not_assessed",
                                "corrections_generated": 0,
                                "shot_reviews": [{"shot_number": 1, "review_candidate_count": 0, "timing_quality": "…"}]},
  "coaching_summary": {"intended_form_match": "not_assessed", "first_review_suggestion": "…", "shots": []},
  "video_url": "/video/results/{job}/video", "metrics_url": "…/metrics", "coaching_url": "…/coaching",
  "ball_observations_url": "…/ball-observations", "measured_coaching_url": "…/measured-coaching | null"
}
```
Errors at upload: 401/403 not logged in or bad CSRF; 400 `No file provided` / `Unsupported video format`; 409/429/503 limits (above); 413 over 250 MiB; 422 `{"detail": {"code", "message"}}` video too long or unreadable. The ownership (history) row is written only after these upload checks pass (B16 fix, 2026-12-19), so a refused upload leaves no history entry. Errors during analysis (status route, `failed`): input-quality rejection (F29) with its code and message, otherwise `analysis_failed` (includes "no pose detected", "<20 pose frames", detections mismatch, missing weights, Phase-4 shot-count mismatch).

### POST /video/results/{job_id}/voice
Requires `shooting_analysis.mp4`, `temporal_form.json`, `measured_coaching_report.json` in the job folder and the original upload in `data/videos/`. Returns the manifest. 404 missing inputs · 409 partial previous output exists (never overwritten) · 422 inconsistent evidence · 500 synthesis failure · 403 non-loopback · **503 `Voice is unavailable on this server`** off Windows or with `BULLSEYE_VOICE_ENABLED=0` (D7, `7e78c93`; same for `/coach-voice`).

## 18. Outputs & generated files

All under `backend/data/` (gitignored). Persisted indefinitely; no cleanup job.

| File | Producer | Format | Notes |
|---|---|---|---|
| `videos/<job>.<ext>` | `analyze_video` | original upload | deleted on failure; needed later by voice routes |
| `analyzed/<job>/orientation_normalized.mp4` | `video_orientation` | H.264 | only for rotation-tagged input; the upright copy every stage analyses (detections.json `video.filename` then names this file) |
| `analyzed/<job>/detections.json` | `detect_yolo26_local` | JSON | person boxes per frame |
| `…/<job>_pose.mp4` | `PoseAnalyzer` | MP4 (mp4v) | MediaPipe overlay; not served or read. Was `analyzed/<job>_pose.mp4` outside the job folder before the B6 fix; old copies there can be deleted by hand |
| `…/ball_observations.json` | `ball_observation_store` | JSON | raw vs accepted detections, per-shot windows |
| `…/shooting_metrics.json` | `ShootingMetrics` | JSON | download via `/metrics`; includes `input_quality` (F29) |
| `…/shooting_analysis.mp4` | renderer | H.264 MP4 (CRF 20) since 2026-12-19; mp4v in the fallback and in older jobs | browser-playable unless the mp4v fallback was used; chart panel and replays since video v2 |
| `…/overlay_data.json` | `vertical_export` | JSON | drawing data (shots, compact pose, rims, sequence curves, `layout`) for the 9:16 export and the comparison video; not served; optional |
| `…/shooting_analysis_vertical.mp4` | `vertical_export` | H.264 1080×1920 | created on request |
| `…/shooting_analysis_browser.mp4` | `browser_video` | H.264 yuv420p: **stream copy** when the source is already H.264 (no second compression), otherwise re-encoded at CRF 20 (was 22) | optional |
| `…/coaching_report.json` | Phase 4 | JSON | failure here fails the whole job |
| `…/temporal_form.json`, `mechanics_evidence.json`, `technique_reference_review.json`, `source_registry_review.json`, `coaching_review_questions.json`, `measured_coaching_report.json` | Phase 5 | JSON | optional; removed on Phase 5 failure (measured file) |
| `…/shot_tips.json` | `evidence_tips` (F30) | JSON | optional; `tips_status` in the response; never overwritten |
| `…/voice_playback/voice_manifest.json`, `player_feedback.json`, `shot_NNN_english_ai_voice.wav`, `*.narration.txt` | voice route | JSON/WAV/TXT | built in a temp dir then renamed |
| `…/coach_voice_v4/…` | coach voice v4 | JSON/WAV | loopback-only route |
| `…/hoop_observations.json`, `…/shooter_recovery_diagnostic.json`, `…/ball_visualization_candidates.json` | pipeline | JSON | hoop positions (with `imgsz` and `sanity_filter` since fix 4); zero-shot recovery diagnostics; opt-in recovery candidates |
| `eval/runs/<run_id>/<clip_id>/<job_id>/…` (under `backend/`; `<clip_id>/` without `<job_id>` before `735b438`) | `run_full_analysis(..., output_root=...)` from the M1 harness | same files as a job folder | gitignored; the folder must be new; no database rows, not served by the API |
| `comparisons/comparison_<id>.mp4` | comparison job in the queue (one file per pair of shots) | MP4 | gitignored |
| `auth.sqlite3`, `login_rate_limits.sqlite3`, `registration_rate_limits.sqlite3` | accounts | SQLite | gitignored; paths overridable by env |

## 19. Database, authentication, frontend

- **Database:** SQLite only. `data/auth.sqlite3` (`users` with role `player|coach` and argon2 hash, sessions, coach-owned player profiles, job ownership; on branch `made-missed` also `shot_outcome_labels`) plus two rate-limit databases. The queue modules define more SQLite schemas but are not mounted.
- **Authentication/authorization:** local accounts (F20). Uploads and results require a session; results require ownership. Voice generation is additionally restricted to loopback clients. **Security review required before any non-local deployment** (decision D6).
- **Frontend:** `frontend/` (F21). Run with `npm install` then `npm run dev` (from `frontend/`), with the backend on `127.0.0.1:8000`. `voice_player.html` and `/docs` remain available.

## 20. Datasets, model weights & training

| Asset | In Git? | Status |
|---|---|---|
| `ball.pt`, `best.pt`, `hybrid_yolo26_step28ci_best.pt` | **no** | Not distributed: training images not cleared for redistribution. Train your own ball model: [Ball model](#ball-model-not-included) |
| `rim_yolo26s.pt` | yes (LFS) | Default rim detector; data, licence and metrics in `docs/model_cards/hoop_ball_retrain.md` |
| OpenVINO ball export used by the API | **no** (generated, gitignored): `app/models/ball_detector/ball_openvino_model` | Regenerate with `python -m tools.export_ball_openvino` (dynamic shapes, imgsz 640, no NMS; refuses to overwrite). Verified on 2026-11-22: byte-identical to the export used before, which came from the same `ball.pt`. Missing or invalid export → PyTorch fallback. `ball.onnx` is unreferenced and ignored |
| `yolo26n.pt` | no (ignored) | downloaded automatically by Ultralytics on first run (internet required) |
| Ball frames (`data/ball_frames`, ~480) / ball dataset (`data/ball_dataset`) / hoop dataset | no (ignored) | local only |
| Training notebook | yes | `backend/colab/Bullseye_train_hoop_ball_yolo26s.ipynb` (rim and ball). The process used for the original ball and hoop models is not documented |
| Evaluation and test clips | no | Not distributed; `backend/eval/` holds only hashes, frame labels and reports |

## 21. Google Colab workflow

`backend/colab/Bullseye_train_hoop_ball_yolo26s.ipynb` trains two YOLO26s models, `rim` and `ball` (human ball labels only), on three CC BY 4.0 Roboflow datasets with a licence check and a frame-hash leak guard. The rim model from it is in use; the ball model did not pass the swap rule. Steps: [Ball model](#ball-model-not-included). Results: `docs/model_cards/hoop_ball_retrain.md`.

`backend/colab/Bullseye_YOLO26_AnyVideo_Free.ipynb` runs **YOLO26n person detection** (not training) on one uploaded video in free Colab, exports a schema-v2 JSON with SHA-256 and sample images as a ZIP. Import locally:

```powershell
python tools/import_yolo26.py data/videos/video3.mp4 "C:\path\Bullseye_YOLO26_video3_results.zip" --run --expected-shots 2
```

Since Phase 3 the API runs YOLO26n locally on CPU, so this person-detection notebook is optional.

## 22. Installation & environment

```powershell
git clone <this repository>
cd <repository folder>
git lfs install; git lfs pull          # rim model
cd backend
py -3.11 -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m tools.export_ball_openvino   # once, after adding your own ball.pt
cd ..\frontend
npm install
```

Python **3.11** is required (stated in `requirements.txt`). Without `ball.pt` the tests and the frontend work, but every analysis fails at the ball stage.

### Environment variables (`backend/.env`, gitignored)

| Variable | Purpose | Required? | Used in |
|---|---|---|---|
| `GEMINI_API_KEY` | Gemini style/order selection (and TTS in broken v4) | optional; local fallback if missing | `gemini_coaching_writer.py`, `coaching_explanation_voice_v4.py` |
| `BULLSEYE_LEASED_STATUS_TOKEN` | shared bearer token, ≥32 chars | only for unmounted status router | `leased_job_status.py` |
| `BULLSEYE_LEASED_STATUS_DB` | path to queue SQLite | only for unmounted status router | `leased_job_status.py` |
| `BULLSEYE_AUTH_DB` | accounts DB path (default `data/auth.sqlite3`) | optional | `api/accounts.py` |
| `BULLSEYE_LOGIN_LIMIT_DB`, `BULLSEYE_REGISTRATION_LIMIT_DB` | rate-limit DB paths | optional | `login_rate_limit.py`, `registration_rate_limit.py` |
| `BULLSEYE_SECURE_COOKIES` | `1` adds `Secure` to session cookies (needed behind HTTPS) | optional | `api/accounts.py` |
| `BULLSEYE_PARALLEL_DETECTION` | `1` runs ball and hoop detection in parallel threads | optional | `video.py` |
| `BULLSEYE_HOOP_IMGSZ` | hoop detector input size (default 960; int 320–1920, multiple of 32); recorded by `evaluate --run` | optional | `video.py`, `hoop_detector.py` |
| `BULLSEYE_CROP_VISUALIZATION`, `BULLSEYE_HYBRID_VISUALIZATION` | `1` enables ball recovery candidates (visualisation only) | optional | `video.py` |
| `BULLSEYE_PROFILE_POSE` | `1` prints pose timing breakdown | optional | `pose_analyzer.py` |
| `BULLSEYE_JOB_STATUS_TOKEN`, `BULLSEYE_LEASED_JOB_DB` | background status router | only for unmounted router | `background_job_status.py` |
| `BULLSEYE_MAX_VIDEO_SECONDS` | upload length limit (default 30; 1–600); uploads only, not eval runs | optional | `input_quality.py`, `video.py` |
| `BULLSEYE_JOBS_DB` | analysis job queue DB (default `data/analysis_jobs.sqlite3`) | optional | `video.py`, `analysis_jobs.py` |
| `BULLSEYE_DAILY_JOB_LIMIT`, `BULLSEYE_QUEUE_LIMIT` | jobs per user per 24 h (default 10), waiting jobs (default 5); 1–1000 | optional | `analysis_jobs.py` |
| `BULLSEYE_JOB_WORKER_AUTOSTART` | `1` starts the analysis worker at app startup (resumes queued jobs); otherwise on first use | optional (`1` in Docker) | `main.py` |
| `BULLSEYE_VOICE_ENABLED` | `0` disables voice generation; it is always off outside Windows (D7) | optional | `api/voice_playback.py` |

```env
GEMINI_API_KEY=<your-key>
```

## 23. Running the backend

Must be started **from `backend/`** (all paths are CWD-relative):

```powershell
cd backend
uvicorn app.main:app --reload
# second terminal:
cd frontend
npm run dev            # http://127.0.0.1:5173 (Vite default), proxies /video, /auth, /coach to :8000
# after analysis: http://127.0.0.1:8000/video/results/<job_id>/player (requires your session)
```

### Docker (deployment, provider-agnostic)

`compose.yaml` (repo root) runs two containers: `backend` (`backend/Dockerfile`: Python 3.11 slim, CPU-only torch, OpenVINO ball export and `yolo26n.pt` built into the image, one uvicorn worker, non-root) and `web` (`frontend/Dockerfile`: Vite build served by Caddy, which also terminates HTTPS and proxies only `/video/*`, `/auth/*`, `/coach/*`, `/api/*`; 64 KB body limit except `/video/analyze`). Data (uploads, results, SQLite) is the `bullseye-data` volume at `/app/backend/data`. The backend port is not published; it trusts `X-Forwarded-For` from Caddy only for that reason.

```bash
cp .env.example .env      # SITE_ADDRESS=localhost locally, the domain on the VM
docker compose up -d --build
```
Voice is disabled in the container (D7). Deployment steps and smoke test: `docs/DEPLOY.md`. If ports 80/443 are taken locally, set `HTTP_PORT`/`HTTPS_PORT` (e.g. 18080/18443) and open `https://localhost:18443` (Caddy's local CA: the browser warns once).

Offline/manual scripts (from `backend/`):
```powershell
python test_shooting_analysis_video.py data/videos/video8.mp4      # pipeline without API (no YOLO26 JSON → right-side crop fallback)
python -m app.analysis.browser_video --input data/analyzed/<job>/shooting_analysis.mp4
python -m app.coaching.player_feedback --analysis … --measured … --video … --output …
```

Frontend build: `npm run build` (output `frontend/dist/`, gitignored).

## 24. Testing

```powershell
cd backend
.venv\Scripts\python -m pytest tests -q        # use the venv: the global Python lacks cv2/argon2
cd ..\frontend
npm test                                       # node --test tests/*.test.mjs
```

Latest run (2026-12-31, on this export, without the ball model; Windows, Python 3.11.9): backend **2033 passed, 1 skipped**; frontend **101 passed**.

Coverage gaps: tests are synthetic; no real-video regression test, no accuracy benchmark, no CI. `BallAnalyzer` is tested with a mocked YOLO; runtime fallback rules have unit tests, and the real OpenVINO/PyTorch agreement was checked once by hand on `video8.mp4` (227/228 frames agree on detection, ≤2.3 px). Root `test_*.py` files are manual scripts, not tests (two still crash, B8).

## 25. Results & experimental history

Nothing below is reproducible from the repository; there are no saved results, logs or labelled ground truth in Git. The M1 harness (`tools/evaluate.py`) exists since `23439ff`, but no baseline has been run: no clips are labelled yet.

| Claim | Source | Status |
|---|---|---|
| Pose run: 791 frames, 664 detected (83.94 %), 29.97 FPS, left arm, set/release/follow 548/581/614 | owner's prior context | **Not verified** |
| Custom YOLOv8 ball detector: 175/228 frames | owner's prior context | **Not verified**; current `ball.pt` architecture unknown |
| ~480 ball frames for Roboflow | owner's prior context | consistent with `extract_ball_frames.py` (40/video); files not in Git |
| Shot-count regressions: `video3.mp4` = 2 shots, `video8.mp4` = 1 shot | `backend/README_PHASE2.md` | documented expectation; not re-run |
| Planned YOLO26s ball training (≈80 epochs, imgsz 960) | owner's prior context | **Not implemented / no evidence** |
| `player_feedback` tests "Ran 36 tests OK" | `README_PLAYER_FEEDBACK.md` | **confirmed** (36 passed in this audit) |

## 26. Git history & milestones

Development ran from October to December 2026 in a private repository. This public repository starts with a single export commit. Milestones: pose, ball and hoop tracking (October) · evidence-based coaching reports, voice and browser video (October) · accounts, React frontend and evaluation harness (November) · job queue, Docker, security review, rim model, tips and history, public deployment (December).

## 27. Known issues, limitations & technical debt

Full list with impact and fixes: [`docs/PROJECT_AUDIT.md`](docs/PROJECT_AUDIT.md). Highlights:

| ID | Priority | Issue |
|---|---|---|
| C1 | ~~Critical~~ | ~~4 imported modules missing from Git~~ **Resolved in `820192b`** |
| C3 | Critical | No ground-truth evaluation of shot detection, ball detection or angles; thresholds tuned on 2–3 clips |
| H1 | High | Synchronous request pipeline (auth, 250 MiB cap and login/registration limits added; no per-user upload limit) |
| H2 | High | Metric semantics: "set" = possession start, trajectory velocities included in-hand & interpolated points (**fixed in `78b41be`**), unused whole-video phase detector can fail jobs |
| H3 | High | MediaPipe legacy API (pin 0.10.21 required); single-person; hard-coded crop for `video3.mp4` |
| H4 | ~~High~~ | ~~hip angle never produced~~ **Resolved in `42cdc4f`** |
| H5 | High | Ball/hoop model provenance undocumented; weights only via LFS |
| H6 | ~~High~~ | ~~conflicting OpenCV packages, missing deps~~ **Resolved in `e4d99f3`** |
| H8 | ~~High~~ | ~~default ball model not loadable from a clone~~ **Resolved in `789c4e7`** |
| M13 | ~~Medium~~ | ~~Phase 30 enrichment can fail an analysis~~ **Resolved in `4cf41a0`** |
| L8 | Medium | **Set-point timing is less reliable when the shooting arm faces away from the camera** (the far, partly hidden arm). On video1 (owner-verified right hand, camera on the shooter's left) the declared-hand fix (F32) moved the set point 4–5 frames earlier and the set-frame error against labels rose from a median of 2.5 to 7.0 frames; set-point angles and set-based tips (F30) on such clips should be read with care. Film from the shooting-hand side where possible |
| L7 | ~~Low~~ | ~~coach voice defaults to Gemini TTS~~ **Resolved in `0731ed6`** |
| M1–M11 | Medium | debug prints (the frames 255–280 window in `shot_tracker.py:214` is **still present** on `origin/main`, despite B7), `_pose.mp4` side file (moved into the job folder, B6), ball/pose `time` off-by-one (**fixed in `057190e`**: all per-frame `time` is `(frame-1)/fps`), Windows-only TTS, CWD-relative paths, huge response payload, over-engineered coaching layer, duplicated helpers, deprecated/broken root scripts, synthetic-only tests, no CI |

Obsolete documentation: per-phase READMEs contain copy-from-Downloads install steps and `D:\` paths; treat them as history, not instructions.

## 28. Security considerations

Confirmed by code inspection (no penetration testing done):
- **Secrets** come from `.env` files, which are ignored. The Gemini key is sent in the `x-goog-api-key` header, never logged.
- **Uploads** require a session + CSRF token, are capped at 250 MiB and 30 s, and are queued: one analysis at a time, one active job per user, 10 per day, 5 waiting (`a3c6576`).
- **Result access** is enforced by the ownership guard (`result_access.py`). Data retention: none (files kept indefinitely).
- **Accounts:** argon2 hashing, SameSite=Lax cookies, CSRF bound to the session, SQLite-backed rate limits. The session cookie is `Secure` only with `BULLSEYE_SECURE_COOKIES=1` (set in `compose.yaml`).
- **Loopback check** on voice POST would be bypassed behind a same-host reverse proxy (client becomes 127.0.0.1). In Docker, Caddy is a separate container and voice is disabled on Linux.
- Upload validation is extension-only; files are decoded by OpenCV/FFmpeg (parser attack surface).
- Path traversal: not possible on mounted routes (UUID-typed params, server-built filenames).
- Error messages are generic; details go to server logs only.
- `browser_video` invokes FFmpeg with an argument list (no shell); `english_voice` runs PowerShell with `-ExecutionPolicy Bypass` on a repo script and a temp text file (no user text on the command line).

## 29. Independent technical assessment

Full review: [`docs/PROJECT_AUDIT.md` §6](docs/PROJECT_AUDIT.md#6-independent-engineering-review).

**Verdict: fundamentally promising, but feature development is ahead of foundational development.** The CV core works end-to-end and the evidence-first discipline is a real strength. But since Phase 3, almost all effort went into layers *on top of* measurements that have never been validated: 15 coaching modules that produce review questions, three voice pipelines, and job-queue infrastructure that is not wired in. Meanwhile the parts that decide whether Bullseye is useful—shot detection accuracy, ball detection on small/fast balls, correct set/release/follow-through timing, and metric semantics—are tuned on a handful of clips with no ground truth.

Retain: the API pipeline, ShotTracker design, evidence-first schema, browser video, ball-observation provenance, test discipline. Redesign: phase detection (per shot, ball+pose), metric definitions, ball tracking (temporal model), job execution (async). Freeze: coaching/voice layers until measurements are validated. Agents: not needed yet.

## 30. Roadmap summary

Full plan: [`docs/DEVELOPMENT_ROADMAP.md`](docs/DEVELOPMENT_ROADMAP.md).

| # | Milestone | Priority |
|---|---|---|
| M0 | Recover unpushed files (**done `820192b`**), fix requirements (**done `e4d99f3`**), fix H8 (**done `789c4e7`**), real-video check, merge phase-6 | Critical |
| M1 | Ground-truth evaluation set + regression harness | Critical |
| M2 | Fix metric semantics & per-shot phase detection | High |
| M3 | Ball detector retrain (YOLO26s @960) + temporal tracking | High |
| M4 | Pose: port to MediaPipe Tasks or evaluate YOLO26-pose / RTMPose | High |
| M5 | Make/miss classification (`EXPERIMENTAL` code present; validate on M1) | High |
| **MVP** | M0–M5 + async jobs (M6) + simple results page | — |
| M6 | Async jobs, auth tokens, upload limits (wire existing modules) | Medium |
| M7 | Actionable, threshold-based feedback with confidence | Medium |
| M8 | Player profiles & progress tracking (DB) | Medium |
| M9 | LLM coaching assistant over stored sessions | Long term |
| M10 | Performance & deployment | Long term |

## 31. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: cv2` / `argon2` when running tests | global Python used instead of the venv | `backend\.venv\Scripts\python -m pytest tests -q` |
| Log says "OpenVINO ball export … unusable; falling back to PyTorch" and ball detection is slow | export missing, or an old static export | move the old folder aside, then `python -m tools.export_ball_openvino` |
| 401/403/404 on `/video/analyze` or results | not logged in, missing CSRF token, or not the job owner (the guard answers 404 for jobs you do not own) | log in via the frontend; coaches attach jobs with `player_id` |
| `AttributeError: module 'mediapipe' has no attribute 'solutions'` | MediaPipe ≥0.10.30 | `pip install mediapipe==0.10.21` |
| `_pickle.UnpicklingError` / invalid load key `'v'` loading a `.pt` file | LFS pointer, not weights | `git lfs pull` |
| `FileNotFoundError` for `ball.pt`, or `Weights file not found` from the export | the ball model is not distributed | [train or add your own](#ball-model-not-included) |
| `FileNotFoundError data/videos` or weights not found | server not started from `backend/` | `cd backend` first |
| `browser_video_status: "unavailable"` | no FFmpeg | `pip install imageio-ffmpeg` |
| Voice POST 500 on Linux/macOS | Windows SAPI only | run on Windows or add a cross-platform TTS |
| Voice POST 409 | partial `voice_playback/` folder exists | inspect then delete that folder |
| `cv2` behaves oddly / missing functions | multiple OpenCV wheels installed | keep exactly one OpenCV package |
| 500 with "Not enough pose data" | <20 pose frames | player too small / off-screen; provide YOLO26 detections |
| Zero shots | ball/hoop not detected or thresholds | check console `RELEASE`/`FALL RESET` logs and rendered video |

## 32. References

- Ultralytics YOLO26 docs: https://docs.ultralytics.com/models/yolo26/
- MediaPipe Pose Landmarker (Tasks API): https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
- SeeMikeDunn and other coaching sources: see `backend/app/coaching/shooting_coaching_references.json` (each entry lists URL and verification level)
- Gemini API: https://ai.google.dev/
