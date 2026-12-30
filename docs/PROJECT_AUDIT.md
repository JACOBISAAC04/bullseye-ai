# Bullseye — Engineering Audit

> Written during private development. Commit hashes, branches and PR numbers refer to that private repository.

Snapshot: 2026-11-22 · branch `phase-6-player-feedback` @ `1da8dbe` · remote GitHub clone only (the owner's local tree was not visible).
Method: I read every Python module in `backend/app`, `backend/tools` and the root scripts, plus the per-phase READMEs, the Colab notebook, `requirements.txt`, the `.gitignore` files and the full Git history (19 commits, 6 branches, 4 PRs). I ran the test suite in a Linux sandbox (Python 3.13, no FastAPI or Ultralytics), scanned every branch for secrets, and checked the MediaPipe API compatibility. I did **not** run the full video pipeline or download model weights.

**Update 2026-11-22 (second pass, owner's local tree):** the local tree was far ahead of GitHub. It is now committed on `phase-6-player-feedback` (`820192b` … `e4d99f3`). Resolved items are marked inline with their commit; new findings are H8, M13 and L7 (all resolved: `789c4e7`, `4cf41a0`, `0731ed6`).

Priorities: **Critical** blocks reliable further development · **High** affects correctness or the ability to ship · **Medium** affects maintainability or performance · **Low** is polish.

---

## 1. Summary

| Priority | Count | Theme |
|---|---|---|
| Critical | 3 | Unpushed modules, unmerged branch, no ground-truth validation |
| High | 8 | Metric semantics, sync API, pose and ball model risks, dependency conflicts, ball model not loadable from a clone (H8) |
| Medium | 13 | Debug code, duplication, side files, platform lock-in, test gaps, coaching over-engineering |
| Low | 7 | Docs, naming, small inconsistencies |

---

## 2. Critical issues

### C1. Imported modules are missing from the repository
- **What:** four modules are imported but exist on no branch: `app.analysis.identity_bound_queue` (base class `IdentityBoundLeasedJobQueue`), `app.analysis.leased_job_worker` (`process_one_leased`), `app.coaching.coaching_explainer_v4` (`ShotSpecificCoachingExplainer`) and `app.coaching.gemini_tts` (`GeminiTTSClient`, `DEFAULT_TTS_MODEL`).
- **Where:** `analysis/single_attempt_queue.py:10`, `coaching/coaching_explanation_voice_v4.py:19-20`, `tests/test_single_attempt_queue.py:6,9`, `tests/test_shot_specific_coaching_v4.py:12`. They break transitively: `atomic_job_submission.py`, `api/leased_job_status.py` and `api/coach_voice_browser.py`.
- **Why it matters:** about 1,100 lines of committed code cannot be imported, and 4 test files fail at collection. That makes `pytest tests` fail as a whole. It also strongly suggests the owner's local tree is ahead of GitHub (see also the "PHASE 35F" `.gitignore` rules mentioning a frontend and auth databases).
- **Impact:** a fresh clone, including any future AI session, cannot reproduce the latest state. Work may be lost if the laptop fails.
- **Fix:** the owner checks the local working copy for these files (`git status`, `git stash list`), commits them on `phase-6-player-feedback` and pushes. If they are gone, decide: re-implement them from the tests, or delete the dependent modules and tests in one commit.
- **Priority:** Critical.
- **Status: RESOLVED in `820192b`.** The files existed locally, uncommitted. Not yet pushed.

### C2. Latest work is unmerged and has no PR
- **What:** `phase-6-player-feedback` has 8 commits and about 8,700 added lines ahead of `main`, with no pull request. PRs #1–#4 followed a clean branch-per-phase pattern; it stopped here.
- **Impact:** `main` lacks voice, H.264 and every Oct 23–25 module. Anyone cloning `main` gets an older product.
- **Fix:** after C1 and a green test run, open a PR, review it, and merge with `--ff` or a merge commit as before.
- **Priority:** Critical.
- **Status (2026-11-22): open.** The branch is now 14 commits ahead of `origin/main` (6 unpushed). Local `main` (`5abb03a`) is a pre-history-rewrite copy unrelated to `origin/main`; the PR must target `origin/main`.

### C3. No ground-truth evaluation of any measurement
- **What:** there are no labelled videos, no accuracy metrics and no regression harness. The only quantitative expectations are "video3 = 2 shots, video8 = 1 shot" (`README_PHASE2.md`). The ShotTracker thresholds were tuned while printing frames 255–280 of one clip. The pose fallback crop is hard-coded for `video3.mp4`. All 491 unit tests use synthetic data.
- **Why it matters:** every downstream layer (metrics, coaching, voice) depends on shot boundaries, release frames and ball positions whose error rates are unknown. Without numbers you cannot tell whether a model change (for example YOLO26) helps.
- **Fix:** see roadmap M1. Collect 20–30 clips covering different angles, distances and lighting, with left- and right-handed shooters. Label shot start, release and end frames, made/missed and per-frame ball boxes on a sample. Write `tools/evaluate.py` to report shot precision/recall, release-frame error (in frames), ball detection recall/precision at IoU 0.5, and per-stage timings.
- **Priority:** Critical.

---

## 3. High-priority issues

### H1. Synchronous, unauthenticated, unlimited analysis endpoint
- **Where:** `api/video.py::analyze_video`.
- **What:** the whole pipeline runs inside the HTTP request (in a threadpool). Person YOLO and ball YOLO both run on every frame on CPU. There is no upload size limit, no rate limit, no authentication, and no job status or polling.
- **Impact:** long videos risk client and proxy timeouts. Concurrent uploads exhaust CPU. The endpoint cannot be exposed beyond localhost.
- **Status (2026-11-22): partially resolved.** Uploads now require a session and CSRF token (`upload_boundary.py`, `efd46fb`), there is a 250 MiB cap (`video.py`, `42cdc4f`), and login and registration are rate-limited. Still synchronous, with no per-user upload rate limit or duration cap, and the queue modules are still unmounted.
- **Status (2026-12-02): resolved** in `701efbe` (30 s upload limit) and `a3c6576` (queued analysis, one worker, 1 active job per user, 10 per day, queue cap 5).
- **Fix:** wire the already-written pieces once C1 is resolved: `atomic_job_submission` + `single_attempt_queue` (job queue), `job_access_capabilities` (per-job token) and `safe_job_status` (status projection). Return `202 {job_id, access_token}`, then poll. Add `MAX_UPLOAD_BYTES` and a frame/duration cap.
- **Priority:** High (required before any deployment).

### H2. Metric definitions do not match their names
- **Where:** `analysis/shooting_metrics.py`, `analysis/shooting_phase_detector.py`.
- **What:**
  1. `_calculate_set_metrics(start_frame)` measures at the first possession frame, which is not the set point (the lowest ball or deepest knee bend before the upward motion).
  2. `_calculate_trajectory(shot["trajectory"])` includes possession points before release and interpolated points, so the initial, average and peak velocities mostly describe the ball in the player's hands. **Resolved in `78b41be`** (observed post-release points, adjacent frames only).
  3. Follow-through is measured at `end_frame`, the moment the ball is near the rim. That is a ball event, not a body event.
  4. `pixels_per_meter` assumes the rim box width equals the 18-inch inner diameter, which is a perspective-sensitive estimate.
  5. `ShootingPhaseDetector` finds one release for the whole video. Its output is unused, but it raises when there are fewer than 20 pose frames, which fails the entire job.
- **Impact:** the numbers on the video and in every coaching layer are systematically mislabelled.
- **Fix:** derive phases per shot from pose and ball together. Set point = local minimum of ball y (or maximum knee flexion) in [start, release]. Release = the existing tracker release, refined by the wrist–ball separation curve. Follow-through = elbow-extension peak within about 0.5 s after release (logic already exists in `follow_through_evidence.py`). Restrict trajectory metrics to observed points at or after release. Either remove `ShootingPhaseDetector` from the pipeline or make it non-fatal.
- **Priority:** High.

### H3. Pose estimation fragility
- **Where:** `analysis/pose_analyzer.py`.
- **What:** it uses the legacy `mp.solutions.pose` API, which no longer exists in MediaPipe 0.10.32 (verified), so the `==0.10.21` pin is load-bearing. Only one person is tracked, and MediaPipe chooses which one. The YOLO26 person box is used only after full-frame failure, and "highest confidence" is not "the shooter". The no-detections fallback crops a fixed right-side region written for `video3.mp4`. Landmarks are 2D, and there is no hand or finger data.
- **Impact:** an upgrade silently breaks the app. Footage with several players, or a shooter on the left, gives wrong or missing poses.
- **Fix:** short term, keep the pin, delete the hard-coded crop (fail clearly instead), and choose the shooter as the person box closest to the ball during possession. Medium term, port to the MediaPipe Tasks `PoseLandmarker` or move to YOLO26-pose (see §6.3).
- **Priority:** High.

### H4. Hip angle is never available to the evidence adapter
- **Where:** `analysis/single_video_evidence_adapter.py` reads `f"{arm}_hip_angle"`. `PoseAnalyzer` only writes elbow and knee angles. The tests inject `right_hip_angle` synthetically.
- **Impact:** once wired, `hip_angle_setup/release` will always be `not_assessed`, and the tests will hide it.
- **Fix:** compute the hip angle in `PoseAnalyzer` (shoulder–hip–knee), or compute it in the adapter from landmarks, and add a test using real `PoseAnalyzer`-shaped frames.
- **Priority:** High (cheap to fix).
- **Status: RESOLVED in `42cdc4f`.** `PoseAnalyzer` stores `{side}_hip_angle` via `visible_joint_angles.visible_angle` (`None` below 0.5 visibility). (Branch `angle-unify`, 2026-12-21: replaced by `joint_angles` — pixel-space, knee gated too — and `visible_joint_angles.py` deleted.)

### H5. Model provenance is undocumented
- **What:** `ball.pt` and `best.pt` are 22.5 MB LFS objects. There is no training script, dataset YAML, class list, metrics, `args.yaml` or notebook in Git. The datasets are gitignored and live locally. The historical "175/228 frames" result cannot be reproduced.
- **Impact:** you cannot retrain, compare or trust these models. Losing the local disk loses the training data.
- **Fix:** add `models/<name>/MODEL_CARD.md` covering architecture, training date, dataset size and split, epochs, imgsz, mAP50/mAP50-95 and the Ultralytics version. Store datasets in Roboflow or Drive with a pointer and dataset version in the repo. Commit the training notebook.
- **Priority:** High.

### H6. Dependency manifest is inconsistent
- **Where:** `backend/requirements.txt`.
- **What:** it lists `opencv-python==5.0.0.93`, `opencv-python-headless==5.0.0.93` and `opencv-contrib-python==4.11.0.86` together. These packages overwrite the same `cv2` module, and the last one installed wins. `imageio-ffmpeg` (needed by `browser_video`) and `pytest` are missing. Several unused packages are included (`roboflow`, `polars`). The Python version is not stated.
- **Fix:** split into `requirements.txt` (runtime, one OpenCV, normally `opencv-python`), `requirements-dev.txt` (pytest) and an optional `requirements-training.txt` (roboflow). Add `imageio-ffmpeg`. State the Python version.
- **Priority:** High.
- **Status: RESOLVED in `e4d99f3`.** Only `opencv-contrib-python 4.11.0.86` remains (MediaPipe 0.10.21 depends on it), numpy is pinned to 1.26.4 (MediaPipe needs < 2), `argon2-cffi`, `imageio-ffmpeg` and `pytest` are added, and Python 3.11 is stated. The dev/training split was not done. `openvino` is still missing; see H8.

### H7. No make/miss outcome
- **What:** `shot_outcome` is always `"unknown"`, by design.
- **Impact:** a shooting coach that cannot count makes cannot track shooting percentage, which is the most basic progress metric, and cannot relate mechanics to results.
- **Fix:** roadmap M5. Use ball-below-rim plus horizontal containment within the rim box after an observed near-rim point, with scene-aware rim tracking. Evaluate it on M1 labels.
- **Priority:** High (product value).
- **Status (2026-11-22): partially implemented, `EXPERIMENTAL` (`5e87da3`).** `shot_outcome_detector.py` computes rim-crossing and post-crossing evidence but returns only `unknown`; `verified_shot_statistics` counts made/missed only from human-verified labels. Not measured.

### H8. The default ball-detector model cannot be loaded from a clone
- **Where:** `api/video.py:548` always uses `BallAnalyzer(runtime="openvino_gpu")`; `analysis/ball_analyzer.py` maps that to `.bullseye_cloud_benchmark/phase29_dynamic_candidate/ball_openvino_model` on device `intel:gpu`.
- **What:** that folder is gitignored (and should stay so), and `openvino` is not in `requirements.txt`. The LFS-tracked `ball.pt` is not used by the API. Untracked copies `app/models/ball_detector/ball.onnx` and `ball_openvino_model/` exist locally but nothing references them.
- **Impact:** `POST /video/analyze` fails at ball detection on a fresh clone and on machines without an Intel GPU. The model actually in production is not versioned.
- **Fix (planned, separate batch):** load the OpenVINO export from `app/models/ball_detector/` (LFS), add `openvino` to requirements, fall back to `intel:cpu` and then `ball.pt`, and document how to regenerate the exports from `ball.pt`. Confirm whether the phase29 candidate is the same model as `ball.pt`.
- **Priority:** High.
- **Status: RESOLVED in `789c4e7`.** The production export was generated from `ball.pt` (byte-identical regeneration verified), so the PyTorch fallback runs the same weights; on `video8.mp4` it agrees on 227/228 frames (≤2.3 px).

---

## 4. Medium-priority issues

| ID | Issue | Where | Fix |
|---|---|---|---|
| M1 | Debug output on every run, including a hard-coded frame 255–280 window (**window still present at `shot_tracker.py:214`**; `42cdc4f` did not remove it; other prints remain), `RELEASE`/`FALL` prints and timing prints | `shot_tracker.py`, `shooting_metrics.py`, `video.py`, `hoop_detector.py` | Use `logging` with DEBUG level; delete the frame window |
| M2 | `PoseAnalyzer` re-encodes a full skeleton video `data/analyzed/<job>_pose.mp4` on every request, outside the job folder, never cleaned up | `pose_analyzer.py` | Make it opt-in (`write_debug_video=False`) or move it into the job folder **Moved into the job folder in `77c87e3`** (still re-encoded on every run) |
| M3 | ~~Off-by-one `time`: pose uses `frame/fps`, ball uses `(frame-1)/fps`~~ **Resolved in `057190e`** | `pose_analyzer.py`, `ball_analyzer.py` | Use `(frame-1)/fps` everywhere; replay code already uses `frame_origin=1` |
| M4 | Voice synthesis is Windows-only (PowerShell `System.Speech`) | `english_voice.py` | Abstract a `TTSBackend`, keep SAPI, add a cross-platform engine before deploying |
| M5 | CWD-relative paths (`data/videos`, `app/models/...`, `yolo26n.pt`) | many | Define `BACKEND_DIR = Path(__file__).resolve().parents[n]` in one `config.py` |
| M6 | Response embeds every pose frame (`analysis.frames`) | `video.py` | Save `pose_frames.json` in the job folder and return a URL |
| M7 | The coaching layer is over-engineered for its output: about 15 modules and 6 intermediate reports produce non-prescriptive review questions. Three separate voice pipelines exist (`english_voice`, `concise_english_voice`, `gemini_coaching_writer`, plus the broken v4) | `app/coaching` | Freeze it. Once metrics are validated, consolidate into one feedback builder with an explicit rule table |
| M8 | Duplicated helpers: angle computation (pose_analyzer, shooting_metrics, renderer, temporal_form_analyzer); UUIDv4 and token validation (job_access_capabilities, atomic_job_submission, single_video_mechanics_schema, safe_job_status); two shooting-arm detectors | various | Add `app/common/geometry.py` and `app/common/ids.py` when next touching these files |
| M9 | Deprecated or broken files: `shot_detector.py`, `trajectory_renderer.py`, root `test_*.py` (two crash), `test_shots.py` duplicating arm logic | `backend/` | Move them to `backend/legacy/` or delete them (with owner approval) |
| M10 | Tests are synthetic only. The CV classes and the API route have zero tests. unittest and pytest styles are mixed. `test_player_evidence_explanations` imports a sibling test by bare name | `tests/` | Add contract tests for ShotTracker and ShootingMetrics with small JSON fixtures, plus a 3-second golden-video smoke test |
| M11 | No CI | — | GitHub Actions: install CPU deps, run pytest (skip model-dependent tests if weights are absent) |
| M13 | The "Phase 30" mechanics enrichment raises on shot-count or shot-number mismatch, so an optional enrichment can fail a completed analysis | `video.py` (Phase 30 block) | Catch, log and report `"unavailable"` like Phase 5. **Resolved in `4cf41a0`** |
| M12 | Performance: person YOLO and ball YOLO each run on every frame on CPU, and the video is decoded four or more times (person, pose, ball, hoop, render) | `video.py` | Decode once and share frames; run person detection every N frames with box tracking; batch ball inference; use GPU if available |

---

## 5. Low-priority issues

| ID | Issue | Fix |
|---|---|---|
| L1 | No root README before this audit; 16 per-phase READMEs with copy-from-Downloads steps and `D:\` paths | Keep them as history; README.md is now canonical |
| L2 | Gemini default model `gemini-3.5-flash-lite` not verified | Check against the Gemini models list; make it configurable via env |
| L3 | `voice_player.html` uses the legacy `/voice` endpoint, while the v4 router targets the same page | Decide on one voice path |
| L4 | `device="cpu"` hard-coded for YOLO26; ball imgsz 640 vs hoop 960 | Make both configurable |
| L5 | `ShootingMetrics` falls back to `arm="right"` silently | Treat a missing arm as an error |
| L6 | `.gitignore` duplicated across root and backend with overlapping rules | Consolidate |
| L7 | `POST /video/results/{id}/coach-voice` (now mounted) defaults to `use_gemini=true`, i.e. Gemini TTS, which conflicts with D7 (no paid TTS) | **Resolved in `0731ed6`**: default `false` in the API and the replay page |

---

## 6. Independent engineering review

### 6.1 Project direction
**Verdict: fundamentally promising, but feature development is ahead of foundational development.**

What is genuinely good:
- The core pipeline works end-to-end locally and is reasonably decomposed by CV task.
- ShotTracker is a sensible design: a possession/release/flight state machine scaled by ball size, with scene-cut resets and per-shot arm selection.
- The evidence-first discipline is rare and valuable. Raw and filtered ball snapshots are kept separate, interpolated points never count as evidence, unknowns stay unknown, files are published atomically, optional stages cannot fail a job, and inputs are validated strictly. Keep all of this.
- Test discipline on the pure-Python layers is good (491 tests).
- Phase branches and PRs were clean through Phase 5.

What went wrong:
- After Phase 3, effort shifted to layers above the measurements: 6 Phase 5 report types, 3–4 voice pipelines, and a job-queue system. None of these makes a measurement more accurate.
- The coaching output is, by design, questions rather than advice. That is honest, but a player cannot act on it, so the product currently has no coaching value beyond the annotated video.
- The project lacks the one thing that turns this into an engineering project: an evaluation set.
- Generating code in another chat and copying it in, phase by phase, produced well-tested modules that were never integrated (C1, F16–F18) and much near-duplicate code.

### 6.2 Model selection (detection)

| Option | Small, fast ball | Speed | GPU need | Integration effort | Comment |
|---|---|---|---|---|---|
| Current custom `ball.pt` (architecture unknown) | unknown, never measured | OK | CPU works | none | Measure it first (M1) |
| **YOLO26s fine-tuned, imgsz 960** (proposed) | Ultralytics says YOLO26 adds small-object-aware label assignment (STAL) and ProgLoss; higher imgsz helps small balls | slower than n at 960 on CPU, fine on GPU | train on Colab T4; CPU inference is viable but slow | **trivial**: same Ultralytics API and output shape | **Reasonable choice.** It is justified only if it beats the current model on M1 data |
| YOLO11s / YOLOv8s at the same settings | good, mature | similar | similar | trivial | Use as a baseline in the same training run; do not assume YOLO26 wins |
| RT-DETR / RF-DETR | strong accuracy, weaker on tiny objects unless high-res | slower | GPU recommended | moderate | Not worth it yet |
| Tiled/SAHI inference on YOLO | best recall for tiny balls | 2–6× slower | — | small | Use only for far-camera footage |

The detector matters less than three things: **your own labelled footage** (several hundred to a few thousand frames from the camera positions users will actually use, including blur and hand occlusion), **temporal tracking**, and **image size**. Keep `max_det` > 1 at the detector and choose the ball with tracking, rather than discarding candidates before the tracker sees them.

### 6.3 Pose estimation

| Option | Keypoints | Quality on fast arm motion | Multi-person | Speed / deployment | Fit |
|---|---|---|---|---|---|
| MediaPipe Pose (current, legacy API) | 33, including hand and foot points | good for a single large subject; struggles with small or occluded subjects | no | very fast CPU, mobile-ready | keep short term; port to the Tasks API |
| **YOLO26-pose** (n/s/m/l/x available) | 17 COCO (no hand or foot detail) | good; one model handles detection and pose together, which solves shooter selection | yes | fast on GPU, OK on CPU at n/s | strong candidate; loses the hand landmarks you do not use today anyway |
| RTMPose / RTMW (MMPose) | 17 to 133 (whole body including hands) | best wrist/hand accuracy among practical options | yes (with a detector) | heavier integration (mmcv), GPU preferred | consider only if finger and wrist mechanics become a goal |
| Custom pose training | — | — | — | — | **not justified**; there is no labelled data and the gain is unclear |

Recommendation: evaluate MediaPipe vs YOLO26-pose on M1 clips by measuring keypoint visibility at release frames and release-frame agreement. Pick by evidence. Whichever you pick, add **temporal smoothing** (One-Euro filter) before computing angles; frame-to-frame jitter currently goes straight into the angle numbers.

### 6.4 Ball detection and tracking
The most reliable approach for a small, fast ball:
1. A detector at imgsz ≥ 960 trained on your footage, keeping the top 3–5 candidates per frame.
2. A **constant-acceleration Kalman filter** (gravity is known in flight) or ByteTrack-style association that chooses the candidate consistent with motion. This replaces `remove_ball_outliers`, whose "first accepted detection is the anchor" rule can lock onto a false positive.
3. **Missing-frame recovery** from the motion model during flight (a parabola in image space under a static camera), not linear interpolation. `observed_ball_arc.py` already fits the quadratic; use it.
4. Mark predicted points with a confidence score that decays with gap length.
5. Use the possession state, with the ball near a wrist, to suppress candidates far from the shooter.

### 6.5 Shooting analysis: what is missing to be useful
Already present (once H2 is fixed): elbow, knee and hip angles at set and release, arm extension, torso lean, balance offset, release height.
Add, in order of coaching value:
1. **Release time**: set → release duration in ms. This is the quickest quick-release metric.
2. **Knee-bend depth and timing**: minimum knee angle and its lead over the release.
3. **Shot arc and entry angle**: 2D, using the quadratic fit. With a side-on camera this is meaningful; flag non-side-on views.
4. **Make/miss** (H7), which unlocks shooting percentage and links mechanics to outcomes.
5. **Consistency across shots**: standard deviation of release elbow angle, release height and release time. Repeatability is what coaches care about most, and it needs no "ideal angle" claim, which fits the evidence-first stance.
6. **Elbow alignment** (elbow under the ball) and **shoulder squareness**: these need a front-facing camera. Detect the camera view and only report metrics valid for that view.
7. **Jump height and landing drift** (hip-center trajectory normalised by torso length).

### 6.6 Agentic AI coaching: is it necessary?
**Not now.** Agents add value when there are several tools to choose between, long-horizon state, and ambiguous goals. Bullseye has one deterministic pipeline and no stored player history. Recommended evolution:
1. **Deterministic core** (today): measurements with confidence.
2. **Rules layer**: an explicit table of "if metric X is outside the player's own baseline, or a coach-sourced range, then cue Y", each rule source-linked. This gives actionable feedback and stays auditable.
3. **Persistence**: player, session, shot and metric tables (SQLite, then Postgres) to enable progress tracking.
4. **One LLM step**: turn the structured findings and history into natural language. The existing `coaching_script_validator` pattern (LLM picks from approved facts) is the right safety model; keep it.
5. **Only then, if needed, a small tool-using assistant** that can query history ("how has my release time changed this month?") and propose a weekly drill plan from a curated drill library.

Of the suggested agents, a *performance tracking* and *progress evaluation* capability is worth building, but as **queries plus one LLM explanation, not as separate agents**. "Shooting analysis agent" and "technique correction agent" should stay deterministic code.

### 6.7 Overall verdict

| Question | Answer |
|---|---|
| Technically good | pipeline structure, ShotTracker, evidence/provenance discipline, atomic outputs, input validation, test habit |
| Poorly designed | metric and phase semantics, ball tracking without a motion model, 400-line orchestration function, synchronous API, coaching-layer sprawl, Windows-only TTS |
| Missing | evaluation set, make/miss, persistence and progress, frontend, CI, model cards |
| Retain | `video.py` pipeline order and contracts, ShotTracker, ball_observation_store, browser_video, single_video schema, script-validator pattern, the evidence-first contract (as default) |
| Redesign | phase detection, trajectory metrics, ball tracking, job execution, coaching output (towards actionable rules) |
| Next | M0 (recover and merge), M1 (evaluation set), M2 (metric fixes) |

---

## 7. Security audit

| Finding | Type | Severity | Recommendation |
|---|---|---|---|
| Unauthenticated, unlimited upload to an expensive endpoint | confirmed design gap | High if exposed; Low locally | Size and duration caps, auth, rate limits, async queue (H1). **Partially resolved:** session + CSRF required and 250 MiB cap (`efd46fb`, `42cdc4f`); no per-user upload rate limit |
| Results accessible to anyone with the job UUID (player videos are personal data) | confirmed | Medium | Wire `job_access_capabilities` (bearer token per job); add a retention/cleanup policy. **Resolved for mounted result routes** by the ownership guard `result_access.py` (`efd46fb`); retention policy still missing |
| New local auth (argon2, sessions, CSRF, SQLite rate limits) has not been independently reviewed; the session cookie is `Secure` only when `BULLSEYE_SECURE_COOKIES=1` | new (2026-11-22) | High before any deployment | Security review required before non-local deployment (D6). Reviewed before the first deployment. |
| Loopback-only voice POST can be bypassed behind a same-host reverse proxy | potential | Medium (future) | Replace the IP check with real auth before any proxying |
| Extension-only upload validation; OpenCV/FFmpeg parse untrusted media | potential | Low–Medium | Probe container/codec before processing; run workers with least privilege |
| Committed secrets | **none found** (all branches scanned) | — | Keep `.env` ignored |
| Gemini key handling | header only, never logged | OK | — |
| Path traversal | not possible on mounted routes | OK | Keep UUID-typed params |
| Error leakage | generic client messages | OK | — |
| Subprocess use (FFmpeg, PowerShell) | argument lists, no shell, static script | OK | — |
| Dependency vulnerabilities | **not scanned** (no network in the audit sandbox) | unknown | Run `pip-audit` locally |

---

## 8. Frontend/backend integration gaps
- **Frontend (`frontend/`, committed in `b273a86`):** uses `/auth/*`, `/coach/players*`, `POST /video/analyze` and `/video/progress/{id}` through the Vite proxy, plus three result routes: `/metrics`, `/browser-video` and the per-shot `comparison-video`. The other result endpoints (coaching, measured coaching, shot evidence, review, player summary, statistics, voice) have no UI in the Vite app.
- **Backend features with no UI:** `/metrics`, `/coaching`, `/ball-observations` and `/measured-coaching` (JSON only, via `/docs`). Only the voice/replay page has a UI, and it does not show metrics or coaching cards beyond narration text.
- **Backend code not exposed at all:** single-video evidence report, follow-through evidence, 2D arc, capabilities, queue, status router, coach-voice v4.
