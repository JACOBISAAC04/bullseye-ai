# CLAUDE.md — standing instructions for Bullseye

Read this file fully at the start of every session. It is short on purpose; the details live in `README.md` (technical reference) and `DEVELOPMENT_STATUS.md` (current state).

## 1. Project identity

- **Bullseye** analyses basketball shooting videos and gives evidence-limited feedback. Long-term goal: an adaptive AI shooting coach.
- **Today it is** a FastAPI backend (`backend/`) plus a Vite + React frontend (`frontend/`) with local SQLite accounts (player and coach roles), deployable with Docker. Shot outcome (`made | missed | unknown`) is `EXPERIMENTAL`.
- **This is a public export.** Hashes and branch names in the docs refer to a private development repository. The ball detector, evaluation clips and site artwork are not included (`README.md`). Never commit them here.

## 2. Before changing anything

1. Read `DEVELOPMENT_STATUS.md`; grep `README.md` for the section you need.
2. Use the project venv `backend/.venv` (Python 3.11).
3. Run `python -m pytest tests -q` from `backend/` and `npm test` from `frontend/`, before and after the change.

## 4. Architecture rules

- **Run everything from `backend/`.** Paths such as `data/videos` and `app/models/...` are relative to the current directory.
- **The pipeline order is fixed in `backend/app/api/video.py::run_full_analysis`:** orientation normalisation → input-quality gate (rejects unusable resolution/fps with HTTP 422; rim pre-check warns only) → YOLO26 person boxes → pose → phases → ball (raw → outlier-filtered → interpolated) → hoop + scene cuts → rim sanity filter → `ShotTracker` (+ optional shooter-pose recovery when zero shots) → side-swap filter on the pose frames (optional) → ball observations → metrics (+ optional 2D kinematic sequence) → render (+ `overlay_data.json`) → H.264 → Phase 4 → Phase 5 → Phase 30 mechanics enrichment (merged into `shooting_metrics.json`). Add new stages here. Do not create a second pipeline.
- **Data contracts must not change silently:**
  - Shot dict: `{shot_number, start_frame, release_frame, end_frame, arm, color, trajectory[{frame,x,y,interpolated,confidence}]}`.
  - Frame numbers are **1-based**. `rim_frames` and `scene_cuts` are **0-indexed** lists.
  - Pose landmarks are pixels under keys like `right_wrist`. Angles are `{side}_elbow_angle`, `{side}_knee_angle` and `{side}_hip_angle` (since `42cdc4f`; `{side}_shoulder_angle` and `{side}_wrist_angle` since `video-v2`; hip and other angles are `None` when a landmark's visibility is below 0.5).
  - The rendered video's first `layout.main_frames` frames match the source 1:1; the 0.5× replays come after them. Never add frames before or inside the main part.
  - `remove_ball_outliers` mutates its input. Deep-copy before calling it, as `video.py` does.
- **Interpolated ball points must never be used as evidence.** Evidence modules use only detector-observed points (`ball_observation_store`).
- **Optional enrichments must not fail a completed analysis.** This covers browser video, Phase 5 and voice: catch the error, log it and report `"unavailable"`.
- **One heavy job at a time:** analyses, 9:16 exports and coach comparison videos run only on the single `AnalysisWorker` (`analysis_jobs.py`). Never render in a request handler.
- **Never overwrite generated outputs.** Voice and browser-video code publish atomically and refuse to overwrite. Keep it that way.
- **The evidence-first contract is enforced in code:** `intended_form_match: "not_assessed"`, `official_endorsement: false`, `corrections_generated: 0` (today). Shot outcome is `EXPERIMENTAL` (D3): the detector returns only `"unknown"` today, and made/missed totals come only from human-verified labels. The detector may emit `made`/`missed` only under the D3 threshold below. Prescriptive tips (and `corrections_generated > 0`) are allowed only under the D4 gates below. Do not relax the contract in any other way.
- **Coaching modules read saved JSON and never re-run detectors.** Each one keeps a `main()` CLI. Preserve both properties.
- **Model weights** live in `backend/app/models/<name>/` and are tracked by Git LFS (only `rim_yolo26s.pt` is distributed). `yolo*.pt` downloads are gitignored. Generated exports are not tracked: the default ball runtime loads `app/models/ball_detector/ball_openvino_model`, built from `ball.pt` with `python -m tools.export_ball_openvino`, and falls back to PyTorch `ball.pt` when it is missing. Never load models from `.bullseye_cloud_benchmark/` or other ignored experiment folders.
- **Authentication:** routes under `/video/results/...` and `POST /video/analyze` are guarded by `result_access.py` and `upload_boundary.py`. New result routes must stay behind the ownership guard. Auth code (`accounts.py`, `auth_storage.py`, rate limits, guards) needs a **security review before any non-local deployment**.

## 5. Conventions (observed in the code)

- Python with `snake_case` modules and `PascalCase` classes such as `XxxAnalyzer`, `XxxBuilder` and `XxxPipeline`. Newer modules use `from __future__ import annotations` and type hints.
- Validate inputs strictly at module boundaries. Use `type(x) is int`, require finite floats, reject duplicates, and raise `ValueError` with a short message. Copy the helpers already in the module instead of adding new libraries.
- API errors return generic messages; details go to `logger.exception`. Path parameters are typed `UUID`.
- JSON outputs include `schema_version` and an explicit `limitations` list.
- Tests live in `backend/tests/test_<module>.py`. Both unittest and pytest styles exist; pytest runs both. Every new module needs a test file. Synthetic fixtures are fine, but changes to CV stages also need a real-video check (section 6).
- **Proposed convention (not yet followed):** use `logging` instead of `print` in new code.

## 6. Critical development rules

1. Inspect existing functionality before implementing anything new. Search for an existing helper first; there is already duplication.
2. Do not rewrite working code without a stated reason and approval.
3. Preserve current behaviour. For CV changes, compare shot counts and rendered output on known clips before and after. The clips are not in Git.
4. Never claim a model is trained, evaluated or integrated without evidence: a file, metrics, and a test run.
5. Never invent performance numbers. Report "not measured" instead.
6. Keep completed, experimental and planned work clearly labelled, using the status labels in `README.md`.
7. Never hardcode secrets. `GEMINI_API_KEY` comes from `backend/.env`, which is gitignored.
8. Validate all user input: uploads, path parameters and query parameters.
9. Do not upgrade MediaPipe beyond 0.10.21 unless you also port `pose_analyzer.py` to the Tasks API, because `mp.solutions` is removed in newer versions.
10. Keep exactly one OpenCV distribution in the requirements.
11. Prefer reliable measurement over new AI features.
12. Never commit, push, merge, rebase or delete branches without explicit permission.
13. Do not create files that call or depend on modules that are not in the repository.

## 7. Documentation maintenance (mandatory)

Documentation is part of the work, not an optional extra.

- **README.md:** update the affected sections whenever modules, endpoints, outputs, configuration, models or data contracts change. Keep the status labels accurate.
- **DEVELOPMENT_STATUS.md:** update after every meaningful task. Cover what was completed, what is partial, bugs, the next tasks, the snapshot commit and branch, and the date.
- **CLAUDE.md:** update only when conventions, architectural constraints or project rules change.
- **docs/PROJECT_AUDIT.md and docs/DEVELOPMENT_ROADMAP.md:** mark issues and milestones as resolved, with the commit hash, instead of deleting them.
- Edit only the relevant sections. Do not regenerate whole documents for small changes.
- Per-phase `backend/README_*.md` files are historical. Do not add new ones; put the information in `README.md`.

## 8. Product decisions

See `DEVELOPMENT_STATUS.md` (D3–D7). Going beyond the D3 threshold or the D4 gates, replacing models, or changing thresholds, the database, the authentication model or the frontend framework needs the owner's approval.
