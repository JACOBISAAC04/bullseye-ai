# Bullseye — Development Status (public version)

Updated 2027-01-01. This is a short version of a longer private development log. Commit hashes elsewhere in the docs refer to the private repository.

## Working
- Upload → person boxes → pose → ball → rim → shot segmentation → metrics → annotated H.264 video → coaching reports → tips, run by one queued worker with per-user limits.
- Output video with a chart panel, one caption per phase, a shooter-only skeleton and 0.5× replays of each release; 9:16 export on request.
- 9:16 exports and coach comparison videos wait in the same queue as analyses, so only one heavy job runs at a time. The results page shows the queue position of an export; no screen uses the comparison video yet.
- Player and coach accounts, ownership guard on every result route, per-user history.
- React frontend with the "Arena Night" design (2027-01-01; `README.md` F21); Made/Missed buttons only for accounts in `BULLSEYE_OUTCOME_LABELLERS`; Docker Compose deployment behind Caddy with HTTPS (live demo in `README.md`).
- Evaluation harness: clip manifest, labelling tool, saved reports in `backend/eval/results/`.

## Experimental
- **Shot outcome (made/missed):** the detector returns `unknown`; no validated accuracy.
- **Evidence-gated tips:** shown only when the gates below pass.
- **Kinematic sequence:** 2D joint speeds around release. An order is given only from 60 fps, and no 60 fps clip has been tested yet. The wrist is shown but not used.
- **Side-swap filter:** hides joints that jump to the other arm or leg for a few frames. Thresholds were set on four clips, not validated.
- **Shot detection:** test-set recall 0.36 (10 of 28 shots), precision 0.83. Provisional: most test labels are unverified drafts.

## Not included in this repository
Ball detector weights, the older hoop model, evaluation clips and datasets. See `README.md`.

## Test-set failure diagnosis (2026-11-28, summary)
Missed shots came mainly from rims that were not found (backlit, very small, low resolution or out of frame), from balls that were detected in too few frames, and from false rims such as ground shadows. This led to the filming guide, the input-quality checks, the rim sanity filter and the retrained rim model.

## Product decisions
- **D3:** the detector may emit made/missed only after at least 80 % balanced accuracy and 60 % coverage on rim-visible test shots with verified labels.
- **D4:** a tip needs an observed (never interpolated) metric, at least 3 valid shots, a deviation of more than 5° from the player's own median, a stated confidence and suggestion wording. No universal ideal angles.
- **D5:** MediaPipe 0.10.21 stays until YOLO26-pose or a MediaPipe Tasks port is evaluated.
- **D6:** the MVP is a deployed website; the authentication security review passed on 2026-12-04.
- **D7:** voice is optional and Windows-only; it is disabled on Linux.

## Next
1. Verify the draft test labels.
2. Retrain the ball detector with small and distant balls and negative images, using only redistributable data.
3. Validate made/missed against D3.
4. Port or replace the pose model.
