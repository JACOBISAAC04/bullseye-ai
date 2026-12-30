# Model card — hoop (rim) + ball retrain, YOLO26s (fix 3)

**Status: rim model in use; retrained ball model not in use.** `rim_yolo26s.pt` (YOLO26s, class `rim`, imgsz 960, conf 0.25, box reported as its top band h = 0.32 w) is the production rim detector and is included in this repository. The production ball detector `ball.pt` (YOLOv8s, class `ball`, imgsz 640) and the older hoop model `best.pt` are **not included**. The ball model retrained with the notebook (30/30 epochs) failed the swap rule below and is not included either.

**Published rim file:** `backend/app/models/hoop_detector/rim_yolo26s.pt`, 20,361,127 bytes, SHA-256 `f54b50226f8128594f66f92a1422b408b9f919839e6241875fa9ac053f31583b`. It is the evaluated checkpoint (`883138fe…`, 60 MB, mentioned below) with the optimizer, gradient-scaler and resume state and the training paths removed; every weight tensor is bit-identical. Licence: AGPL-3.0 (derived from Ultralytics `yolo26s.pt`).

## Candidates
Two separate models (owner, 2026-11-28: no 2-class model, no auto-labelling).

| Name | Classes | Train imgsz | Replaces |
|---|---|---|---|
| `rim` | `0 rim` | 960 | `hoop_detector/best.pt` |
| `ball` | `0 ball` | 640 | `ball_detector/ball.pt` |

Epoch budget cut to 30 per model on 2026-11-29 to fit the free Colab quota; rim resumes from its epoch-18 `last.pt` (the notebook rewrites the saved epoch target; tested locally on ultralytics 8.4.160). Training order (owner, 2026-11-29): ball first, then the rim's remaining 12 epochs.

Base weights: Ultralytics `yolo26s.pt`. Trained on free Colab with `backend/colab/Bullseye_train_hoop_ball_yolo26s.ipynb` (ultralytics 8.4.160, roboflow 1.5.1, seed 0).

## Training data and attribution
Licences are set by the Roboflow Universe uploaders; Roboflow does not verify image rights. The author checked all three pages on 2026-11-28 (CC BY 4.0, real footage, at least 1 version), and the notebook re-checks the licence through the API before download. No dataset image is included in this repository.

| Dataset | Creator (Roboflow workspace) | Version used | Licence | Changes made |
|---|---|---|---|---|
| [basketball](https://universe.roboflow.com/wen/basketball-80k5d) (`basketball-80k5d`) | wen | 1 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | `rim` boxes → rim model; `basketball` boxes → ball model (only images with ≥ 1 human ball box); images overlapping the evaluation clips removed |
| [Rim Detection](https://universe.roboflow.com/ball101/rim-detection) (`rim-detection`) | ball101 | latest on 2026-11-28 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | as above; `people` class dropped |
| [BasketBall](https://universe.roboflow.com/biplob004-hdmnz/basketball-ujdv3) (`basketball-ujdv3`) | biplob004 | latest on 2026-11-28 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | as above; `people` class dropped |

The creators do not endorse this project or the trained model.

Dropped: lantzmurray `basketball-a3fjw` (CC BY 4.0 but 0 versions, not downloadable; mostly drawings/toy hoops).


## Evaluation data is never training data
- Bullseye dev and test clips (`backend/eval/manifest.json`, including the owner's test08–test12) are **never** uploaded to Colab.
- Leak guard: `python -m tools.eval_frame_hashes --clips-dir path/to/clips` writes 64-bit dHashes of every 5th frame of every manifest clip in 8 orientations (25 clips, 29,504 hashes on 2026-11-28). The notebook drops every training image within Hamming distance 8 of any of them. Checked locally: test08 frames stretched to 640×640 and re-encoded as JPEG land at distance 0–1; random images at 16–18. The guard does not catch crops or heavy augmentation.

## Swap rule (owner, 2026-11-28)
Swap only if, on `tools.evaluate --run`, **test** rim detection and shot recall improve **and dev results do not regress**. Same output interfaces: `HoopDetector` returns `{x, y, w, h, conf}` per frame, `BallAnalyzer` the existing detection lists. Also check box geometry (the new `rim` box vs the old `hoop` box, which `ShotTracker` relies on) and CPU timing.

## Results
Epoch-18 rim checkpoint (`rim_e18\best.pt`, saved val mAP50 0.848 / mAP50-95 0.71), evaluated 2026-11-29 at `7a77d3d` via a scratch wrapper (production settings imgsz 960, conf 0.25; **no swap**). Test labels partly claude-draft → test numbers provisional.

| | Dev (17 shots) | Test (28 shots) |
|---|---|---|
| Current `best.pt` | 11 TP, 0 FP (P 1.00, R 0.65) | 8 TP, 2 FP (P 0.80, R 0.29) |
| rim_e18 | 11 TP, **1 FP** (P 0.92, R 0.65) | **10 TP**, 2 FP (P 0.83, **R 0.36**) |

- Test gain is test06_t (0 → 2 shots; rim on all 3057 frames, no frames dropped by the hips filter and no far-off rims, vs 0 rim frames before). Own clips test08–test12: rim frames 2–5× more (e.g. test10 67 → 269/427) but shots unchanged (7/14). test05 loses the rim completely (196 → 0 frames; 0 shots either way). test02_t still rejected (360p gate).
- Dev FP: player2 shot 5 detected with release 683 vs label 671 (tolerance 5) → counted as 1 FP + 1 miss; the old model found no player2 shots. Strictly a dev precision regression.
- **Box geometry differs:** the new `rim` box is 1.5–4.5× taller than the old `hoop` box (median) and its centre sits 0.3–1.7 old box heights lower; widths are similar (0.7–1.1×). The training labels likely cover rim + net, while `ShotTracker` was tuned on the old box centre. Must be resolved (e.g. use the box top or a top-band centre) before a swap.
- Hoop stage time on this machine: slower on most clips (e.g. video1 44 → 80 s, test11 29 → 51 s; pre-check ~3.5 → 6 s), faster on a few (player2, video5); timings here vary 2–4× between runs, so not a CPU benchmark.
- Swap rule: test recall improves, but dev has 1 more FP → **not met**. Checkpoint is mid-training (18/30).

### Rim-point experiment (2026-11-29, scratch only, no production change; owner-approved)
Same rim_e18 weights; the box returned by `HoopDetector._detect` was remapped in a scratch wrapper before smoothing, the sanity filter and `ShotTracker`. **top:** centre y moved to the box top (w, h unchanged). **top-centre:** h set to 0.32 × w (the old `hoop` box's median h/w on dev), centred on that top band.

| | Dev (17) | Test (28) |
|---|---|---|
| Current `best.pt` | 11 TP, 0 FP | 8 TP, 2 FP (R 0.29) |
| rim_e18, raw box | 11 TP, 1 FP | 10 TP, 2 FP (R 0.36) |
| rim_e18, top | 11 TP, 1 FP | 10 TP, 2 FP (R 0.36) |
| rim_e18, **top-centre** | **11 TP, 0 FP** | **10 TP, 2 FP (R 0.36)** |

- Top-centre removes the player2 dev FP (the late shot is no longer predicted). Every other clip has the same TP and FP as the raw box. Rim frame counts are unchanged.
- Geometry vs the old `hoop` box: top-centre has median dy/h −0.20…+0.20 and h ratio 0.5–1.4 (close). Top keeps the tall box (h ratio 1.5–4.5) with its centre 0.4–0.5 old heights higher.
- On these numbers top-centre meets the swap rule (test recall up, dev not regressed). This is **not a swap decision**: the checkpoint is 18/30, test labels are partly claude-draft, the remap would be a tracker/detector change that needs owner approval, and test03 and test05 still get no rim from the new model.

### Final evaluation (2026-12-05, `b74d362`, scratch wrapper, no production change)
Checkpoints: `ball_e30\best.pt` (30/30; Colab val P 0.982, R 0.970, mAP50 0.989, mAP50-95 0.896, read from the checkpoint) and `rim_e19\best.pt`. **`rim_e19/best.pt` is byte-identical to `rim_e18/best.pt`** (SHA-256 `883138fe…`, saved 2026-11-28, val mAP50 0.848): epoch 19 did not improve the best checkpoint, or the same file was copied. The rim results below are for that checkpoint.

Method: a scratch wrapper around `tools.evaluate --run` swapped the weights (new ball as an OpenVINO export with the production export settings, run on `intel:gpu` like production) and optionally remapped the rim box to the top-centre band (h = 0.32 w, same as the 29 Nov experiment). Reports: `backend/eval/results/swap_2026-12-05/<config>_<split>.json` (+ `.swap.json` with the config). Baselines: `eval/results/2026-12-02_183016_8a1a40f_ff33360c.json` (dev) and `…185535_8a1a40f_fe074873.json` (test); the code is the same apart from docs.

| Config | Dev (17 shots) | Test (28 shots) |
|---|---|---|
| Baseline (production ball + hoop) | 11 TP, 0 FP (P 1.00, R 0.65) | 8 TP, 2 FP (P 0.80, R 0.29) |
| (a) new ball + production hoop | 6 TP, 5 FP (P 0.55, R 0.35) | 14 TP, 3 FP (P 0.82, R 0.50) |
| (b) new ball + rim, raw box | 6 TP, 4 FP (P 0.60, R 0.35) | 20 TP, 6 FP (P 0.77, R 0.71) |
| (b) new ball + rim, top-centre | 6 TP, 5 FP (P 0.55, R 0.35) | 20 TP, 3 FP (P 0.87, R 0.71) |
| **(c) production ball + rim, top-centre** | **11 TP, 0 FP (P 1.00, R 0.65); release errors identical** | **10 TP, 2 FP (P 0.83, R 0.36)** |

- **Swap rule:** (a) and both (b) variants fail (dev drops 11 → 6 TP, 0 → 4–5 FP). **(c) meets it:** dev identical clip by clip; test +2 TP (test06_t 0 → 2), FP unchanged. It reproduces the 29 Nov result at the current code.
- **Why the new ball model fails on dev:** it does not detect small balls. video3 (768×432, ball 11–17 px): ball frames 466 → 5; the ball gets no box even at conf 0.01, while the old model scores 0.6–0.8. video2 632 → 107 frames. On video8 it also fires on a static 11 px object at (548, 181) in most frames, including after the release, so the trajectory jumps there (rejected outliers 4 → 35, shot lost). On the owner/outdoor test clips, where the ball is larger, it finds 1.5–2.3× more ball frames than the old model (e.g. test12 137 → 309, test06_t 607 → 1330). Likely cause: the training images have mostly large, close balls and no negative images (see Limitations).
- **Per-clip test gains with the new ball** (b, top-centre): test06_t 0 → 7/7, test09 0 → 2/2, test10 1 → 2/3, test11 1 → 2/3, test12 2 → 3/3. These are the target footage, but on draft labels (provisional).
- **CPU timing** (interleaved benchmark, 60 frames of video3 and test08, 3 runs, medians, this laptop): rim 188 / 184 ms per frame vs hoop 216 / 211 (PyTorch, 4 threads, imgsz 960): **~13 % faster**. New ball 80 / 76 vs 94 / 86 ms (OpenVINO CPU). The 29 Nov note "rim slower" came from whole-run timings, which vary up to 2× between runs here (stages that did not change also halved between 2 Dec and today); not a droplet measurement.
- Caveats: test labels are partly claude-draft; the test gain for (c) is one clip (test06_t, 2 shots); test03 and test05 still get no rim (as on 29 Nov); the top-centre remap is a detector-output change that needs owner approval and its own unit tests.

### Integration (2026-12-05, owner-approved config c)
- `5b370d0` evaluation evidence; `1ef2461` LFS commit of the weight: `app/models/hoop_detector/rim_yolo26s.pt`, SHA-256 `883138fe…0f9bc` (exact evaluated bytes, not stripped: includes optimizer state, hence 60 MB); `112bd23` `HoopDetector` default weights + top-band box (mode chosen from the model's class name: `rim` → top band, `hoop` → full box, others rejected). 25 new unit tests.
- Re-run with the production code (no wrapper) at `112bd23`: dev `eval/results/2026-12-05_081715_112bd23_e9c4881f.json`, test `…084013_112bd23_90586c41.json`. **Identical to the config-c wrapper on every clip and in all totals:** dev 11 TP, 0 FP (P 1.00, R 0.65; same as the 2 Dec baseline); test 10 TP, 2 FP (P 0.83, R 0.36; baseline 8 TP, 2 FP). **video3: 2 shots, releases 108 and 396; video8: 1 shot, release 107** (same as before). The test report is flagged dirty only because a docs file was edited during the run.
- Docker image rebuilt locally: the container loads the rim model in `top_band` mode.
- Not measured: timing on the droplet; hoop stage time in full runs (too noisy here; see the CPU benchmark above).
- After the deadline: finish or retrain the rim (only 19/30 epochs), retrain the ball model with small/distant balls and negative images (fix 5), revisit hoop imgsz 1280.

## Limitations
- Public datasets are mostly broadcast/indoor; the owner's outdoor, rim-against-sky, low-angle footage may stay under-represented.
- Three small sources (wen 1,050 images; ball101 ~1,284 and biplob004 ~2,543 per search snippets, not verified); the ball model sees only images with a human ball label (no background images), so it may give more false positives than a set with negatives.
- Test labels are partly claude-draft until the owner verifies them; a swap decision on provisional labels is provisional.
