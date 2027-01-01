# Third-party notices

Bullseye's own code is licensed under the GNU Affero General Public License v3.0 (`LICENSE`). It uses the components below. Except for the rim model and the fonts, none of them is copied into this repository; they are installed or downloaded separately under their own licences.

## Ultralytics YOLO (AGPL-3.0)
- `ultralytics` 8.4.160, `ultralytics-thop` 2.1.6, `ultralytics-platform` 0.1.57 — © Ultralytics, AGPL-3.0 — <https://github.com/ultralytics/ultralytics>, <https://ultralytics.com/license>
- Pretrained weights `yolo26n.pt` (person detection, downloaded on first run) and `yolo26s.pt` (training base) — AGPL-3.0.
- `backend/app/models/hoop_detector/rim_yolo26s.pt` (**included**) is a modified version of `yolo26s.pt`, fine-tuned for this project in November 2026 and distributed under AGPL-3.0. Training notebook: `backend/colab/Bullseye_train_hoop_ball_yolo26s.ipynb`.

## Training datasets (CC BY 4.0)
The included rim model was trained on these Roboflow Universe datasets. No dataset image is included here. Licence text: <https://creativecommons.org/licenses/by/4.0/>.

| Title | Creator (Roboflow workspace) | Source | Version | Licence |
|---|---|---|---|---|
| basketball | wen | <https://universe.roboflow.com/wen/basketball-80k5d> | 1 | CC BY 4.0 |
| Rim Detection | ball101 | <https://universe.roboflow.com/ball101/rim-detection> | latest on 2026-11-28 | CC BY 4.0 |
| BasketBall | biplob004 | <https://universe.roboflow.com/biplob004-hdmnz/basketball-ujdv3> | latest on 2026-11-28 | CC BY 4.0 |

**Changes made:** only the `rim` boxes were used for the rim model, other classes were dropped, polygons were converted to boxes, the datasets were merged and re-split, and images similar to the evaluation clips were removed. The creators do not endorse this project. Licences are as stated by the uploaders; Roboflow does not verify image rights.

## MediaPipe (Apache-2.0)
`mediapipe` 0.10.21, including its bundled pose and hand models — © The MediaPipe Authors / Google LLC — <https://github.com/google-ai-edge/mediapipe>

## Fonts (SIL Open Font License 1.1)
**Included** in `frontend/src/fonts/` as unmodified WOFF2 subsets and served by the site itself; each licence text is next to the font files:
- Anton — © 2020 The Anton Project Authors — <https://github.com/googlefonts/AntonFont> — `Anton-LICENSE.txt`
- Inter — © 2020 The Inter Project Authors — <https://github.com/rsms/inter> — `Inter-LICENSE.txt`
- JetBrains Mono — © 2020 The JetBrains Mono Project Authors — <https://github.com/JetBrains/JetBrainsMono> — `JetBrainsMono-LICENSE.txt`

Licence text: <https://openfontlicense.org>

## Frontend
- React, React DOM, Scheduler (MIT, © Meta Platforms, Inc. and affiliates), Vite (MIT). The full list is in `frontend/package-lock.json`.

## Deployment images
- Caddy (Apache-2.0), Node.js (MIT and others), Python (PSF-2.0), Debian and Alpine packages (various).

## Python packages
As declared in each package's metadata for the versions pinned in `backend/requirements.txt`.

| Licence | Packages |
|---|---|
| AGPL-3.0 | ultralytics-platform, ultralytics-thop, ultralytics |
| Apache-2.0 | absl-py, flatbuffers, jax, jaxlib, mediapipe, ml_dtypes, opencv-contrib-python, openvino-telemetry, openvino, python-multipart, requests-toolbelt, requests, roboflow, sentencepiece |
| Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT | torch |
| Apache-2.0 OR BSD-2-Clause | packaging |
| BSD | cloudpickle, colorama, contourpy, cycler, httpx, imageio-ffmpeg, Jinja2, kiwisolver, mpmath, numpy, nvidia-ml-py, scipy, sympy, torchvision |
| BSD License; Apache Software License | python-dateutil |
| BSD-2-Clause | Pygments |
| BSD-3-Clause | click, fsspec, httpcore, idna, MarkupSafe, networkx, protobuf, psutil, pycparser, python-dotenv, starlette, uvicorn |
| ISC | shellingham |
| MIT | annotated-doc, annotated-types, anyio, argon2-cffi-bindings, argon2-cffi, attrs, charset-normalizer, fastapi, filelock, filetype, fonttools, h11, iniconfig, markdown-it-py, mdurl, opt_einsum, pillow-avif-plugin, pluggy, polars-runtime-32, polars, pydantic, pydantic_core, pyparsing, pytest, PyYAML, rich, six, sounddevice, typer, typing-inspection, urllib3 |
| MIT-0 | cffi |
| MIT-CMU | pillow |
| MPL-2.0 (tqdm: MPL-2.0 and MIT) | certifi, tqdm |
| PSF-2.0 | matplotlib, typing_extensions |

`imageio-ffmpeg` downloads or bundles an FFmpeg binary, which has its own LGPL/GPL terms: <https://ffmpeg.org/legal.html>. `opencv-contrib-python` wheels also bundle FFmpeg (LGPL-2.1).
