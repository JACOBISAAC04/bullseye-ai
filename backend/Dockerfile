# Bullseye backend (FastAPI + analysis pipeline), CPU-only Linux image.
# Build from the repo root with:  docker compose build backend
# Everything runs from /app/backend because the code uses paths relative to the
# working directory (data/..., app/models/...). See CLAUDE.md section 4.
FROM python:3.11.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

# libgl1/libglib2.0-0: opencv-contrib-python; libgomp1: torch/OpenVINO threading.
RUN apt-get -o Acquire::Retries=5 update \
 && apt-get -o Acquire::Retries=5 install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app/backend

# CPU-only torch wheels first (same versions as requirements.txt, no CUDA
# libraries); the second install then finds torch/torchvision already satisfied.
# Separate layers so a slow network does not redo the large torch download.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY tools ./tools

# Generated, untracked artefacts (CLAUDE.md section 4): the OpenVINO ball export
# is rebuilt from the LFS ball.pt, and the person model yolo26n.pt is fetched
# once at build time so the running container needs no model downloads.
RUN python -m tools.export_ball_openvino \
 && python -c "from ultralytics import YOLO; YOLO('yolo26n.pt')"

RUN useradd --create-home --uid 10001 bullseye \
 && mkdir -p data \
 && chown -R bullseye:bullseye data

USER bullseye
EXPOSE 8000

# One worker: analysis is CPU-bound and the job/progress state is in-process.
# Proxy headers are trusted from FORWARDED_ALLOW_IPS (set in compose.yaml).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers"]
