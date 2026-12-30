import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.video import router as video_router
from app.api.voice_playback import router as voice_playback_router
from app.api.coach_voice_browser import router as coach_voice_router

from app.api.accounts import router as accounts_router

@asynccontextmanager
async def lifespan(_app):
    # The container sets BULLSEYE_JOB_WORKER_AUTOSTART=1 so jobs queued before
    # a restart resume at once. Off by default: tests and local runs start the
    # analysis worker lazily on the first upload or status request.
    if os.environ.get("BULLSEYE_JOB_WORKER_AUTOSTART") == "1":
        from app.api.video import _analysis_jobs

        _analysis_jobs()
    yield


app = FastAPI(title="Bullseye", lifespan=lifespan)
app.include_router(accounts_router)

app.include_router(video_router)
app.include_router(voice_playback_router)
app.include_router(coach_voice_router)

# phase29_65G_statistics
from app.api.shot_statistics import router as shot_statistics_router
app.include_router(shot_statistics_router)

from app.api.history import router as history_router
app.include_router(history_router)

from app.api.result_access import install_result_access_guard
install_result_access_guard(app)

from app.api.upload_boundary import install_upload_boundary
install_upload_boundary(app)


@app.get("/")
def root():
    return {
        "project": "Bullseye",
        "status": "running",
    }
