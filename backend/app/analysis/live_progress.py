"""Thread-safe, account-scoped progress for a single-process local server.

Percentages represent completed frames in the current measured pass,
not an estimate of the entire analysis pipeline.
"""

from threading import RLock
from uuid import UUID


STAGES = frozenset({"yolo26", "pose", "ball", "hoop", "render"})


class LiveProgress:
    def __init__(self):
        self._lock = RLock()
        self._jobs = {}

    def start(self, request_id: str, owner_id: str):
        UUID(request_id)

        if not isinstance(owner_id, str) or not owner_id:
            raise ValueError("Invalid owner")

        with self._lock:
            if request_id in self._jobs:
                raise ValueError("Request already exists")

            self._jobs[request_id] = {
                "owner_id": owner_id,
                "status": "processing",
                "stage": None,
                "completed_frames": 0,
                "total_frames": 0,
            }

    def update(self, request_id: str, stage: str, done: int, total: int):
        if stage not in STAGES:
            raise ValueError("Unknown stage")

        if (
            type(done) is not int
            or type(total) is not int
            or total <= 0
            or done < 0
            or done > total
        ):
            raise ValueError("Invalid frame progress")

        with self._lock:
            job = self._jobs[request_id]

            if job["status"] != "processing":
                raise ValueError("Job is no longer processing")

            if job["stage"] == stage:
                if total != job["total_frames"]:
                    raise ValueError("Frame total changed")

                if done < job["completed_frames"]:
                    raise ValueError("Frame progress went backwards")

            job["stage"] = stage
            job["completed_frames"] = done
            job["total_frames"] = total

    def finish(self, request_id: str):
        with self._lock:
            job = self._jobs[request_id]

            if job["status"] != "processing":
                raise ValueError("Job already finished")

            job["status"] = "completed"
            job["stage"] = None
            job["completed_frames"] = 0
            job["total_frames"] = 0

    def fail(self, request_id: str):
        with self._lock:
            job = self._jobs[request_id]

            if job["status"] == "processing":
                job["status"] = "failed"
                job["stage"] = None
                job["completed_frames"] = 0
                job["total_frames"] = 0

    def snapshot(self, request_id: str, owner_id: str):
        with self._lock:
            job = self._jobs.get(request_id)

            if job is None or job["owner_id"] != owner_id:
                return None

            status = job["status"]
            total = job["total_frames"]
            done = job["completed_frames"]

            percentage = None

            if status == "completed":
                percentage = 100
            elif status == "processing" and total > 0:
                percentage = min(99, (done * 100) // total)

            return {
                "status": status,
                "stage": job["stage"],
                "completed_frames": done,
                "total_frames": total,
                "percentage": percentage,
                "scope": "current_stage" if status == "processing" else "job",
            }


live_progress = LiveProgress()
