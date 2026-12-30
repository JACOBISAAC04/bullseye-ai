"""Frame-level progress reporting for video analysis passes."""

from collections.abc import Callable


class FrameProgress:
    def __init__(
        self,
        total_frames: int,
        callback: Callable[[int, int], None] | None = None,
    ):
        if type(total_frames) is not int or total_frames <= 0:
            raise ValueError("Total frames must be a positive integer")

        self.total_frames = total_frames
        self.completed_frames = 0
        self.callback = callback

    def advance(self) -> None:
        if self.completed_frames >= self.total_frames:
            raise ValueError("Processed frames exceed declared total")

        self.completed_frames += 1

        if self.callback is not None:
            self.callback(
                self.completed_frames,
                self.total_frames,
            )

    def snapshot(self) -> dict:
        return {
            "completed_frames": self.completed_frames,
            "total_frames": self.total_frames,
        }