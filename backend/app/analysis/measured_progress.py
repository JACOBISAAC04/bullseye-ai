"""Measured work progress; never an elapsed-time estimate."""

from dataclasses import dataclass


@dataclass
class MeasuredProgress:
    completed: int = 0
    total: int = 0
    finished: bool = False

    def update(self, completed: int, total: int) -> None:
        if self.finished:
            raise ValueError("Cannot update a finished job")
        if type(completed) is not int or type(total) is not int:
            raise ValueError("Progress counts must be integers")
        if total <= 0 or completed < 0 or completed > total:
            raise ValueError("Invalid work counts")
        if self.total and total != self.total:
            raise ValueError("Total work cannot change")
        if completed < self.completed:
            raise ValueError("Progress cannot move backwards")

        self.completed = completed
        self.total = total

    def finish(self) -> None:
        if self.total <= 0 or self.completed != self.total:
            raise ValueError("All measured work must complete first")
        self.finished = True

    @property
    def percentage(self):
        if self.total <= 0:
            return None
        if self.finished:
            return 100
        return min(99, (self.completed * 100) // self.total)

    def snapshot(self):
        return {
            "completed": self.completed,
            "total": self.total,
            "percentage": self.percentage,
            "finished": self.finished,
        }