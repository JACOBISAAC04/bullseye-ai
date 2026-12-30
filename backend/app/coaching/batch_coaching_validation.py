"""Batch validation of Bullseye coaching decisions for video1.mp4–video10.mp4.

Default is read-only with respect to video analysis: consumes saved Phase 6.3
evidence reports and creates separate decision JSON plus a batch summary.
With --analyze-missing it uploads local missing-report videos to the LOCAL
FastAPI server, then builds player reports from saved job evidence. No Gemini
or voice TTS requests are made. Uploads may take minutes per video.

From backend:
    python -m app.coaching.batch_coaching_validation --start 1 --end 10
    python -m app.coaching.batch_coaching_validation --start 1 --end 10 --analyze-missing
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

from app.coaching.coaching_decision_engine import (
    CoachingDecisionEngine, write_json_atomic,
)

VIDEO_DIR = Path("data/videos")
REPORTS_DIR = Path("data/analyzed")
OUTPUT_DIR = Path("data/analyzed/phase6_decision_batch")


def _local_api(api_url: str) -> str:
    parsed = urlsplit(api_url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in ("127.0.0.1", "localhost", "::1")
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.query or parsed.fragment
        or parsed.port is None
    ):
        raise ValueError(
            "API URL must be localhost HTTP with an explicit port, "
            "e.g. http://127.0.0.1:8000"
        )
    return api_url.rstrip("/")


def analyze_local_video(video: Path, *, api_url: str, timeout: int) -> dict:
    """Upload only to a verified loopback API, using curl to stream the file."""
    api_url = _local_api(api_url)
    if type(timeout) is not int or not 30 <= timeout <= 3600:
        raise ValueError("Timeout must be between 30 and 3600 seconds")
    if not video.is_file():
        raise FileNotFoundError(video)
    command = [
        "curl.exe", "-sS", "--fail", "--max-time", str(timeout),
        "-F", f"file=@{video.resolve()}",
        f"{api_url}/video/analyze",
    ]
    try:
        response = subprocess.run(
            command, capture_output=True, text=True,
            timeout=timeout + 10, check=False, encoding="utf-8",
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(
            "Local curl.exe missing or video upload timed out"
        ) from exc
    if response.returncode:
        raise RuntimeError(
            f"Local video analysis failed (curl exit {response.returncode})"
        )
    try:
        result = json.loads(response.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError("API returned invalid JSON") from exc
    if not isinstance(result, dict):
        raise ValueError("API did not return an object")
    try:
        UUID(result["job_id"])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("Video analysis result lacks a valid job_id") from exc
    if type(result.get("shot_count")) is not int or result["shot_count"] < 0:
        raise ValueError("Video analysis result lacks a valid shot_count")
    return result


def saved_job_evidence(analysis: dict) -> dict:
    """Read locally generated Phase 5 job evidence; do not invoke detectors."""
    # Import on demand so report-only mode does not require FastAPI runtime.
    from app.api.voice_playback import build_job_player_report
    return build_job_player_report(UUID(analysis["job_id"]))


def _row(number: int, video_name: str, status: str, *,
         shot_count=None, focuses=None, insufficient_shots=None,
         report_source="", job_id="", detail="") -> dict:
    return {
        "video": video_name,
        "video_number": number,
        "status": status,
        "shot_count": shot_count,
        "review_focuses": focuses,
        "insufficient_timing_shots": insufficient_shots,
        "confirmed_mistakes": 0 if status == "complete" else None,
        "made_shots": "not_assessed",
        "missed_shots": "not_assessed",
        "report_source": report_source,
        "job_id": job_id,
        "detail": detail,
    }


def validate_batch(
    *, video_dir: Path = VIDEO_DIR, reports_dir: Path = REPORTS_DIR,
    output_dir: Path = OUTPUT_DIR,
    start: int = 1, end: int = 10, max_focus: int = 3,
    analyze_missing: bool = False,
    api_url: str = "http://127.0.0.1:8000",
    timeout: int = 1200,
    analyzer=None, report_builder=None,
) -> dict:
    if type(start) is not int or type(end) is not int or not (1 <= start <= end <= 100):
        raise ValueError("Video range must be 1..100 with start <= end")
    if type(max_focus) is not int or not 1 <= max_focus <= 6:
        raise ValueError("max_focus must be from 1 to 6")
    if analyze_missing:
        api_url = _local_api(api_url)
    video_dir = Path(video_dir)
    reports_dir = Path(reports_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    engine = CoachingDecisionEngine()
    rows: list[dict] = []
    for number in range(start, end + 1):
        name = f"video{number}.mp4"
        video_path = video_dir / name
        report_path = reports_dir / f"phase6_evidence_feedback_video{number}.json"
        report_source = "existing_report"
        job_id = ""
        try:
            if report_path.is_file():
                report = json.loads(report_path.read_text(encoding="utf-8"))
            elif not video_path.is_file():
                rows.append(_row(number, name, "missing_video_and_report"))
                continue
            elif not analyze_missing:
                rows.append(_row(
                    number, name, "missing_report", detail=(
                        "Use --analyze-missing to send this file to your "
                        "local video analysis API"
                    ),
                ))
                continue
            else:
                analysis_func = analyzer or analyze_local_video
                builder = report_builder or saved_job_evidence
                api_result = analysis_func(
                    video_path, api_url=api_url, timeout=timeout
                )
                if not isinstance(api_result, dict):
                    raise ValueError("Analysis callback must return a JSON object")
                job_id = str(UUID(api_result["job_id"]))
                report = builder(api_result)
                if not isinstance(report, dict):
                    raise ValueError("Saved job report was not a JSON object")
                if report.get("shot_count") != api_result.get("shot_count"):
                    raise ValueError("API and evidence shot count mismatch")
                report_source = "local_api"
                # Save API and evidence only after both validated.
                decisions = engine.generate(report, max_focus=max_focus)
                write_json_atomic(
                    output_dir / f"phase6_api_video{number}.json",
                    api_result, overwrite=True,
                )
                write_json_atomic(report_path, report, overwrite=False)

            if report_source == "existing_report":
                decisions = engine.generate(report, max_focus=max_focus)
            write_json_atomic(
                output_dir / f"phase6_decisions_video{number}.json",
                decisions, overwrite=True,
            )
            rows.append(_row(
                number, name, "complete",
                shot_count=decisions["shot_count"],
                focuses=decisions["practice_focus_count"],
                insufficient_shots=sum(
                    x["timing_quality"] == "insufficient_for_reliable_timing"
                    for x in decisions["shots"]
                ),
                report_source=report_source,
                job_id=job_id,
            ))
        except (
            OSError, ValueError, TypeError, KeyError, RuntimeError,
            json.JSONDecodeError,
        ) as exc:
            # Never log API bodies, credentials, paths supplied by untrusted data.
            rows.append(_row(
                number, name, "failed",
                report_source=report_source,
                job_id=job_id,
                detail=f"{type(exc).__name__}: {str(exc)[:180]}",
            ))

    summary = {
        "schema_version": "1.0",
        "method": "ten_video_coaching_validation_v1",
        "start": start,
        "end": end,
        "requested_videos": end - start + 1,
        "completed_videos": sum(r["status"] == "complete" for r in rows),
        "failed_videos": sum(r["status"] == "failed" for r in rows),
        "missing_videos_or_reports": sum(r["status"].startswith("missing_") for r in rows),
        "confirmed_mistakes": 0,
        "made_missed_validation": "not_implemented",
        "rows": rows,
    }
    write_json_atomic(
        output_dir / "batch_coaching_summary.json",
        summary, overwrite=True,
    )
    csv_path = output_dir / "batch_coaching_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_row(1, "x", "x")))
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=VIDEO_DIR)
    parser.add_argument("--reports", type=Path, default=REPORTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=10)
    parser.add_argument("--max-focus", type=int, default=3)
    parser.add_argument("--analyze-missing", action="store_true")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=int, default=1200)
    args = parser.parse_args()
    try:
        result = validate_batch(
            video_dir=args.videos, reports_dir=args.reports,
            output_dir=args.output_dir, start=args.start, end=args.end,
            max_focus=args.max_focus,
            analyze_missing=args.analyze_missing,
            api_url=args.api_url, timeout=args.timeout,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    for row in result["rows"]:
        detail = (
            f"{row['shot_count']} shots; {row['review_focuses']} focuses"
            if row["status"] == "complete"
            else row["detail"]
        )
        print(f"{row['video']}: {row['status']} {detail}")
    print(
        f"Completed: {result['completed_videos']}/{result['requested_videos']} | "
        f"Failed: {result['failed_videos']} | "
        f"Missing: {result['missing_videos_or_reports']}"
    )
    print("Summary:", (args.output_dir / "batch_coaching_summary.json").resolve())
    # Nonzero exit on failure so batch automation doesn't report false success.
    if result["failed_videos"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
