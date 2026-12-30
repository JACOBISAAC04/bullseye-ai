"""Synthetic ten-video batch tests; real local files run via CLI."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from app.coaching.batch_coaching_validation import (
    _local_api, analyze_local_video, validate_batch,
)
from app.coaching.player_evidence_explanations import PlayerEvidenceExplainer
from test_player_evidence_explanations import make_report


def sample():
    return PlayerEvidenceExplainer().enrich(make_report())


class BatchCoachingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.videos = self.root / "videos"
        self.reports = self.root / "reports"
        self.out = self.root / "output"
        self.videos.mkdir()
        self.reports.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def run_batch(self, **kwargs):
        return validate_batch(
            video_dir=self.videos,
            reports_dir=self.reports,
            output_dir=self.out,
            **kwargs,
        )

    def _write_report(self, number, data=None):
        (self.reports / f"phase6_evidence_feedback_video{number}.json").write_text(
            json.dumps(sample() if data is None else data), encoding="utf-8"
        )

    def test_ten_synthetic_videos(self):
        for n in range(1, 11):
            self._write_report(n)
        summary = self.run_batch()
        self.assertEqual(summary["requested_videos"], 10)
        self.assertEqual(summary["completed_videos"], 10)
        self.assertEqual(len(summary["rows"]), 10)
        self.assertTrue((self.out / "phase6_decisions_video10.json").is_file())

    def test_reports_can_be_used_without_raw_video(self):
        self._write_report(3)
        self._write_report(8)
        summary = self.run_batch()
        self.assertEqual(summary["completed_videos"], 2)
        self.assertEqual(summary["missing_videos_or_reports"], 8)

    def test_detect_missing_report(self):
        (self.videos / "video4.mp4").write_bytes(b"sample")
        summary = self.run_batch(start=4, end=4)
        self.assertEqual(summary["rows"][0]["status"], "missing_report")

    def test_detect_missing_video(self):
        summary = self.run_batch(start=5, end=5)
        self.assertEqual(summary["rows"][0]["status"], "missing_video_and_report")

    def test_invalid_video_report_is_not_presented_as_success(self):
        bad = sample()
        bad["intended_form_match"] = "perfect"
        self._write_report(2, bad)
        summary = self.run_batch(start=2, end=2)
        self.assertEqual(summary["failed_videos"], 1)

    def test_api_mode_uses_only_missing_reports(self):
        self._write_report(3)
        (self.videos / "video4.mp4").write_bytes(b"video")
        calls = []
        job_id = str(uuid4())
        def analyze(video, *, api_url, timeout):
            calls.append(video.name)
            return {"job_id": job_id, "shot_count": 2}
        def build(analysis):
            self.assertEqual(analysis["job_id"], job_id)
            return sample()
        summary = self.run_batch(
            start=3, end=4, analyze_missing=True,
            analyzer=analyze, report_builder=build,
        )
        self.assertEqual(calls, ["video4.mp4"])
        self.assertEqual(summary["completed_videos"], 2)
        self.assertEqual(summary["rows"][1]["report_source"], "local_api")
        self.assertTrue(
            (self.reports / "phase6_evidence_feedback_video4.json").exists()
        )

    def test_no_gemini_or_audio_in_batch_output(self):
        self._write_report(8)
        summary = self.run_batch(start=8, end=8)
        row = summary["rows"][0]
        self.assertEqual(row["made_shots"], "not_assessed")
        self.assertEqual(row["confirmed_mistakes"], 0)
        self.assertFalse(list(self.out.rglob("*.wav")))

    def test_csv_saved(self):
        self._write_report(1)
        self.run_batch(start=1, end=1)
        self.assertTrue(
            (self.out / "batch_coaching_summary.csv").read_bytes().startswith(b"\xef\xbb\xbf")
        )

    def test_json_summary_has_correct_counts(self):
        self._write_report(1)
        self.run_batch(start=1, end=2)
        doc = json.loads(
            (self.out / "batch_coaching_summary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(doc["completed_videos"], 1)
        self.assertEqual(doc["missing_videos_or_reports"], 1)

    def test_bad_api_url_blocked(self):
        for url in (
            "https://127.0.0.1:8000",
            "http://example.org:8000",
            "http://127.0.0.1:8000/unsafe",
            "http://127.0.0.1",
            "http://user:pass@127.0.0.1:8000",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                _local_api(url)

    def test_local_api_allowed(self):
        self.assertEqual(
            _local_api("http://127.0.0.1:8000"),
            "http://127.0.0.1:8000",
        )

    def test_invalid_ranges(self):
        for start, end in ((0, 10), (11, 10), (1, 101)):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                self.run_batch(start=start, end=end)

    def test_invalid_focus_cap(self):
        with self.assertRaises(ValueError):
            self.run_batch(max_focus=0)

    def test_bad_report_json(self):
        (self.reports / "phase6_evidence_feedback_video1.json").write_text(
            "{", encoding="utf-8"
        )
        row = self.run_batch(start=1, end=1)["rows"][0]
        self.assertEqual(row["status"], "failed")

    def test_failed_api_analysis_does_not_write_report(self):
        (self.videos / "video1.mp4").write_bytes(b"vid")
        def fail(video, *, api_url, timeout):
            raise RuntimeError("API unavailable")
        summary = self.run_batch(
            start=1, end=1, analyze_missing=True,
            analyzer=fail,
        )
        self.assertEqual(summary["failed_videos"], 1)
        self.assertFalse(
            (self.reports / "phase6_evidence_feedback_video1.json").exists()
        )

    def test_api_shot_count_mismatch(self):
        (self.videos / "video2.mp4").write_bytes(b"vid")
        job = str(uuid4())
        summary = self.run_batch(
            start=2, end=2,
            analyze_missing=True,
            analyzer=lambda video, **kwargs: {"job_id": job, "shot_count": 10},
            report_builder=lambda analysis: sample(),
        )
        self.assertEqual(summary["failed_videos"], 1)

    def test_no_api_call_when_file_missing(self):
        calls = []
        self.run_batch(
            start=1, end=1,
            analyze_missing=True,
            analyzer=lambda *a, **k: calls.append(1),
        )
        self.assertEqual(calls, [])

    def test_one_video_failure_does_not_block_others(self):
        self._write_report(2)
        self._write_report(3)
        data = sample()
        data["official_endorsement"] = True
        self._write_report(2, data)
        summary = self.run_batch(start=2, end=3)
        self.assertEqual([r["status"] for r in summary["rows"]], ["failed", "complete"])

    def test_no_direct_external_upload(self):
        (self.videos / "video1.mp4").write_bytes(b"x")
        with self.assertRaises(ValueError):
            analyze_local_video(
                self.videos / "video1.mp4", api_url="http://external.example:8000",
                timeout=1200,
            )

    def test_timeout_validation(self):
        with self.assertRaises(ValueError):
            analyze_local_video(
                self.videos / "no.mp4", api_url="http://127.0.0.1:8000",
                timeout=3,
            )


if __name__ == "__main__":
    unittest.main()
