"""Offline FastAPI test: interrupted Gemini voice generation resumes correctly."""
from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
import uuid
import wave
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import coach_voice_browser as coach
from app.coaching import coaching_explanation_voice_v4 as voice


def valid_wav():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 8000)
    return buffer.getvalue()


class FakeGemini:
    def __init__(self):
        self.calls = []
        self.fail_on_call = 2

    def synthesize(self, text):
        self.calls.append(text)
        if len(self.calls) == self.fail_on_call:
            raise RuntimeError("SIMULATED_GEMINI_INTERRUPTION")
        return valid_wav()


class EndpointResumeTests(unittest.TestCase):
    def test_endpoint_resumes_after_interruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            job_id = uuid.uuid4()
            job_folder = root / str(job_id)
            job_folder.mkdir()
            (job_folder / "shooting_analysis.mp4").write_bytes(b"video")

            # This fixture matches the report used by the existing
            # successful two-shot checkpoint tests.
            import sys
            sys.path.insert(0, str(Path("tests").resolve()))
            from test_shot_specific_coaching_v4 import sample_two_qualified_shots
            report = sample_two_qualified_shots()

            fake = FakeGemini()

            app = FastAPI()
            app.include_router(coach.router)
            client = TestClient(app, client=("127.0.0.1", 50001))
            url = f"/video/results/{job_id}/coach-voice"

            with (
                patch.object(coach, "_job_folder", return_value=job_folder),
                patch.object(coach, "build_job_player_report", return_value=report),
                patch.object(voice, "GeminiTTSClient", autospec=True) as tts_class,
                # The client is only built when a key is set; the mocked
                # client never uses it, so the test passes without .env.
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-not-real"}),
            ):
                tts_class.return_value.synthesize.side_effect = fake.synthesize

                first = client.post(url + "?use_gemini=true")

                self.assertEqual(first.status_code, 500, first.text)
                self.assertFalse((job_folder / coach.VOICE_FOLDER).exists())

                checkpoint = job_folder / (coach.VOICE_FOLDER + "_checkpoint")
                self.assertTrue(checkpoint.is_dir())

                first_audio = checkpoint / "shot_001_english_focus.wav"
                self.assertTrue(first_audio.is_file())
                original_bytes = first_audio.read_bytes()

                # The second request should only synthesize shot 2.
                fake.fail_on_call = None

                second = client.post(url + "?use_gemini=true")

                self.assertEqual(second.status_code, 200, second.text)
                self.assertEqual(len(fake.calls), 3)

                completed = job_folder / coach.VOICE_FOLDER
                self.assertFalse(checkpoint.exists())
                self.assertEqual(
                    (completed / "shot_001_english_focus.wav").read_bytes(),
                    original_bytes,
                )

                self.assertEqual(len(second.json()["shots"]), 2)
                self.assertTrue(
                    (completed / "shot_002_english_focus.wav").is_file()
                )

                manifest = client.get(url + "/manifest")
                self.assertEqual(manifest.status_code, 200)

                audio = client.get(url + "/shot/2")
                self.assertEqual(audio.status_code, 200)
                self.assertEqual(audio.headers["content-type"], "audio/wav")


if __name__ == "__main__":
    unittest.main()
