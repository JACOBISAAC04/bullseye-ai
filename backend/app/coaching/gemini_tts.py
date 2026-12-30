"""Gemini TTS REST client for existing *approved* Bullseye coaching scripts.

Current endpoint follows Google's Gemini 3.8 generateContent single-speaker
speech-generation API: returns complete mono WAV in inlineData.
No video, source URLs, player ID, frame list or API key is placed in the body.
"""
from __future__ import annotations

import base64
import binascii
import io
import json
import re
import wave
from urllib.request import Request, urlopen

DEFAULT_TTS_MODEL = "gemini-3.8-flash-lite-tts"
_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
MAX_JSON_BYTES = 14_000_000
MAX_WAV_BYTES = 9_000_000
MAX_SCRIPT_CHARS = 1100


class GeminiTTSClient:
    """One-request WAV synthesizer; no retries or silent price assumptions."""

    def __init__(self, api_key: str, *, model: str = DEFAULT_TTS_MODEL,
                 voice: str = "Kore", timeout: float = 20):
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("Missing Gemini API key")
        if not isinstance(model, str) or not _SAFE_ID.fullmatch(model):
            raise ValueError("Invalid TTS model identifier")
        if not isinstance(voice, str) or not _SAFE_ID.fullmatch(voice):
            raise ValueError("Invalid voice identifier")
        if type(timeout) not in (int, float) or not 3 <= timeout <= 60:
            raise ValueError("Timeout must be 3 to 60 seconds")
        self._key = api_key.strip()
        self.model = model
        self.voice = voice
        self.timeout = float(timeout)

    def _payload(self, transcript: str) -> dict:
        if not isinstance(transcript, str) or not transcript.strip():
            raise ValueError("Transcript must be nonempty")
        if len(transcript) > MAX_SCRIPT_CHARS or "\x00" in transcript or "<" in transcript:
            raise ValueError("Transcript exceeds limit or has unsafe vocal tags")
        return {
            "contents": [{
                "role": "user",
                "parts": [{
                    "text": transcript,
                    "speech_metadata": {
                        "style": "warm, clear English basketball coach; "
                                 "conversational and moderately paced, "
                                 "without exaggerated excitement",
                    },
                }],
            }],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {"voice": self.voice},
                },
            },
        }

    @staticmethod
    def validate_wav(audio: bytes) -> float:
        """Validate container and rough duration, not semantic recitation."""
        if not isinstance(audio, bytes) or not 44 <= len(audio) <= MAX_WAV_BYTES:
            raise ValueError("Invalid audio length")
        if audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
            raise ValueError("Expected complete RIFF/WAVE audio")
        try:
            with wave.open(io.BytesIO(audio), "rb") as wav:
                channels = wav.getnchannels()
                sample_rate = wav.getframerate()
                sample_width = wav.getsampwidth()
                frames = wav.getnframes()
        except (wave.Error, EOFError, OSError, ValueError) as exc:
            raise ValueError("Invalid WAV container") from exc
        if channels not in (1, 2) or sample_width != 2:
            raise ValueError("Unexpected WAV channel count or bit depth")
        if not 8000 <= sample_rate <= 96000:
            raise ValueError("Unsupported WAV sample rate")
        duration = frames / sample_rate
        if not 0.25 <= duration <= 120:
            raise ValueError("Invalid WAV duration")
        return duration

    def synthesize(self, transcript: str) -> bytes:
        request = Request(
            _ENDPOINT.format(self.model),
            data=json.dumps(self._payload(transcript), ensure_ascii=True).encode("utf-8"),
            headers={
                "x-goog-api-key": self._key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urlopen(request, timeout=self.timeout) as response:
            response_body = response.read(MAX_JSON_BYTES + 1)
        if len(response_body) > MAX_JSON_BYTES:
            raise ValueError("TTS JSON response too large")
        try:
            parsed = json.loads(response_body.decode("utf-8"))
            candidates = parsed["candidates"]
            if not isinstance(candidates, list) or len(candidates) != 1:
                raise ValueError("Expected one TTS candidate")
            candidate = candidates[0]
            if candidate.get("finishReason") not in ("STOP", None):
                raise ValueError("Incomplete or blocked TTS response")
            parts = candidate["content"]["parts"]
            audio_parts = [
                p["inlineData"] for p in parts
                if isinstance(p, dict) and isinstance(p.get("inlineData"), dict)
            ]
            if len(audio_parts) != 1:
                raise ValueError("Expected exactly one audio part")
            inline_data = audio_parts[0]
            mime = inline_data.get("mimeType", "")
            if mime not in ("audio/wav", "audio/x-wav"):
                raise ValueError("Gemini did not return WAV audio")
            data = inline_data["data"]
            if not isinstance(data, str) or len(data) > (MAX_WAV_BYTES * 4 // 3 + 16):
                raise ValueError("Oversized audio payload")
            audio = base64.b64decode(data, validate=True)
            self.validate_wav(audio)
            return audio
        except (KeyError, IndexError, TypeError, UnicodeDecodeError, binascii.Error, json.JSONDecodeError) as exc:
            raise ValueError("Malformed TTS response") from exc
