"""Optional speech-to-text for the opening request, using a local Whisper model.

Only the first message can be spoken; the answer is shown as editable text
before anything runs, so a mis-heard word is corrected by the user, not guessed
at by the agent. Audio is transcribed on this machine and is never stored.

Needs the optional ``voice`` extra (``uv sync --extra voice``). Without it,
``available()`` is False and the UI simply does not show the microphone.
"""

from __future__ import annotations

import importlib.util
import io
import os
import wave
from functools import lru_cache

# "base" is about 140 MB and transcribes a 10 second request in a few seconds on a CPU.
MODEL_NAME = os.getenv("SCOUT_WHISPER_MODEL", "base")
SAMPLE_RATE = 16_000  # what Whisper expects


def available() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


@lru_cache(maxsize=1)
def _model():
    from faster_whisper import WhisperModel

    return WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")


def _wav_to_samples(audio: bytes):
    """Decode WAV bytes (what the browser recorder sends) to mono 16 kHz floats.

    Done here with the standard library so no audio decoder has to be installed.
    """
    import numpy as np

    with wave.open(io.BytesIO(audio), "rb") as clip:
        channels, width, rate = clip.getnchannels(), clip.getsampwidth(), clip.getframerate()
        raw = clip.readframes(clip.getnframes())
    if width != 2:
        raise ValueError(f"Only 16-bit WAV audio is supported (got {8 * width}-bit).")
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE and len(samples):
        target = np.linspace(0, len(samples) - 1, int(len(samples) * SAMPLE_RATE / rate))
        samples = np.interp(target, np.arange(len(samples)), samples).astype(np.float32)
    return samples


def transcribe(audio: bytes) -> str:
    """Return the spoken words as text ('' when nothing intelligible was said)."""
    segments, _info = _model().transcribe(_wav_to_samples(audio), beam_size=1, vad_filter=True)
    return " ".join(segment.text.strip() for segment in segments).strip()
