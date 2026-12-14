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

# "base.en" (about 140 MB, English only) transcribed a 12 second request in under a
# second on a laptop CPU and got the technical terms right. Alternatives:
#   small.en  more robust to accents and noise, about 6 times slower
#   base      multilingual, for requests not spoken in English
MODEL_NAME = os.getenv("SCOUT_WHISPER_MODEL", "base.en")

# Whisper spells words the way its prompt does, so this biases it towards the
# vocabulary of a hiring request (job titles, places, skills, currencies).
VOCABULARY_HINT = (
    "A hiring request: job title, location, seniority, skills, salary currency. "
    "For example: Senior Backend Engineer in Bengaluru with Python, SQL, PostgreSQL, "
    "Kubernetes, AWS, React, Power BI; Data Analyst in Austin, Texas; salaries in INR, USD or GBP."
)
# Used by "Transcribe again": a larger model for a second, more careful attempt.
ACCURATE_MODEL_NAME = os.getenv("SCOUT_WHISPER_ACCURATE_MODEL", "small.en")
SAMPLE_RATE = 16_000  # what Whisper expects


def available() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


@lru_cache(maxsize=2)
def _model(name: str = MODEL_NAME):
    from faster_whisper import WhisperModel

    return WhisperModel(name, device="cpu", compute_type="int8")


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


def warm_up() -> None:
    """Load the model ahead of the first recording, so the first transcript is not slow."""
    _model(MODEL_NAME)


def transcribe(audio: bytes, accurate: bool = False) -> str:
    """Return the spoken words as text ('' when nothing intelligible was said).

    ``accurate`` uses the larger model: several times slower, better with
    accents, background noise and unusual names.
    """
    name = ACCURATE_MODEL_NAME if accurate else MODEL_NAME
    segments, _info = _model(name).transcribe(
        _wav_to_samples(audio),
        language="en" if name.endswith(".en") else None,  # None = detect the language
        beam_size=5,
        initial_prompt=VOCABULARY_HINT,
        condition_on_previous_text=False,
        vad_filter=True,  # drop silence, which is where Whisper invents words
    )
    return " ".join(segment.text.strip() for segment in segments).strip()
