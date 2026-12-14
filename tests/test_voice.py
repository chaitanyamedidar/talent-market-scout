"""The audio decoding in front of Whisper (the model itself is not loaded in tests)."""

import io
import wave

import pytest

np = pytest.importorskip("numpy")

from scout.voice import SAMPLE_RATE, _wav_to_samples


def wav_bytes(rate: int, channels: int, seconds: float = 1.0) -> bytes:
    frames = (np.sin(np.linspace(0, 440 * 6.283 * seconds, int(rate * seconds))) * 20000).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setnchannels(channels)
        clip.setsampwidth(2)
        clip.setframerate(rate)
        clip.writeframes(np.repeat(frames, channels).tobytes())
    return buffer.getvalue()


@pytest.mark.parametrize("rate,channels", [(16_000, 1), (48_000, 2), (8_000, 1)])
def test_any_wav_becomes_one_second_of_mono_16k_audio(rate, channels):
    samples = _wav_to_samples(wav_bytes(rate, channels))
    assert samples.ndim == 1 and abs(len(samples) - SAMPLE_RATE) <= 1
    assert samples.dtype == np.float32 and 0.3 < float(abs(samples).max()) <= 1.0
