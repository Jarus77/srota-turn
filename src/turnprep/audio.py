"""Audio loading and voice activity detection."""
import io

import numpy as np
import soundfile as sf
import soxr
import torch

TARGET_SR = 16_000
FRAME_HZ = 50  # 20 ms frames, matching TurnBench's finest resolution

_VAD_MODEL = None


def load_channels(data: bytes, target_sr: int = TARGET_SR) -> tuple[np.ndarray, float]:
    """Decode an audio file and return (channels x samples float32 at target_sr, duration_s)."""
    wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    chans = np.stack([soxr.resample(wav[:, c], sr, target_sr, quality="HQ") for c in range(wav.shape[1])])
    return chans.astype(np.float32), wav.shape[0] / sr


def encode_flac(mono: np.ndarray, sr: int = TARGET_SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, mono, sr, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def _vad():
    global _VAD_MODEL
    if _VAD_MODEL is None:
        from silero_vad import load_silero_vad

        torch.set_num_threads(1)
        _VAD_MODEL = load_silero_vad()
    return _VAD_MODEL


def voice_activity(mono: np.ndarray, duration_s: float, sr: int = TARGET_SR) -> np.ndarray:
    """Silero VAD on one channel, returned as a boolean row at FRAME_HZ."""
    from silero_vad import get_speech_timestamps

    stamps = get_speech_timestamps(
        torch.from_numpy(mono), _vad(), sampling_rate=sr, threshold=0.5,
        min_speech_duration_ms=90, min_silence_duration_ms=60, speech_pad_ms=0, return_seconds=True,
    )
    row = np.zeros(int(round(duration_s * FRAME_HZ)), dtype=bool)
    for s in stamps:
        row[int(round(s["start"] * FRAME_HZ)):int(round(s["end"] * FRAME_HZ))] = True
    return row
