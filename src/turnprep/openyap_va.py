"""Open Yap: per-conversation audio, voice activity and chunk files (see prep_openyap).

VA is Silero per track (turnprep.audio.voice_activity, as for oto). A gated track keeps Silero frames only where
the speaker's own transcript words, aligned words or (short) tagged vocal events are, padded by pad_s: partner
speech bleeding into the track is removed, while Silero still sets onsets/offsets inside the gate.
"""
import bisect
import io
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from turnprep.audio import FRAME_HZ, TARGET_SR, encode_flac, voice_activity
from turnprep.labels import LabelConfig, detect_events, va_from_segments

SAMPLES_PER_FRAME = TARGET_SR // FRAME_HZ  # 320
CFG = LabelConfig()
ECHO_TOL_S = 0.3
_NORM = re.compile(r"[^a-z0-9']+")

Span = tuple[float, float]
VadFn = Callable[[np.ndarray, float], np.ndarray]


class AudioMismatch(ValueError):
    pass


@dataclass(frozen=True)
class Labelled:
    audio: tuple[np.ndarray, np.ndarray]  # float32 mono at 16 kHz, equal length, n_frames * 320 samples
    va: np.ndarray  # bool [2, n_frames]
    n_frames: int
    durations: tuple[float, float]  # decoded track durations before trimming
    gated: tuple[bool, bool]
    va_removed: list[float]  # share of Silero speech frames the gate removed, per track
    echo_words: list[float]  # share of a track's words duplicated (same word, same time) in the partner's transcript


def read_track(path: Path) -> tuple[np.ndarray, float]:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    duration = len(mono) / sr
    if sr != TARGET_SR:
        mono = soxr.resample(mono, sr, TARGET_SR, quality="HQ").astype(np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32), duration


def _timed(items: list[dict]) -> list[dict]:
    return [w for w in items if isinstance(w.get("start"), (int, float)) and isinstance(w.get("end"), (int, float))
            and w["end"] > w["start"]]


def track_words(conv_dir: Path, track: str) -> list[tuple[float, float, str]]:
    """(start, end, normalised text) of the track's transcript words (words, fillers...)."""
    t = json.loads((conv_dir / f"speaker_{track}_transcript.json").read_text())
    return [(float(w["start"]), float(w["end"]), _NORM.sub("", str(w.get("word", "")).lower()))
            for w in _timed(t.get("words") or []) if w.get("type", "word") != "spacing"]


def own_spans(conv_dir: Path, track: str) -> list[Span]:
    """Where the track's own speaker is known to vocalise: transcript words, aligned words, short vocal events."""
    al = json.loads((conv_dir / f"speaker_{track}_alignment.json").read_text())
    ev = json.loads((conv_dir / f"speaker_{track}_events.json").read_text())
    spans = [(s, e) for s, e, _ in track_words(conv_dir, track)]
    spans += [(float(w["start"]), float(w["end"])) for w in _timed(al.get("words") or []) if w.get("aligned", True)]
    spans += [(float(e["start"]), float(e["end"])) for e in _timed(ev.get("events") or []) if not e.get("long_span")]
    return spans


def gate_row(spans: list[Span], n_frames: int, pad_s: float) -> np.ndarray:
    padded = [(max(0.0, s - pad_s), e + pad_s) for s, e in spans]
    return va_from_segments([padded], n_frames / FRAME_HZ, FRAME_HZ)[0, :n_frames]


def echo_fraction(own: list[tuple[float, float, str]], partner: list[tuple[float, float, str]],
                  tol_s: float = ECHO_TOL_S) -> float:
    """Share of `own` words that the partner's transcript also has (same text, start within tol_s)."""
    by_text: dict[str, list[float]] = {}
    for s, _, w in partner:
        by_text.setdefault(w, []).append(s)
    for starts in by_text.values():
        starts.sort()
    hits = 0
    for s, _, w in own:
        starts = by_text.get(w, [])
        i = bisect.bisect_left(starts, s - tol_s)
        hits += i < len(starts) and starts[i] <= s + tol_s
    return round(hits / len(own), 4) if own else 0.0


def _fit(row: np.ndarray, n: int) -> np.ndarray:
    return row[:n] if len(row) >= n else np.concatenate([row, np.zeros(n - len(row), dtype=bool)])


def label_conversation(conv_dir: Path, gated: tuple[bool, bool], pad_s: float,
                       vad: VadFn | None = None) -> Labelled:
    vad = vad or voice_activity
    (a, dur_a), (b, dur_b) = read_track(conv_dir / "speaker_a.flac"), read_track(conv_dir / "speaker_b.flac")
    n_frames = min(len(a), len(b)) // SAMPLES_PER_FRAME
    if n_frames == 0:
        raise AudioMismatch("empty track")
    n_samples = n_frames * SAMPLES_PER_FRAME
    audio = (a[:n_samples], b[:n_samples])
    silero = np.stack([_fit(np.asarray(vad(x, len(x) / TARGET_SR), dtype=bool), n_frames) for x in audio])
    va, removed = silero.copy(), []
    for c, track in enumerate("ab"):
        gate = gate_row(own_spans(conv_dir, track), n_frames, pad_s)
        cut = silero[c] & ~gate
        removed.append(round(float(cut.sum() / max(1, silero[c].sum())), 4))
        if gated[c]:
            va[c] &= gate
    words = [track_words(conv_dir, t) for t in "ab"]
    echo = [echo_fraction(words[0], words[1]), echo_fraction(words[1], words[0])]
    return Labelled(audio, va, n_frames, (dur_a, dur_b), gated, removed, echo)


def chunk_files(lab: Labelled, key: str, f0: int, f1: int, meta_base: dict) -> dict[str, bytes]:
    """The four shard members of frames [f0, f1): audio, VA and events labelled as one oto-style session."""
    va = lab.va[:, f0:f1]
    events = detect_events(va, FRAME_HZ, CFG, [])
    meta = {"key": key, "source": meta_base["source"], "duration_s": round((f1 - f0) / FRAME_HZ, 3),
            "frame_hz": FRAME_HZ, "speech_ratio": va.mean(axis=1).round(3).tolist(), "redacted": [],
            "events": events, **{k: v for k, v in meta_base.items() if k not in ("key", "source", "redacted")}}
    s0, s1 = f0 * SAMPLES_PER_FRAME, f1 * SAMPLES_PER_FRAME
    va_buf = io.BytesIO()
    np.save(va_buf, va.astype(np.uint8))
    return {f"{key}.ch0.flac": encode_flac(lab.audio[0][s0:s1]), f"{key}.ch1.flac": encode_flac(lab.audio[1][s0:s1]),
            f"{key}.va.npy": va_buf.getvalue(), f"{key}.json": json.dumps(meta).encode()}
