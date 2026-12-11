"""On-the-fly phone-call simulation for one 16 kHz mono channel.

Every transform keeps the input length and timing (zero-phase filters, delay-compensated
resampling, causal reverb whose direct path sits at lag 0, packet loss on a fixed 20 ms grid),
so labels aligned to the clean audio stay aligned. Only numpy, soxr (already a dependency) and
torch are used: no ffmpeg or scipy at train time.

Chain: reverb -> additive noise -> channel (G.711 narrowband OR codec emulation) -> packet loss
-> gain -> DC/clip guard.

Codec choice: a real Opus binding (opuslib/pyogg) needs a system libopus and adds algorithmic
delay that would have to be compensated per frame size, so low-bitrate wideband codecs are
emulated instead: STFT with 20 ms frames, random low-pass (4-7 kHz), spectral holes (bins far
below the frame peak zeroed) and coarse log-magnitude quantisation, resynthesised with the
original phase. That reproduces the band-limited, "watery" artefacts without any delay.
"""
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import soxr
import torch

SR = 16_000
NB_SR = 8_000
FRAME = 320  # 20 ms packets / VA frames at 16 kHz
_EPS = 1e-12


@dataclass(frozen=True)
class AugmentConfig:
    p_reverb: float = 0.1
    rt60_s: tuple[float, float] = (0.15, 0.6)
    drr_db: tuple[float, float] = (3.0, 12.0)  # direct-to-reverberant ratio
    p_noise: float = 0.6
    snr_db: tuple[float, float] = (5.0, 30.0)
    p_babble: float = 0.3  # share of noisy examples using babble (needs >= 3 clips from caller)
    babble_talkers: tuple[int, int] = (3, 6)
    ref_level_dbfs: float = -26.0  # speech level assumed for SNR when the channel is silent
    p_telephone: float = 0.5  # 300-3400 Hz, 8 kHz, mu-law or A-law round trip
    p_codec: float = 0.2  # wideband codec emulation (only when telephone was not applied)
    p_packet_loss: float = 0.3
    loss_rate: tuple[float, float] = (0.0, 0.10)
    burst_len: tuple[float, float] = (1.0, 4.0)  # mean loss-burst length in packets
    p_gain: float = 0.8
    gain_db: tuple[float, float] = (-12.0, 6.0)


# ---------------------------------------------------------------- level helpers
def frame_power(x: np.ndarray, frame: int = FRAME) -> np.ndarray:
    n = len(x) // frame
    if n == 0:
        return np.array([float(np.mean(x.astype(np.float64) ** 2)) if len(x) else 0.0])
    return np.mean(x[: n * frame].astype(np.float64).reshape(n, frame) ** 2, axis=1)


def active_power(x: np.ndarray, floor_db: float = -30.0) -> float:
    """Mean power over frames within `floor_db` of the loudest frame (speech level, not silence)."""
    p = frame_power(x)
    peak = float(p.max(initial=0.0))
    if peak <= _EPS:
        return 0.0
    return float(p[p >= peak * 10 ** (floor_db / 10)].mean())


def energy_vad(x: np.ndarray, rel_db: float = -30.0, abs_dbfs: float = -55.0,
               min_gap: int = 5, min_run: int = 3) -> np.ndarray:
    """Cheap 50 Hz energy VAD -> uint8 [len(x) // 320]; fills gaps < min_gap, drops runs < min_run."""
    p_db = 10 * np.log10(frame_power(x)[: max(len(x) // FRAME, 0)] + _EPS)
    if p_db.size == 0:
        return np.zeros(0, dtype=np.uint8)
    on = p_db > max(p_db.max() + rel_db, abs_dbfs)
    for value, max_len in ((False, min_gap), (True, min_run)):
        on = _drop_short_runs(on, value, max_len)
    return on.astype(np.uint8)


def _drop_short_runs(on: np.ndarray, value: bool, max_len: int) -> np.ndarray:
    """Flip interior runs of `value` shorter than max_len (gaps only between speech for False)."""
    out = on.copy()
    edges = np.flatnonzero(np.diff(np.concatenate([[0], (on == value).astype(np.int8), [0]])))
    for s, e in zip(edges[::2], edges[1::2], strict=True):
        interior = s > 0 and e < len(on)
        if e - s < max_len and (value or interior):
            out[s:e] = not value
    return out


# ---------------------------------------------------------------- transforms
def fft_bandpass(x: np.ndarray, lo_hz: float, hi_hz: float, sr: int = SR, taper_hz: float = 100.0) -> np.ndarray:
    """Zero-phase band-pass with raised-cosine edges (no delay, same length)."""
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    rise = np.clip((f - (lo_hz - taper_hz)) / taper_hz, 0.0, 1.0) if lo_hz > 0 else np.ones_like(f)
    fall = np.clip(((hi_hz + taper_hz) - f) / taper_hz, 0.0, 1.0)
    gain = 0.5 - 0.5 * np.cos(np.pi * rise * fall)
    return np.fft.irfft(spec * gain, n=len(x)).astype(np.float32)


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


def g711_roundtrip(x: np.ndarray, law: str) -> np.ndarray:
    """8-bit mu-law (mu=255) or A-law (A=87.6) companding round trip (continuous G.711 curves)."""
    x = np.clip(x, -1.0, 1.0).astype(np.float64)
    a = np.abs(x)
    if law == "mu":
        y = np.log1p(255.0 * a) / np.log1p(255.0)
        y = np.round(y * 127) / 127
        rec = np.expm1(y * np.log1p(255.0)) / 255.0
    else:
        k = 1 + np.log(87.6)
        y = np.where(a < 1 / 87.6, 87.6 * a / k, (1 + np.log(np.maximum(a * 87.6, 1.0))) / k)
        y = np.round(y * 127) / 127
        rec = np.where(y < 1 / k, y * k / 87.6, np.exp(y * k - 1) / 87.6)
    return (np.sign(x) * rec).astype(np.float32)


def telephone(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(x)
    y = fft_bandpass(x, rng.uniform(200, 400), rng.uniform(3200, 3500))
    nb = soxr.resample(y, SR, NB_SR, quality="HQ")
    nb = g711_roundtrip(nb, "mu" if rng.random() < 0.5 else "a")
    return _fit(soxr.resample(nb, NB_SR, SR, quality="HQ").astype(np.float32), n)


def codec_emulation(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Low-bitrate wideband codec stand-in: low-pass + spectral holes + log-magnitude quantisation."""
    n_fft, hop = 2 * FRAME, FRAME // 2
    if len(x) < n_fft:
        return x.copy()
    win = torch.hann_window(n_fft)
    spec = torch.stft(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), n_fft, hop,
                      window=win, center=True, return_complex=True)
    mag, phase = spec.abs(), torch.angle(spec)
    cutoff_bin = int(rng.uniform(4000, 7000) / (SR / n_fft))
    mag[cutoff_bin:] = 0.0
    hole_db, step_db = rng.uniform(25, 45), rng.uniform(2, 6)
    peak = mag.amax(dim=0, keepdim=True)
    mag = torch.where(mag < peak * 10 ** (-hole_db / 20), torch.zeros_like(mag), mag)
    step = step_db / 20 * np.log(10)
    q = torch.exp(torch.round(torch.log(mag + 1e-9) / step) * step) * (mag > 0)
    y = torch.istft(torch.polar(q, phase), n_fft, hop, window=win, center=True, length=len(x))
    return y.numpy().astype(np.float32)


def gilbert_elliott_mask(n_packets: int, loss_rate: float, mean_burst: float, rng: np.random.Generator) -> np.ndarray:
    """Boolean lost-packet mask from a two-state Markov chain with the given stationary loss rate."""
    if loss_rate <= 0 or n_packets == 0:
        return np.zeros(n_packets, dtype=bool)
    r = 1.0 / max(mean_burst, 1.0)  # bad -> good
    p = min(loss_rate * r / max(1.0 - loss_rate, _EPS), 1.0)  # good -> bad
    u = rng.random(n_packets)
    lost = np.zeros(n_packets, dtype=bool)
    bad = rng.random() < loss_rate
    for i in range(n_packets):
        lost[i] = bad
        bad = (u[i] >= r) if bad else (u[i] < p)
    return lost


def packet_loss(x: np.ndarray, lost: np.ndarray, repeat: bool) -> np.ndarray:
    """Drop 20 ms packets on the fixed grid; fill with zeros or the last received packet."""
    y = x.copy()
    last = np.zeros(FRAME, dtype=x.dtype)
    for i in range(len(lost)):
        seg = slice(i * FRAME, min((i + 1) * FRAME, len(x)))
        width = seg.stop - seg.start
        if lost[i]:
            y[seg] = last[:width] if repeat else 0.0
        elif width == FRAME:
            last = x[seg]
    return y


def coloured_noise(n: int, alpha: float, rng: np.random.Generator) -> np.ndarray:
    """1/f^alpha noise (0 white, 1 pink, 2 brown) with unit RMS."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / SR)
    shape = np.zeros_like(f)
    shape[1:] = f[1:] ** (-alpha / 2.0)
    y = np.fft.irfft(spec * shape, n=n)
    return (y / (np.sqrt(np.mean(y**2)) + _EPS)).astype(np.float32)


def babble_noise(n: int, clips: Sequence[np.ndarray], talkers: int, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros(n, dtype=np.float64)
    for i in rng.choice(len(clips), size=min(talkers, len(clips)), replace=False):
        c = np.asarray(clips[i], dtype=np.float64)
        c = np.roll(np.resize(c, n), int(rng.integers(n)))
        out += c / (np.sqrt(np.mean(c**2)) + _EPS)
    return (out / (np.sqrt(np.mean(out**2)) + _EPS)).astype(np.float32)


def add_noise(x: np.ndarray, noise: np.ndarray, snr_db: float, ref_power: float) -> np.ndarray:
    p_sig = active_power(x)
    p_sig = p_sig if p_sig > 1e-7 else ref_power  # silent channel: noise at a typical line level
    scale = np.sqrt(p_sig / (np.mean(noise.astype(np.float64) ** 2) * 10 ** (snr_db / 10) + _EPS))
    return (x + scale * noise).astype(np.float32)


def reverb(x: np.ndarray, rt60: float, drr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Causal synthetic room: unit direct path at lag 0 + exponentially decaying noise tail."""
    length = int(rt60 * SR)
    t = np.arange(length)
    tail = rng.standard_normal(length) * np.exp(-6.908 * t / (rt60 * SR))
    tail[:40] = 0.0  # 2.5 ms gap after the direct path
    tail *= np.sqrt(10 ** (-drr_db / 10) / (np.sum(tail**2) + _EPS))
    ir = tail
    ir[0] = 1.0
    size = 1 << int(np.ceil(np.log2(len(x) + length)))
    y = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(ir, size), size)[: len(x)]
    return y.astype(np.float32)


def guard(x: np.ndarray, limit: float = 0.99) -> np.ndarray:
    y = x - np.mean(x)
    peak = float(np.max(np.abs(y), initial=0.0))
    return (y * (limit / peak) if peak > limit else y).astype(np.float32)


# ---------------------------------------------------------------- pipeline
class Augmenter:
    """`Augmenter(cfg, seed)(x, babble=clips, rng=gen)` -> same-length float32 array.

    Pass `rng` from the data loader for per-example determinism; otherwise an internal
    generator seeded with `seed` is used.
    """

    def __init__(self, cfg: AugmentConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or AugmentConfig()
        self._rng = np.random.default_rng(seed)

    def __call__(self, x: np.ndarray, babble: Sequence[np.ndarray] = (),
                 rng: np.random.Generator | None = None) -> np.ndarray:
        rng = rng or self._rng
        cfg, n = self.cfg, len(x)
        y = np.asarray(x, dtype=np.float32)
        if n == 0:
            return y.copy()
        if rng.random() < cfg.p_reverb:
            y = reverb(y, rng.uniform(*cfg.rt60_s), rng.uniform(*cfg.drr_db), rng)
        if rng.random() < cfg.p_noise:
            y = add_noise(y, self._noise(n, babble, rng), rng.uniform(*cfg.snr_db),
                          10 ** (cfg.ref_level_dbfs / 10))
        if rng.random() < cfg.p_telephone:
            y = telephone(y, rng)
        elif rng.random() < cfg.p_codec:
            y = codec_emulation(y, rng)
        if rng.random() < cfg.p_packet_loss:
            lost = gilbert_elliott_mask(-(-n // FRAME), rng.uniform(*cfg.loss_rate), rng.uniform(*cfg.burst_len), rng)
            y = packet_loss(y, lost, repeat=rng.random() < 0.5)
        if rng.random() < cfg.p_gain:
            y = y * np.float32(10 ** (rng.uniform(*cfg.gain_db) / 20))
        out = guard(y)
        assert len(out) == n, "augmentation must preserve length"
        return out

    def _noise(self, n: int, babble: Sequence[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        if len(babble) >= 3 and rng.random() < self.cfg.p_babble:
            lo, hi = self.cfg.babble_talkers
            return babble_noise(n, babble, int(rng.integers(lo, hi + 1)), rng)
        return coloured_noise(n, float(rng.choice([0.0, 1.0, 2.0])), rng)


# ---------------------------------------------------------------- non-content bursts
@dataclass(frozen=True)
class NonContentConfig:
    """Non-speech sounds on one channel during the other speaker's turn (TurnBench's NonContent negatives:
    noise, breath, line bleed). The burst channel's VA stays silent; the event gives INT=0 there."""
    max_bursts: int = 2
    dur_s: tuple[float, float] = (0.2, 1.5)
    margin_s: float = 0.3  # burst channel silent in VA this long around the burst
    p_bleed: float = 0.4  # attenuated copy of the other channel (echo / crosstalk), else filtered noise
    bleed_db: tuple[float, float] = (-30.0, -12.0)  # relative to the other channel's samples
    noise_db: tuple[float, float] = (-35.0, -12.0)  # relative to the line speech level (ref_level_dbfs)
    ref_level_dbfs: float = -26.0


def _burst_slots(va: np.ndarray, ch: int, margin: int, min_len: int) -> list[tuple[int, int]]:
    """50 Hz runs where the other speaker talks and `ch` is silent with `margin` frames of slack."""
    quiet = np.convolve(va[ch].astype(np.int32), np.ones(2 * margin + 1, dtype=np.int32), mode="same") == 0
    # The other speaker must already hold the floor (>= ~0.2 s into a talk spurt), as for real overlap candidates.
    talk = va[1 - ch].astype(bool)
    held = np.convolve(talk.astype(np.int32), np.ones(11, dtype=np.int32), mode="full")[: talk.size] == 11
    ok = np.concatenate([[False], held & quiet, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(ok))
    return [(int(s), int(e)) for s, e in zip(edges[::2], edges[1::2]) if e - s >= min_len]


def _noise_burst(n: int, rng: np.random.Generator, cfg: NonContentConfig) -> np.ndarray:
    lo = float(rng.uniform(80.0, 1500.0))
    hi = float(rng.uniform(lo + 500.0, 7000.0))
    y = fft_bandpass(coloured_noise(n, float(rng.choice([0.0, 1.0, 2.0])), rng), lo, hi)
    y = y / (np.sqrt(np.mean(y.astype(np.float64) ** 2)) + _EPS)
    level_db = cfg.ref_level_dbfs + rng.uniform(*cfg.noise_db)
    return (y * 10 ** (level_db / 20)).astype(np.float32)


def inject_noncontent(wav: np.ndarray, va: np.ndarray, rng: np.random.Generator,
                      cfg: NonContentConfig = NonContentConfig()) -> tuple[np.ndarray, list[dict]]:
    """Add up to `max_bursts` non-speech bursts to a silent channel while the other channel talks.
    wav float32 [2, S], va [2, T] at 50 Hz -> (new wav, [{"type": "noncontent", "speaker", "t"}])."""
    out, events = wav.copy(), []
    margin, frames = int(round(cfg.margin_s * 50)), FRAME
    for _ in range(int(rng.integers(1, cfg.max_bursts + 1))):
        ch = int(rng.integers(2))
        dur = int(round(rng.uniform(*cfg.dur_s) * 50))
        slots = _burst_slots(va, ch, margin, dur)
        if not slots:
            continue
        s0, s1 = slots[int(rng.integers(len(slots)))]
        start = int(rng.integers(s0, s1 - dur + 1))
        if any(abs(e["t"] * 50 - start) < dur + 2 * margin for e in events if e["speaker"] == ch):
            continue
        a, b = start * frames, min((start + dur) * frames, out.shape[1])
        if b <= a:
            continue
        if rng.random() < cfg.p_bleed:
            burst = wav[1 - ch, a:b] * np.float32(10 ** (rng.uniform(*cfg.bleed_db) / 20))
        else:
            burst = _noise_burst(b - a, rng, cfg)
        out[ch, a:b] += burst * np.hanning(b - a).astype(np.float32)
        events.append({"type": "noncontent", "speaker": ch, "t": start / 50})
    return np.clip(out, -1.0, 1.0).astype(np.float32), events


# ---------------------------------------------------------------- clip preparation
def resample_mono(x: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return soxr.resample(x, sr, SR).astype(np.float32) if sr != SR else x


def pad_clip(x: np.ndarray, va: np.ndarray, rng: np.random.Generator,
             pad_max_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Append U(0, pad_max_s) s of silence unless the clip already ends in >= 100 ms of non-speech (per `va`);
    cut/pad to whole 20 ms frames. Returns (audio, va) with len(va) == len(audio) // 320."""
    pad = 0 if (len(va) >= 5 and not va[-5:].any()) else int(rng.uniform(0.0, pad_max_s) * SR)
    n = max(FRAME, (len(x) + pad) // FRAME * FRAME)
    out, va_out = np.zeros(n, dtype=np.float32), np.zeros(n // FRAME, dtype=np.uint8)
    out[: min(len(x), n)] = x[:n]
    va_out[: min(len(va), len(va_out))] = va[: len(va_out)]
    return out, va_out


def clip_voice_activity(x: np.ndarray, mode: str) -> np.ndarray:
    """50 Hz VA for a clip: "silero" (same VAD/settings as the dialog shards), "energy" (cheap) or "zeros"."""
    n = len(x) // FRAME
    if mode == "silero":
        from turnprep.audio import voice_activity  # lazy: loads the Silero model once per process
        row = voice_activity(x, len(x) / SR).astype(np.uint8)
        return np.pad(row[:n], (0, max(0, n - len(row))))
    return energy_vad(x) if mode == "energy" else np.zeros(n, dtype=np.uint8)


class BabblePool:
    """Bounded pool of recent speech snippets (tagged by session key) used to build babble noise."""

    def __init__(self, capacity: int = 64) -> None:
        self._items: deque[tuple[str, np.ndarray]] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._items)

    def add(self, key: str, snippet: np.ndarray) -> None:
        if len(snippet) >= SR:  # at least 1 s
            self._items.append((key, np.asarray(snippet, dtype=np.float32)))

    def sample(self, rng: np.random.Generator, k: int, exclude: str = "") -> list[np.ndarray]:
        pool = [s for key, s in self._items if key != exclude]
        if not pool:
            return []
        idx = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
        return [pool[i] for i in idx]
