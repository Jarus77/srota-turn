"""Streaming Srota-Turn: score live audio as it arrives, computing only the new frames.

    stream = model.stream()                       # one per call
    out = stream.push(user_chunk, agent_chunk)    # any chunk sizes, 16 kHz by default
    out.user_eot[-1]                              # latest P(the user's turn is ending)

The outputs are exactly ``SrotaTurn.predict`` on the same audio (same window_s / context_s), the procedure
behind the published TurnBench scores, however the audio is chunked. ``predict`` scores long audio in
overlapping windows (19.76 s long, starting every 9.36 s; each frame is read from the window that has
already seen >= 10.4 s of it). The stream runs those same windows incrementally: each active window
carries the network's state (see ``_stream_core``), so a new 80 ms frame costs one network step per
active window (usually two, run as one batch) instead of re-running ~20 s of audio. Runs in float32.
"""
from __future__ import annotations

import numpy as np
import soxr
import torch

from srota_turn._stream_core import FRAME, WindowState, step_windows
from srota_turn.encoder import SAMPLE_RATE
from srota_turn.model import TurnModel


def _as_chunk(x: np.ndarray | None, name: str) -> np.ndarray | None:
    if x is None:
        return None
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D mono chunk, got shape {arr.shape}")
    return arr


class SrotaTurnStream:
    """Stateful, causal scorer for one two-channel call. Create with ``SrotaTurn.stream()``."""

    def __init__(self, model: TurnModel, device: torch.device, window_frames: int, context_frames: int,
                 sample_rate: int = SAMPLE_RATE, resample_quality: str = "LQ") -> None:
        """window_frames / context_frames: ``predict``'s window plan in frames (multiples of 13).
        resample_quality: soxr quality when sample_rate != 16 kHz. The resampler holds back audio for its
        filter, which adds latency: about 8 ms for "LQ" (8 -> 16 kHz), 46 ms for "MQ", 86 ms for "HQ"."""
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if window_frames <= context_frames:
            raise ValueError("window must be longer than its warm-up context")
        self.model = model.eval()
        self.device = device
        self.sample_rate = int(sample_rate)
        self.resample_quality = resample_quality
        self.fps = float(model.fps)
        self.window_frames = int(window_frames)
        self.context_frames = int(context_frames)
        self._stride = self.window_frames - self.context_frames
        self.reset()

    @property
    def frames(self) -> int:
        """Frames scored so far (frame k ends at (k + 1) * 80 ms)."""
        return self._t

    def reset(self) -> None:
        """Forget the call: the next push starts a new stream at t = 0."""
        self._t = 0
        self._pending = [np.zeros(0, np.float32), np.zeros(0, np.float32)]
        self._resamplers = None
        if self.sample_rate != SAMPLE_RATE:
            self._resamplers = [soxr.ResampleStream(self.sample_rate, SAMPLE_RATE, 1, dtype="float32",
                                                    quality=self.resample_quality) for _ in range(2)]
        self._windows: list[tuple[int, WindowState]] = []  # (start frame, state), oldest first
        self._next_start = 0

    @torch.no_grad()
    def push(self, user: np.ndarray | None, agent: np.ndarray | None = None, *, silence_agent: bool = False):
        """Add audio and score every frame that both channels now cover.

        user / agent: 1-D float chunks at ``sample_rate`` (channel 0 / channel 1). Either may be None or
        shorter than the other; audio is buffered until both channels reach a frame boundary.
        silence_agent=True treats the agent channel as silent for this chunk (pass agent=None).
        Returns a TurnPrediction for the new frames only (possibly zero frames).
        """
        self._ingest(user, agent, silence_agent, resample=True)
        return self._score_pending()

    @torch.no_grad()
    def peek(self, user: np.ndarray | None, agent: np.ndarray | None = None, *, silence_agent: bool = False):
        """Score audio speculatively: same result as ``push``, but the stream's state is left unchanged.

        Use it for the newest frames whose audio may still change (e.g. agent playback that is reported
        a little late), then ``push`` the final audio once it has settled. 16 kHz input only.
        """
        if self._resamplers is not None:
            raise ValueError("peek needs 16 kHz input (the resampler's state cannot be rewound)")
        saved = (self._t, list(self._pending), [(s, w, w.snapshot()) for s, w in self._windows], self._next_start)
        try:
            self._ingest(user, agent, silence_agent, resample=False)
            return self._score_pending()
        finally:
            self._t, self._pending, windows, self._next_start = saved
            for _, w, snap in windows:
                w.restore(snap)
            self._windows = [(s, w) for s, w, _ in windows]

    # ------------------------------------------------------------------ internals

    def _ingest(self, user, agent, silence_agent: bool, resample: bool) -> None:
        u, a = _as_chunk(user, "user"), _as_chunk(agent, "agent")
        if silence_agent:
            if a is not None:
                raise ValueError("pass agent=None with silence_agent=True")
            a = np.zeros(0 if u is None else len(u), np.float32)
        for ch, x in enumerate((u, a)):
            if x is not None and len(x):
                if resample and self._resamplers is not None:
                    x = self._resamplers[ch].resample_chunk(x)
                self._pending[ch] = np.concatenate([self._pending[ch], x.astype(np.float32, copy=False)])

    def _score_pending(self):
        from srota_turn.inference import TurnPrediction

        n = min(len(p) for p in self._pending) // FRAME
        t0 = self._t
        eot = np.zeros((2, n), np.float32)
        itr = np.zeros((2, n), np.float32)
        if n:
            wav = torch.from_numpy(np.stack([p[: n * FRAME] for p in self._pending])).to(self.device)
            self._pending = [p[n * FRAME :] for p in self._pending]
            self._advance(wav, n, eot, itr)
        times = (np.arange(t0 + 1, t0 + n + 1, dtype=np.float64) / self.fps).astype(np.float32)
        return TurnPrediction(eot=eot, int=itr, fps=self.fps, times=times)

    def _keep_start(self, start: int) -> int:
        return 0 if start == 0 else start + self.context_frames

    def _advance(self, wav: torch.Tensor, n: int, eot: np.ndarray, itr: np.ndarray) -> None:
        """Run frames t0..t0+n-1 through every active window, in segments between window events."""
        done = 0
        while done < n:
            t = self._t
            if t == self._next_start:  # a new window opens here
                self._windows.append((t, WindowState(self.model, self.device)))
                self._next_start += self._stride
            events = [self._next_start] + [s + self.window_frames for s, _ in self._windows]
            seg = min(n - done, min(e for e in events if e > t) - t)
            audio = wav[:, done * FRAME : (done + seg) * FRAME]
            outs = step_windows(self.model, [w for _, w in self._windows], audio)  # one batched step
            for (s, _), (e, i) in zip(self._windows, outs):
                if self._keep_start(s) <= t < s + self.window_frames:  # this window owns these frames
                    eot[:, done : done + seg], itr[:, done : done + seg] = e, i
            done += seg
            self._t += seg
            self._windows = [(s, w) for s, w in self._windows if s + self.window_frames > self._t]
