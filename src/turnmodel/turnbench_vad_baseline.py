"""Hand-set Silero-VAD heuristic for TurnBench v2, used only to validate the
evaluation pipeline end to end (turnmodel.turnbench_eval). Nothing is fitted:
the benchmark data is evaluation-only, so every constant below is a prior.

Per channel, Silero VAD runs on 512-sample windows at 16 kHz (31.25 Hz) and is
mapped causally onto a 50 Hz grid: 50 Hz frame i (ending at (i + 1) * 20 ms)
takes the latest Silero window that ends by then. All features are causal.

EOT (speaker s):  gate on s being silent now, then rises with s's silence since
                  its own last speech, plus a small bump when the other channel
                  carries sub-threshold activity (pre-reply breath / onset).
INT (speaker s):  gate on s speaking now while the other was speaking at s's
                  onset, then rises with the overlap duration and s's speech
                  confidence over the current run.
"""

from __future__ import annotations

import logging

import numpy as np
import soxr
import torch

from turnmodel.turnbench_eval import Prediction

logger = logging.getLogger(__name__)

FPS = 50.0
VAD_SR = 16_000
VAD_WINDOW = 512
VOICED = 0.5
CAP_S = 10.0
# EOT shape: silence time constant, weight of the other-channel cue.
EOT_TAU_S = 0.4
EOT_OTHER_WEIGHT = 0.25
EOT_OTHER_WINDOW_S = 0.2
# INT shape: logistic over overlap duration, weight of own run confidence.
INT_MID_S = 0.3
INT_SLOPE_S = 0.1
INT_OTHER_WINDOW_S = 0.5


def silero_probs(model: torch.nn.Module, ch1: np.ndarray, ch2: np.ndarray) -> np.ndarray:
    """(2, n_windows) Silero speech probabilities, both channels batched (16 kHz
    input). audio_forward resets the recurrent state, so channels never leak."""
    n = max(len(ch1), len(ch2))
    batch = np.zeros((2, n), dtype=np.float32)
    batch[0, : len(ch1)], batch[1, : len(ch2)] = ch1, ch2
    with torch.inference_mode():
        probs = model.audio_forward(torch.from_numpy(batch), VAD_SR)
    return probs.numpy().astype(np.float64)


def to_frame_grid(window_probs: np.ndarray, n_frames: int, fps: float = FPS) -> np.ndarray:
    """Causal resampling: frame i takes the last VAD window ending by (i + 1) / fps;
    frames before the first window ends get 0."""
    ends = np.arange(1, n_frames + 1) / fps
    index = np.floor(ends * VAD_SR / VAD_WINDOW + 1e-9).astype(int) - 1
    index = np.minimum(index, window_probs.shape[-1] - 1)
    out = np.where(index >= 0, window_probs[..., np.maximum(index, 0)], 0.0)
    return out


def trailing_mean(values: np.ndarray, n: int) -> np.ndarray:
    """Mean over the last `n` frames up to and including each frame."""
    cumsum = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
    end = np.arange(1, len(values) + 1)
    return (cumsum[end] - cumsum[np.maximum(end - n, 0)]) / np.minimum(end, n)


def time_since_voiced(voiced: np.ndarray, fps: float = FPS) -> np.ndarray:
    """Seconds since the last voiced frame (0 while voiced, CAP_S if never)."""
    index = np.arange(len(voiced))
    last = np.maximum.accumulate(np.where(voiced, index, -1))
    return np.where(last >= 0, np.minimum((index - last) / fps, CAP_S), CAP_S)


def current_run(voiced: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(run start index, run length in frames) of the voiced run containing each
    frame; length 0 when unvoiced."""
    index = np.arange(len(voiced))
    last_unvoiced = np.maximum.accumulate(np.where(~voiced, index, -1))
    start = last_unvoiced + 1
    return start, np.where(voiced, index - last_unvoiced, 0)


def eot_scores(own: np.ndarray, other: np.ndarray, fps: float = FPS) -> np.ndarray:
    """P(own turn ending) per frame from both channels' VAD probabilities."""
    silence = time_since_voiced(own > VOICED, fps)
    rising = 1.0 - np.exp(-silence / EOT_TAU_S)
    other_recent = trailing_mean(other, max(1, int(EOT_OTHER_WINDOW_S * fps)))
    other_cue = np.clip(other_recent / VOICED, 0.0, 1.0)
    gate = 1.0 - own
    return gate * ((1.0 - EOT_OTHER_WEIGHT) * rising + EOT_OTHER_WEIGHT * other_cue)


def int_scores(own: np.ndarray, other: np.ndarray, fps: float = FPS) -> np.ndarray:
    """P(own speaker taking the floor) per frame: overlap-driven."""
    voiced = own > VOICED
    start, run_frames = current_run(voiced)
    other_active = trailing_mean((other > VOICED).astype(np.float64), max(1, int(INT_OTHER_WINDOW_S * fps)))
    other_at_onset = other_active[np.clip(start, 0, len(own) - 1)]
    overlap_s = run_frames / fps
    grows = 1.0 / (1.0 + np.exp(-(overlap_s - INT_MID_S) / INT_SLOPE_S))
    cumprob = np.concatenate(([0.0], np.cumsum(own)))
    index = np.arange(len(own))
    run_conf = (cumprob[index + 1] - cumprob[start]) / np.maximum(index + 1 - start, 1)
    gate = np.where(voiced, np.maximum(other_at_onset, other_active), 0.0)
    return gate * grows * (0.5 + 0.5 * run_conf)


class VadBaseline:
    """Predictor (turnmodel.turnbench_eval.Predictor) from Silero VAD heuristics."""

    def __init__(self, fps: float = FPS) -> None:
        from silero_vad import load_silero_vad

        self.fps = fps
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        self.model = load_silero_vad()

    def __call__(self, ch1: np.ndarray, ch2: np.ndarray, sr: int) -> Prediction:
        if sr != VAD_SR:
            ch1, ch2 = (soxr.resample(ch, sr, VAD_SR).astype(np.float32) for ch in (ch1, ch2))
        n_frames = int(np.floor(max(len(ch1), len(ch2)) / VAD_SR * self.fps))
        vad = to_frame_grid(silero_probs(self.model, ch1, ch2), n_frames, self.fps)
        p1, p2 = vad[0], vad[1]
        return Prediction(
            fps=self.fps,
            eot={1: eot_scores(p1, p2, self.fps), 2: eot_scores(p2, p1, self.fps)},
            int={1: int_scores(p1, p2, self.fps), 2: int_scores(p2, p1, self.fps)},
        )
