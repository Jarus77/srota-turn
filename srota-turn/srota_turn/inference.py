"""Srota-Turn inference: load the released weights and predict turn-taking probabilities on 12.5 Hz frames.

    from srota_turn import SrotaTurn

    model = SrotaTurn.from_pretrained("Suraj527/srota-turn")   # or a local dir with config.json + model.safetensors
    out = model.predict(ch_a, ch_b, sample_rate=16000)
    out.eot[0], out.int[0]      # channel A: P(A's turn is ending), P(A is taking the floor)
    out.eot[1], out.int[1]      # channel B
    out.times                   # end time (s) of each frame; frame k only used audio up to times[k]

Voice-agent convention: channel 0 = user (microphone), channel 1 = agent (TTS playback). The user's
end-of-turn probability is then ``out.eot[0]`` (``out.user_eot``) and a real user barge-in, as opposed to
a backchannel ("mm-hm") while the agent talks, is ``out.int[0]`` (``out.user_int``).

Long audio is cut into overlapping windows exactly as in TurnBench evaluation (20 s windows with 10 s of
warm-up context, bf16 autocast on CUDA), so the defaults reproduce the published scores. Every output
is causal: a frame depends only on audio up to the end of that frame.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soxr
import torch

from srota_turn.encoder import CausalAudioEncoder, EncoderConfig, audio_config
from srota_turn.model import FusionConfig, TurnModel

SAMPLE_RATE = 16_000
ALIGN_FRAMES = 13  # encoder causal chunk: 13 frames x 80 ms = 1.04 s; window starts must be multiples
CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"
SUPPORTED_FORMAT = 1
DEFAULT_WINDOW_S = 20.0
DEFAULT_CONTEXT_S = 10.0
DEFAULT_BATCH_WINDOWS = 8


@dataclass(frozen=True)
class TurnPrediction:
    """Per-frame probabilities. ``eot`` and ``int`` are float32 ``[2, T]`` (row = channel)."""

    eot: np.ndarray
    int: np.ndarray
    fps: float
    times: np.ndarray  # [T] frame end times in seconds

    @property
    def user_eot(self) -> np.ndarray:
        """Voice-agent convention (channel 0 = user): P(the user's turn is ending)."""
        return self.eot[0]

    @property
    def user_int(self) -> np.ndarray:
        """Voice-agent convention (channel 0 = user): P(the user is really taking the floor)."""
        return self.int[0]

    def __len__(self) -> int:
        return int(self.times.shape[0])


# ---------------------------------------------------------------------------- windowing (as turnmodel.infer)


@dataclass(frozen=True)
class _Window:
    start: int  # first frame fed to the model
    keep: int  # first frame whose output is kept
    end: int  # exclusive end frame


def _window_plan(n_frames: int, window_frames: int, context_frames: int, align: int = ALIGN_FRAMES) -> list[_Window]:
    """Overlapping, chunk-aligned windows covering [0, n_frames); kept spans tile the range exactly."""
    if window_frames % align or context_frames % align:
        raise ValueError(f"window/context frames must be multiples of {align}")
    if window_frames <= context_frames:
        raise ValueError("window must be longer than its warm-up context")
    plan, start = [], 0
    while True:
        end = min(start + window_frames, n_frames)
        plan.append(_Window(start, 0 if start == 0 else start + context_frames, end))
        if end >= n_frames:
            return plan
        start += window_frames - context_frames


def _to_frames(seconds: float, fps: float, align: int, rounding: str) -> int:
    chunks = seconds * fps / align
    return align * max(1, math.ceil(chunks - 1e-9) if rounding == "ceil" else round(chunks))


def _as_mono(x: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D mono signal, got shape {arr.shape}")
    return arr


def _stack_channels(ch0: np.ndarray, ch1: np.ndarray, sr: int) -> np.ndarray:
    """Two mono channels -> float32 [2, S] at 16 kHz (shorter channel zero-padded)."""
    chans = [ch0, ch1]
    if sr != SAMPLE_RATE:
        chans = [soxr.resample(c, sr, SAMPLE_RATE, quality="HQ").astype(np.float32) for c in chans]
    out = np.zeros((2, max(len(c) for c in chans)), dtype=np.float32)
    for i, c in enumerate(chans):
        out[i, : len(c)] = c
    return out


# ---------------------------------------------------------------------------- model wrapper


def _resolve(repo_id_or_dir: str | Path, revision: str | None) -> tuple[Path, Path]:
    local = Path(repo_id_or_dir)
    if local.is_dir():
        files = (local / CONFIG_NAME, local / WEIGHTS_NAME)
        for f in files:
            if not f.is_file():
                raise FileNotFoundError(f"{f} not found")
        return files
    from huggingface_hub import hf_hub_download

    repo = str(repo_id_or_dir)
    return (Path(hf_hub_download(repo, CONFIG_NAME, revision=revision)),
            Path(hf_hub_download(repo, WEIGHTS_NAME, revision=revision)))


def build_model(config: dict) -> TurnModel:
    """Untrained network skeleton for a release ``config.json`` dict (no base-model download)."""
    version = config.get("format_version")
    if version != SUPPORTED_FORMAT:
        raise ValueError(f"unsupported Srota-Turn format_version {version!r} (expected {SUPPORTED_FORMAT})")
    enc_cfg = EncoderConfig.from_dict(audio_config(config["encoder_config"]))
    encoder = CausalAudioEncoder(enc_cfg, causal=True, left_context_frames=config.get("encoder_left_context_frames"))
    return TurnModel(encoder, FusionConfig(**config["fusion"]))


def _quantize_int8(model: TurnModel) -> TurnModel:
    """Dynamic int8 quantization of every nn.Linear (weights int8, activations quantized per call)."""
    import platform
    import warnings

    engines = torch.backends.quantized.supported_engines
    preferred = "qnnpack" if platform.machine().lower() in ("arm64", "aarch64") else "fbgemm"
    engine = preferred if preferred in engines else next((e for e in ("x86", "fbgemm", "qnnpack") if e in engines), None)
    if engine is None:
        raise RuntimeError(f"this PyTorch build has no int8 CPU engine (supported: {engines})")
    torch.backends.quantized.engine = engine
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # torch.ao dynamic quantization is deprecated but still supported
        return torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)


class SrotaTurn:
    """Causal two-channel turn-taking model (end of turn + interruption vs backchannel per speaker)."""

    def __init__(self, model: TurnModel, config: dict, device: torch.device, amp: bool = True,
                 batch_windows: int = DEFAULT_BATCH_WINDOWS, quantize: str | None = None) -> None:
        self.model = model.eval()
        self.config = config
        self.device = device
        self.amp = amp
        self.batch_windows = max(1, int(batch_windows))
        self.quantize = quantize

    @property
    def fps(self) -> float:
        return float(self.model.fps)

    @classmethod
    def from_pretrained(cls, repo_id_or_dir: str | Path, device: str | torch.device | None = None,
                        amp: bool = True, batch_windows: int = DEFAULT_BATCH_WINDOWS,
                        revision: str | None = None, quantize: str | None = None) -> "SrotaTurn":
        """Load from a Hugging Face repo id or a local directory holding config.json + model.safetensors.

        device: default "cuda" if available, else "cpu". amp: bf16 autocast on CUDA (as in evaluation);
        ignored on other devices, which run float32. batch_windows: windows per forward pass.
        quantize: None (float32) or "int8" (CPU only): int8 weights for every Linear layer, about twice as
        fast on CPU, with slightly different scores (see the model card for its TurnBench numbers)."""
        from safetensors.torch import load_file

        config_path, weights_path = _resolve(repo_id_or_dir, revision)
        config = json.loads(config_path.read_text())
        if quantize not in (None, "int8"):
            raise ValueError(f"quantize must be None or 'int8', got {quantize!r}")
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if quantize and dev.type != "cpu":
            raise ValueError("quantize='int8' runs on CPU only")
        model = build_model(config)
        model.load_state_dict(load_file(str(weights_path)), strict=True)
        model = model.to(dev)
        if quantize == "int8":
            model = _quantize_int8(model.eval())
        return cls(model, config, dev, amp=amp, batch_windows=batch_windows, quantize=quantize)

    def stream(self, sample_rate: int = SAMPLE_RATE, window_s: float = DEFAULT_WINDOW_S,
               context_s: float = DEFAULT_CONTEXT_S, resample_quality: str = "LQ") -> "SrotaTurnStream":
        """A live scorer for one call: push audio as it arrives, get probabilities for the new frames only.
        Outputs equal ``predict`` with the same window_s / context_s; each push costs only the new audio.
        See streaming.py."""
        from srota_turn.streaming import SrotaTurnStream

        win = _to_frames(window_s, self.model.fps, ALIGN_FRAMES, "round")
        ctx = _to_frames(context_s, self.model.fps, ALIGN_FRAMES, "ceil")
        return SrotaTurnStream(self.model, self.device, win, ctx, sample_rate=sample_rate,
                               resample_quality=resample_quality)

    @torch.no_grad()
    def predict(self, ch_a: np.ndarray, ch_b: np.ndarray | None = None, sample_rate: int = SAMPLE_RATE,
                window_s: float = DEFAULT_WINDOW_S, context_s: float = DEFAULT_CONTEXT_S) -> TurnPrediction:
        """Probabilities for a whole conversation. ch_a / ch_b: 1-D float waveforms (one speaker each,
        any sample rate; resampled to 16 kHz). Missing ch_b = silence. Output length is
        floor(duration_16k_samples / 1280) frames at 12.5 Hz."""
        a = _as_mono(ch_a, "ch_a")
        b = np.zeros_like(a) if ch_b is None else _as_mono(ch_b, "ch_b")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        wav = _stack_channels(a, b, sample_rate)
        probs = self._predict_wav(wav, window_s, context_s)
        n = probs["eot"].shape[1]
        times = (np.arange(1, n + 1, dtype=np.float64) / self.fps).astype(np.float32)
        return TurnPrediction(eot=probs["eot"], int=probs["int"], fps=self.fps, times=times)

    def _predict_wav(self, wav: np.ndarray, window_s: float, context_s: float) -> dict[str, np.ndarray]:
        """Same procedure as turnmodel.infer.predict_long (no speaking-state hint, right zero padding)."""
        hop = round(SAMPLE_RATE / self.model.fps)
        n_frames = wav.shape[1] // hop
        out = {k: np.zeros((2, n_frames), dtype=np.float32) for k in ("eot", "int")}
        if n_frames == 0:
            return out
        win = _to_frames(window_s, self.model.fps, ALIGN_FRAMES, "round")
        ctx = _to_frames(context_s, self.model.fps, ALIGN_FRAMES, "ceil")
        plan = _window_plan(n_frames, win, ctx)
        use_amp = self.amp and self.device.type == "cuda"
        step = self.batch_windows
        for i in range(0, len(plan), step):
            group = plan[i : i + step]
            length = max(w.end - w.start for w in group)
            x = np.zeros((len(group), 2, length * hop), dtype=np.float32)  # right padding: causal, harmless
            for j, w in enumerate(group):
                x[j, :, : (w.end - w.start) * hop] = wav[:, w.start * hop : w.end * hop]
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = self.model(torch.from_numpy(x).to(self.device))
            for key, dest in out.items():
                probs = torch.sigmoid(logits[key].float()).cpu().numpy()
                for j, w in enumerate(group):
                    dest[:, w.keep : w.end] = probs[j, :, w.keep - w.start : w.end - w.start]
        return out
