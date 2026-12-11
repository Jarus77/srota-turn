"""Strictly causal wrapper around the Qwen3-ASR-0.6B audio encoder.

Re-implements the official audio tower (``qwen_asr`` package,
``Qwen3ASRAudioEncoder``) with state-dict compatible module names, so the
original weights load unchanged from ``model.safetensors``.

Structure of the stock encoder (kept as is):
  Whisper-style 128-bin log-mel (10 ms hop) -> split into 1 s chunks of 100 mel
  frames -> per chunk 3x Conv2d(k=3, s=2, p=1) + GELU -> 13 frames per chunk ->
  linear -> per-chunk sinusoidal positions 0..12 -> 18 pre-LN transformer layers
  -> LayerNorm -> proj1 -> GELU -> proj2 (1024-d).

Stock output frame ``j`` of chunk ``c`` covers mel frames
``[100c + 8j, 100c + min(8j + 8, 100))``: 13 Hz on average but NON-uniform
(12 frames of 80 ms + one of 40 ms per second).

``causal=True`` makes output frame ``t`` depend only on audio up to the END of
frame ``t`` (TurnBench v2 rule):
  * mel: left-aligned STFT (``center=False`` with 240 zero samples on the left),
    so mel frame ``m`` uses samples ``[160m - 240, 160m + 160)`` only, and the
    Whisper "global max - 8" floor becomes a running (cumulative) max.
  * conv stack: chunks become 104 mel frames (13 x 8) instead of 100, so every
    chunk yields 13 complete, uniform 80 ms frames (12.5 Hz, frame ``t`` covers
    ``[1280t, 1280t + 1280)`` samples) with the same per-chunk positions 0..12.
    The stride-2 kernels see ``[2i-1, 2i+1]``, so level-3 frame ``j`` reads mel
    ``[8j-7, 8j+7]``: never past the end of its own frame. The left padding is
    the chunk-start zero padding the model was trained with; right padding is
    only ever read by an incomplete trailing frame, and causal mode emits only
    COMPLETE frames, so no output sees zero-padded "future".
  * attention: lower-triangular mask, optionally limited to the
    ``left_context_frames`` most recent past frames.
``causal=False`` reproduces the official non-causal behaviour (centred STFT,
global max, bidirectional attention inside 8 s windows).
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, fields
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
N_FFT = 400
HOP = 160
LOG_DYNAMIC_RANGE = 8.0
CONV_STRIDE = 8  # three stride-2 convolutions
DEFAULT_REPO = "Qwen/Qwen3-ASR-0.6B"
WEIGHT_PREFIX = "thinker.audio_tower."


@dataclass(frozen=True)
class EncoderConfig:
    """Subset of ``thinker_config.audio_config`` that defines the architecture."""

    num_mel_bins: int = 128
    d_model: int = 896
    encoder_layers: int = 18
    encoder_attention_heads: int = 14
    encoder_ffn_dim: int = 3584
    downsample_hidden_size: int = 480
    output_dim: int = 1024
    n_window: int = 50
    n_window_infer: int = 800

    @classmethod
    def from_dict(cls, cfg: dict) -> "EncoderConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in cfg.items() if k in names})

    @property
    def chunk_mel_frames(self) -> int:
        return 2 * self.n_window

    @property
    def frames_per_chunk(self) -> int:
        return _conv_out_len(self.chunk_mel_frames)

    @property
    def causal_chunk_mel_frames(self) -> int:
        return self.frames_per_chunk * CONV_STRIDE

    @property
    def attn_window_frames(self) -> int:
        return self.frames_per_chunk * (self.n_window_infer // self.chunk_mel_frames)


# ----------------------------------------------------------------------------- frame arithmetic


def _conv_out_len(n: int) -> int:
    """Length after three (k=3, s=2, p=1) convolutions (ceil-halving)."""
    for _ in range(3):
        n = (n - 1) // 2 + 1 if n > 0 else 0
    return n


def num_mel_frames(num_samples: int) -> int:
    """Mel frames for ``num_samples`` at 10 ms hop (same count in both modes)."""
    return max(num_samples, 0) // HOP


def num_output_frames(num_samples: int, causal: bool = True, cfg: EncoderConfig = EncoderConfig()) -> int:
    """Encoder output frames for ``num_samples`` of 16 kHz audio.

    Causal mode counts complete uniform 80 ms frames (``samples // 1280``);
    non-causal mode matches the official ``_get_feat_extract_output_lengths``.
    """
    mel = num_mel_frames(num_samples)
    if causal:
        return mel // CONV_STRIDE
    full, rem = divmod(mel, cfg.chunk_mel_frames)
    return full * cfg.frames_per_chunk + _conv_out_len(rem)


def frame_end_samples(num_frames: int, causal: bool = True, cfg: EncoderConfig = EncoderConfig()) -> Tensor:
    """Exclusive end sample of each output frame (the last audio it may depend on)."""
    t = torch.arange(num_frames)
    if causal:
        return (t + 1) * CONV_STRIDE * HOP
    chunk, j = t // cfg.frames_per_chunk, t % cfg.frames_per_chunk
    mel_end = chunk * cfg.chunk_mel_frames + torch.clamp((j + 1) * CONV_STRIDE, max=cfg.chunk_mel_frames)
    return mel_end * HOP


# ----------------------------------------------------------------------------- log-mel features


def _hz_to_mel(freq: Tensor) -> Tensor:
    """Slaney mel scale (as librosa / transformers ``mel_scale="slaney"``)."""
    min_log_hz, min_log_mel, logstep = 1000.0, 15.0, 27.0 / math.log(6.4)
    mels = 3.0 * freq / 200.0
    log_region = freq >= min_log_hz
    return torch.where(log_region, min_log_mel + torch.log(freq / min_log_hz) * logstep, mels)


def _mel_to_hz(mels: Tensor) -> Tensor:
    min_log_hz, min_log_mel, logstep = 1000.0, 15.0, math.log(6.4) / 27.0
    freq = 200.0 * mels / 3.0
    log_region = mels >= min_log_mel
    return torch.where(log_region, min_log_hz * torch.exp(logstep * (mels - min_log_mel)), freq)


def mel_filter_bank(n_mels: int, n_fft: int = N_FFT, sr: int = SAMPLE_RATE) -> Tensor:
    """Slaney-normalised triangular filters ``[n_mels, n_fft // 2 + 1]`` (Whisper's)."""
    fft_freqs = torch.linspace(0, sr / 2, n_fft // 2 + 1, dtype=torch.float64)
    mel_pts = torch.linspace(_hz_to_mel(torch.tensor(0.0, dtype=torch.float64)).item(),
                             _hz_to_mel(torch.tensor(sr / 2, dtype=torch.float64)).item(),
                             n_mels + 2, dtype=torch.float64)
    filt_freqs = _mel_to_hz(mel_pts)
    diff = filt_freqs[1:] - filt_freqs[:-1]
    slopes = filt_freqs[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    fb = torch.clamp(torch.minimum(down, up), min=0.0)
    enorm = 2.0 / (filt_freqs[2 : n_mels + 2] - filt_freqs[:n_mels])
    return (fb * enorm[None, :]).T.to(torch.float32)


class LogMel(nn.Module):
    """128-bin Whisper log-mel; ``causal`` selects left-aligned STFT + running max."""

    def __init__(self, n_mels: int) -> None:
        super().__init__()
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)
        self.register_buffer("filters", mel_filter_bank(n_mels), persistent=False)

    def forward(self, wav: Tensor, causal: bool) -> Tensor:
        """``wav [B, N]`` -> ``[B, n_mels, N // HOP]`` (float32)."""
        with torch.autocast(device_type=wav.device.type, enabled=False):
            wav = wav.float()
            if causal:
                spec = torch.stft(F.pad(wav, (N_FFT - HOP, 0)), N_FFT, HOP, window=self.window,
                                  center=False, return_complex=True)
            else:
                spec = torch.stft(wav, N_FFT, HOP, window=self.window, return_complex=True)[..., :-1]
            log_spec = torch.clamp(self.filters @ spec.abs() ** 2, min=1e-10).log10()
            frame_max = log_spec.amax(dim=1, keepdim=True)  # [B, 1, T]
            if causal:
                floor = torch.cummax(frame_max, dim=-1).values
            else:
                floor = frame_max.amax(dim=-1, keepdim=True)
            return (torch.maximum(log_spec, floor - LOG_DYNAMIC_RANGE) + 4.0) / 4.0


# ----------------------------------------------------------------------------- transformer blocks


def sinusoid_positions(length: int, channels: int, max_timescale: float = 10_000.0) -> Tensor:
    """Whisper/Qwen sinusoidal table ``[length, channels]`` (sin | cos halves)."""
    log_inc = math.log(max_timescale) / (channels // 2 - 1)
    inv = torch.exp(-log_inc * torch.arange(channels // 2).float())
    scaled = torch.arange(length)[:, None] * inv[None, :]
    return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=1)


class AudioAttention(nn.Module):
    def __init__(self, d_model: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        """``x [B, T, D]``, ``mask [T, T]`` bool (True = may attend)."""
        b, t, d = x.shape
        q, k, v = (p(x).view(b, t, self.heads, -1).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out_proj(out.transpose(1, 2).reshape(b, t, d))


class AudioEncoderLayer(nn.Module):
    """Pre-LN transformer block, names match ``Qwen3ASRAudioEncoderLayer``."""

    def __init__(self, cfg: EncoderConfig) -> None:
        super().__init__()
        self.self_attn = AudioAttention(cfg.d_model, cfg.encoder_attention_heads)
        self.self_attn_layer_norm = nn.LayerNorm(cfg.d_model)
        self.fc1 = nn.Linear(cfg.d_model, cfg.encoder_ffn_dim)
        self.fc2 = nn.Linear(cfg.encoder_ffn_dim, cfg.d_model)
        self.final_layer_norm = nn.LayerNorm(cfg.d_model)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        x = x + self.self_attn(self.self_attn_layer_norm(x), mask)
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


def attention_mask(num_frames: int, causal: bool, left_context_frames: int | None,
                   window: int, device: torch.device | None = None) -> Tensor:
    """Bool ``[T, T]`` mask. Causal: ``i - L <= j <= i``; else block-diagonal ``window``."""
    i = torch.arange(num_frames, device=device)[:, None]
    j = torch.arange(num_frames, device=device)[None, :]
    if not causal:
        return (i // window) == (j // window)
    mask = j <= i
    if left_context_frames is not None:
        mask = mask & (i - j <= left_context_frames)
    return mask


# ----------------------------------------------------------------------------- encoder


class CausalAudioEncoder(nn.Module):
    """Qwen3-ASR audio tower with a strictly causal mode.

    ``forward(wav [B, samples] float32 @ 16 kHz) -> [B, T, output_dim]`` with
    ``T = num_output_frames(samples, causal)``. In causal mode right-padding a
    batch never changes the valid (earlier) frames.
    """

    def __init__(self, cfg: EncoderConfig = EncoderConfig(), causal: bool = True,
                 left_context_frames: int | None = None, gradient_checkpointing: bool = False) -> None:
        super().__init__()
        if left_context_frames is not None and left_context_frames < 0:
            raise ValueError(f"left_context_frames must be >= 0 or None, got {left_context_frames}")
        self.cfg = cfg
        self.causal = causal
        self.left_context_frames = left_context_frames
        self.gradient_checkpointing = gradient_checkpointing
        self.mel = LogMel(cfg.num_mel_bins)
        h = cfg.downsample_hidden_size
        self.conv2d1 = nn.Conv2d(1, h, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(h, h, 3, 2, padding=1)
        self.conv2d3 = nn.Conv2d(h, h, 3, 2, padding=1)
        self.conv_out = nn.Linear(h * _conv_out_len(cfg.num_mel_bins), cfg.d_model, bias=False)
        pos = sinusoid_positions(cfg.frames_per_chunk, cfg.d_model)
        self.register_buffer("positional_embedding", pos, persistent=False)
        self.layers = nn.ModuleList(AudioEncoderLayer(cfg) for _ in range(cfg.encoder_layers))
        self.ln_post = nn.LayerNorm(cfg.d_model)
        self.proj1 = nn.Linear(cfg.d_model, cfg.d_model)
        self.proj2 = nn.Linear(cfg.d_model, cfg.output_dim)

    @property
    def frame_rate_hz(self) -> float:
        """12.5 Hz (uniform) when causal; 13.0 Hz average (non-uniform) otherwise."""
        chunk = self.cfg.causal_chunk_mel_frames if self.causal else self.cfg.chunk_mel_frames
        return self.cfg.frames_per_chunk * SAMPLE_RATE / (HOP * chunk)

    @property
    def output_dim(self) -> int:
        return self.cfg.output_dim

    def num_frames(self, num_samples: int) -> int:
        return num_output_frames(num_samples, self.causal, self.cfg)

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = enabled

    def downsample(self, mel: Tensor) -> Tensor:
        """``mel [B, F, M]`` -> per-chunk conv embeddings ``[B, chunks * 13, D]``."""
        b, f, m = mel.shape
        chunk = self.cfg.causal_chunk_mel_frames if self.causal else self.cfg.chunk_mel_frames
        n_chunks = -(-m // chunk)
        mel = F.pad(mel, (0, n_chunks * chunk - m))  # zero tail (official pad_sequence)
        x = mel.view(b, f, n_chunks, chunk).permute(0, 2, 1, 3).reshape(b * n_chunks, 1, f, chunk)
        x = F.gelu(self.conv2d1(x))
        x = F.gelu(self.conv2d2(x))
        x = F.gelu(self.conv2d3(x))
        bc, c, fr, t = x.shape
        x = self.conv_out(x.permute(0, 3, 1, 2).reshape(bc, t, c * fr))
        x = x + self.positional_embedding[:t].to(x.dtype)
        return x.reshape(b, n_chunks * t, -1)

    def encode_mel(self, mel: Tensor, num_samples: int) -> Tensor:
        """Run conv stack + transformer on precomputed log-mel ``[B, F, M]``."""
        n_out = self.num_frames(num_samples)
        if n_out == 0:
            return mel.new_zeros(mel.shape[0], 0, self.output_dim)
        x = self.downsample(mel)[:, :n_out]
        mask = attention_mask(n_out, self.causal, self.left_context_frames,
                              self.cfg.attn_window_frames, device=x.device)
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(layer, x, mask, use_reentrant=False)
            else:
                x = layer(x, mask)
        return self.proj2(F.gelu(self.proj1(self.ln_post(x))))

    def forward(self, wav: Tensor) -> Tensor:
        if wav.dim() != 2:
            raise ValueError(f"expected wav [B, samples], got shape {tuple(wav.shape)}")
        if not self.causal and wav.shape[1] <= N_FFT // 2:
            raise ValueError("non-causal mode needs > 200 samples (reflect padding)")
        mel = self.mel(wav, self.causal)
        return self.encode_mel(mel, wav.shape[1])

    @classmethod
    def from_pretrained(cls, repo_or_path: str = DEFAULT_REPO, causal: bool = True,
                        left_context_frames: int | None = None,
                        gradient_checkpointing: bool = False) -> "CausalAudioEncoder":
        """Build from an HF repo id or local dir holding ``config.json`` + ``model.safetensors`` (or sharded files)."""
        config_path, weights_paths = _resolve_files(repo_or_path)
        cfg = EncoderConfig.from_dict(_audio_config(config_path))
        model = cls(cfg, causal, left_context_frames, gradient_checkpointing)
        missing, unexpected = model.load_state_dict(_load_audio_weights(weights_paths), strict=False)
        if missing or unexpected:
            raise RuntimeError(f"weight mismatch: missing={missing} unexpected={unexpected}")
        n_params = sum(p.numel() for p in model.parameters())
        logger.info("loaded Qwen3-ASR audio encoder from %s (%.1fM params, causal=%s)",
                    repo_or_path, n_params / 1e6, causal)
        return model


# ----------------------------------------------------------------------------- loading helpers


def _resolve_files(repo_or_path: str) -> tuple[Path, list[Path]]:
    """(config.json, weight files holding the audio tower). Handles single-file and sharded checkpoints
    (model.safetensors.index.json, as in Qwen3-ASR-1.7B): only the shards with audio-tower tensors are fetched."""
    local = Path(repo_or_path)
    if local.is_dir():
        config = local / "config.json"
        if not config.is_file():
            raise FileNotFoundError(f"{config} not found")
        index = local / "model.safetensors.index.json"
        if index.is_file():
            return config, [local / f for f in _audio_shards(index)]
        single = local / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"{single} not found")
        return config, [single]
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    config = Path(hf_hub_download(repo_or_path, "config.json"))
    try:
        index = Path(hf_hub_download(repo_or_path, "model.safetensors.index.json"))
    except EntryNotFoundError:
        return config, [Path(hf_hub_download(repo_or_path, "model.safetensors"))]
    return config, [Path(hf_hub_download(repo_or_path, f)) for f in _audio_shards(index)]


def _audio_shards(index_path: Path) -> list[str]:
    weight_map = json.loads(Path(index_path).read_text())["weight_map"]
    shards = sorted({f for k, f in weight_map.items() if k.startswith(WEIGHT_PREFIX)})
    if not shards:
        raise KeyError(f"no tensors with prefix {WEIGHT_PREFIX!r} in {index_path}")
    return shards


def _audio_config(config_path: Path) -> dict:
    raw = json.loads(config_path.read_text())
    audio = raw.get("thinker_config", raw).get("audio_config")
    if audio is None:
        raise KeyError(f"no thinker_config.audio_config in {config_path}")
    return audio


def _load_audio_weights(weights_paths: Path | list[Path]) -> dict[str, Tensor]:
    """Read only ``thinker.audio_tower.*`` tensors (as float32) from one or more safetensors files, prefix stripped."""
    from safetensors import safe_open

    paths = [weights_paths] if isinstance(weights_paths, (str, Path)) else list(weights_paths)
    out: dict[str, Tensor] = {}
    for path in paths:
        with safe_open(str(path), framework="pt") as fh:
            for key in fh.keys():
                if key.startswith(WEIGHT_PREFIX):
                    out[key[len(WEIGHT_PREFIX):]] = fh.get_tensor(key).float()
    if not out:
        raise KeyError(f"no tensors with prefix {WEIGHT_PREFIX!r} in {paths}")
    return out
