"""Turn model: shared causal audio encoder per channel -> causal two-channel fusion transformer -> heads.

Tokens are interleaved in time, (t0,ch0), (t0,ch1), (t1,ch0), ...; a token may attend to any token whose
frame is not later than its own (both channels of the same frame cover the same audio span, so this
stays causal) and at most `left_context_s` back. Rotary position uses the frame index.

Agent-audio hint: for channels flagged in `va_hint_mask` the audio features are replaced by an embedding
of that channel's speaking state (in production, the TTS playback state).
"""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from turnmodel.targets import N_VAP, VA_HZ


@dataclass(frozen=True)
class FusionConfig:
    d_model: int = 512
    n_layers: int = 4
    n_heads: int = 8
    ffn_mult: int = 4
    dropout: float = 0.1
    left_context_s: float = 20.0


def rope_cache(pos: torch.Tensor, dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, device=pos.device, dtype=torch.float32) / dim))
    ang = pos.float()[:, None] * inv[None, :]
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2).to(x.dtype)


class Block(nn.Module):
    def __init__(self, cfg: FusionConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.n_heads = cfg.n_heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, cfg.ffn_mult * d), nn.GELU(), nn.Linear(cfg.ffn_mult * d, d))
        self.drop = nn.Dropout(cfg.dropout)
        self.attn_dropout = cfg.dropout

    def forward(self, x: torch.Tensor, mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.n_heads, d // self.n_heads).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        p = self.attn_dropout if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.ffn(self.norm2(x)))


def causal_time_mask(n_frames: int, fps: float, left_context_s: float, device: torch.device) -> torch.Tensor:
    """Boolean [2n, 2n] mask over interleaved tokens: True where attention is allowed."""
    t = torch.arange(2 * n_frames, device=device) // 2
    diff = t[:, None] - t[None, :]
    return (diff >= 0) & (diff < max(1, int(round(left_context_s * fps))))


def hint_from_va(va: torch.Tensor, n_frames: int, fps: float) -> torch.Tensor:
    """Speaking state per model frame: fraction of the frame's 50 Hz VA that is active. [B,2,T50] -> [B,2,n]."""
    k = torch.arange(n_frames + 1, device=va.device, dtype=torch.float64)
    edges = torch.round(k / fps * VA_HZ).long().clamp(max=va.shape[-1])
    cs = F.pad(torch.cumsum(va.float(), dim=-1), (1, 0))
    width = (edges[1:] - edges[:-1]).clamp(min=1).float()
    return (cs[..., edges[1:]] - cs[..., edges[:-1]]) / width


class TurnModel(nn.Module):
    def __init__(self, encoder: nn.Module, cfg: FusionConfig = FusionConfig()) -> None:
        super().__init__()
        self.encoder, self.cfg = encoder, cfg
        self.fps = float(encoder.frame_rate_hz)
        d = cfg.d_model
        self.in_proj = nn.Sequential(nn.Linear(encoder.output_dim, d), nn.LayerNorm(d))
        self.channel_emb = nn.Parameter(torch.zeros(2, d))
        self.hint_proj = nn.Linear(1, d)
        self.hint_token = nn.Parameter(torch.zeros(d))
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(d)
        self.speaker_head = nn.Linear(d, 2)  # per channel: eot, int
        self.vap_head = nn.Linear(2 * d, N_VAP)
        nn.init.normal_(self.channel_emb, std=0.02)
        nn.init.normal_(self.hint_token, std=0.02)

    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """[B, 2, S] -> [B, 2, T, D] with the encoder shared across channels."""
        b = wav.shape[0]
        feats = self.encoder(wav.reshape(b * 2, -1))
        return feats.view(b, 2, feats.shape[1], feats.shape[2])

    def fuse(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 2, T, d] -> [B, 2, T, d] through the causal interleaved transformer."""
        b, _, n, d = x.shape
        tokens = x.permute(0, 2, 1, 3).reshape(b, 2 * n, d)
        mask = causal_time_mask(n, self.fps, self.cfg.left_context_s, x.device)
        cos, sin = rope_cache(torch.arange(2 * n, device=x.device) // 2, d // self.cfg.n_heads)
        for blk in self.blocks:
            tokens = blk(tokens, mask, cos, sin)
        return self.norm(tokens).view(b, n, 2, d).permute(0, 2, 1, 3)

    def forward(
        self, wav: torch.Tensor, va: torch.Tensor | None = None, va_hint_mask: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        x = self.in_proj(self.encode(wav)) + self.channel_emb[None, :, None, :]
        n = x.shape[2]
        if va is not None and va_hint_mask is not None:
            # Always computed (even when no channel is hinted) so every parameter is in the graph: DDP needs it.
            hint = self.hint_proj(hint_from_va(va, n, self.fps).unsqueeze(-1).to(x.dtype)) + self.hint_token
            hint = hint + self.channel_emb[None, :, None, :]
            x = torch.where(va_hint_mask[:, :, None, None], hint.to(x.dtype), x)
        h = self.fuse(x)
        spk = self.speaker_head(h)  # [B, 2, T, 2]
        vap = self.vap_head(torch.cat([h[:, 0], h[:, 1]], dim=-1))  # [B, T, 256]
        return {"eot": spk[..., 0], "int": spk[..., 1], "vap": vap}


class StubEncoder(nn.Module):
    """Tiny strictly causal waveform encoder for CPU tests and pre-flight checks (not for training)."""

    def __init__(self, frame_rate_hz: float = 12.5, output_dim: int = 64, sample_rate: int = 16000) -> None:
        super().__init__()
        self.hop = int(round(sample_rate / frame_rate_hz))
        self.frame_rate_hz, self.output_dim = frame_rate_hz, output_dim
        self.frame = nn.Linear(self.hop, output_dim)
        self.conv = nn.Conv1d(output_dim, output_dim, kernel_size=3)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        n = wav.shape[-1] // self.hop
        x = torch.tanh(self.frame(wav[:, : n * self.hop].view(wav.shape[0], n, self.hop)))
        y = self.conv(F.pad(x.transpose(1, 2), (2, 0)))  # left-pad only: causal
        return (x + y.transpose(1, 2)) / math.sqrt(2)
