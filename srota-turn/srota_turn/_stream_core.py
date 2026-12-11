"""Incremental forward pass of the Srota-Turn network over windows of audio.

``step_windows(model, states, audio)`` returns, for each window state, exactly what ``model(window_audio)``
returns for the new frames, computing only the new frames. The network is causal frame by frame, so
every intermediate result for a past frame is final; a ``WindowState`` keeps what later frames read:

* log-mel: the last 240 samples (STFT left overlap) and the running loudness maximum (the mel floor);
* conv stack: within the current 1.04 s chunk, the last column of each level (each conv reads one column
  back); chunk starts use the zero padding the model was trained with;
* encoder: per layer, keys/values of the last ``encoder_left_context_frames`` frames;
* fusion transformer: per block, keys/values of the last ``left_context_s`` seconds of both channels.

All windows passed to one call see the same new audio and must share the 1.04 s chunk phase (windows
start on the chunk grid). They run as one batch: on CPU the cost is dominated by reading the weights,
so two or three windows cost little more than one. Steps never modify a tensor in place (they rebind),
so ``snapshot``/``restore`` are reference copies.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from srota_turn.encoder import HOP, LOG_DYNAMIC_RANGE, N_FFT
from srota_turn.model import TurnModel, apply_rope, rope_cache

FRAME = 1280  # samples per output frame (80 ms at 16 kHz)
MELS_PER_FRAME = FRAME // HOP  # 8
STFT_OVERLAP = N_FFT - HOP  # 240 samples of past audio each new mel frame reads
KV = tuple[torch.Tensor, torch.Tensor]


class WindowState:
    """State of one causal pass that started at local frame 0 (the window's first sample)."""

    def __init__(self, model: TurnModel, device: torch.device) -> None:
        if not model.encoder.causal:
            raise ValueError("streaming needs the causal encoder")
        self.t = 0
        self.tail = torch.zeros(2, STFT_OVERLAP, device=device)
        self.floor = torch.full((2, 1, 1), -float("inf"), device=device)
        self.conv_last: list[torch.Tensor | None] = [None, None, None]
        self.enc_kv: list[KV | None] = [None] * len(model.encoder.layers)
        self.fus_kv: list[KV | None] = [None] * len(model.blocks)

    def snapshot(self) -> tuple:
        return (self.t, self.tail, self.floor, list(self.conv_last), list(self.enc_kv), list(self.fus_kv))

    def restore(self, saved: tuple) -> None:
        (self.t, self.tail, self.floor, self.conv_last, self.enc_kv, self.fus_kv) = saved


def step_windows(model: TurnModel, states: list[WindowState], wav: torch.Tensor) -> list[tuple[np.ndarray, np.ndarray]]:
    """New audio ``[2, n*1280]`` (float32, 16 kHz) through every window -> per window (eot, int) ``[2, n]``."""
    n = wav.shape[1] // FRAME
    w = len(states)
    mel = _mel(model, states, wav.float().repeat(w, 1))  # [2w, 128, 8n]
    feats = _encode(model, states, mel, n)  # [2w, n, output_dim]
    x = model.in_proj(feats) + model.channel_emb.repeat(w, 1)[:, None, :]  # [2w, n, d]
    tokens = x.view(w, 2, n, -1).transpose(1, 2).reshape(w, 2 * n, -1)  # interleaved (t, ch0), (t, ch1)
    h = model.norm(_fuse(model, states, tokens, n)).view(w, n, 2, -1).transpose(1, 2)
    spk = torch.sigmoid(model.speaker_head(h).float()).cpu().numpy()  # [w, 2, n, 2]
    for s in states:
        s.t += n
    return [(np.ascontiguousarray(spk[i, :, :, 0]), np.ascontiguousarray(spk[i, :, :, 1])) for i in range(w)]


# ---------------------------------------------------------------------- stages


def _mel(model: TurnModel, states: list[WindowState], wav: torch.Tensor) -> torch.Tensor:
    """As ``LogMel(causal=True)`` over each window's audio so far."""
    mel_mod = model.encoder.mel
    x = torch.cat([torch.cat([s.tail for s in states]), wav], dim=1)
    spec = torch.stft(x, N_FFT, HOP, window=mel_mod.window, center=False, return_complex=True)
    log_spec = torch.clamp(mel_mod.filters @ spec.abs() ** 2, min=1e-10).log10()
    prev_floor = torch.cat([s.floor for s in states])
    floor = torch.maximum(torch.cummax(log_spec.amax(dim=1, keepdim=True), dim=-1).values, prev_floor)
    for i, s in enumerate(states):
        s.tail = x[2 * i : 2 * i + 2, -STFT_OVERLAP:]
        s.floor = floor[2 * i : 2 * i + 2, :, -1:]
    return (torch.maximum(log_spec, floor - LOG_DYNAMIC_RANGE) + 4.0) / 4.0


def _encode(model: TurnModel, states: list[WindowState], mel: torch.Tensor, n: int) -> torch.Tensor:
    enc = model.encoder
    per_chunk = enc.cfg.frames_per_chunk
    phase = {s.t % per_chunk for s in states}
    if len(phase) != 1:
        raise ValueError("windows stepped together must share the chunk phase")
    pieces, done, j0 = [], 0, phase.pop()
    while done < n:  # split at 1.04 s chunk boundaries: conv state and positions restart there
        m = min(n - done, per_chunk - j0)
        pieces.append(_downsample(model, states, mel[..., done * MELS_PER_FRAME : (done + m) * MELS_PER_FRAME], j0))
        done, j0 = done + m, 0
    x = torch.cat(pieces, dim=1)  # [2w, n, D]
    ctx = enc.left_context_frames
    for i, layer in enumerate(enc.layers):
        att = layer.self_attn
        h = layer.self_attn_layer_norm(x)
        b, _, d = h.shape
        q, k, v = (p(h).view(b, n, att.heads, -1).transpose(1, 2) for p in (att.q_proj, att.k_proj, att.v_proj))
        out = _attend_cached([s.enc_kv for s in states], i, q, k, v, rows=2, n=n, tokens_per_frame=1,
                             keep=ctx, window=None if ctx is None else ctx + 1)
        x = x + att.out_proj(out.transpose(1, 2).reshape(b, n, d))
        x = x + layer.fc2(F.gelu(layer.fc1(layer.final_layer_norm(x))))
    return enc.proj2(F.gelu(enc.proj1(enc.ln_post(x))))


def _downsample(model: TurnModel, states: list[WindowState], mel: torch.Tensor, j0: int) -> torch.Tensor:
    """Conv embeddings for frames j0..j0+m-1 of the current chunk (mel [2w, F, 8m])."""
    enc = model.encoder
    if j0 == 0:
        for s in states:
            s.conv_last = [None, None, None]
    x = mel.unsqueeze(1)  # [2w, 1, F, 8m]
    for level, conv in enumerate((enc.conv2d1, enc.conv2d2, enc.conv2d3)):
        zeros = x.new_zeros(2, *x.shape[1:3], 1)  # chunk start: the conv's own zero padding
        prev = torch.cat([zeros if s.conv_last[level] is None else s.conv_last[level] for s in states])
        for i, s in enumerate(states):
            s.conv_last[level] = x[2 * i : 2 * i + 2, ..., -1:]
        x = F.gelu(F.conv2d(torch.cat([prev, x], dim=-1), conv.weight, conv.bias, stride=2, padding=(1, 0)))
    b, c, fr, t = x.shape
    x = enc.conv_out(x.permute(0, 3, 1, 2).reshape(b, t, c * fr))
    return x + enc.positional_embedding[j0 : j0 + t].to(x.dtype)


def _fuse(model: TurnModel, states: list[WindowState], tokens: torch.Tensor, n: int) -> torch.Tensor:
    cfg = model.cfg
    w, _, d = tokens.shape
    ctx = max(1, int(round(cfg.left_context_s * model.fps)))
    tables = [rope_cache(torch.arange(2 * n, device=tokens.device) // 2 + s.t, d // cfg.n_heads) for s in states]
    cos = torch.stack([c for c, _ in tables])[:, None]  # [w, 1, 2n, dh/2]
    sin = torch.stack([s_ for _, s_ in tables])[:, None]
    for i, blk in enumerate(model.blocks):
        q, k, v = blk.qkv(blk.norm1(tokens)).view(w, 2 * n, 3, blk.n_heads, d // blk.n_heads).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        a = _attend_cached([s.fus_kv for s in states], i, q, k, v, rows=1, n=n, tokens_per_frame=2,
                           keep=2 * (ctx - 1), window=ctx)
        tokens = tokens + blk.proj(a.transpose(1, 2).reshape(w, 2 * n, d))
        tokens = tokens + blk.ffn(blk.norm2(tokens))
    return tokens


# ---------------------------------------------------------------------- key/value caches


def _attend_cached(caches: list[list[KV | None]], i: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   rows: int, n: int, tokens_per_frame: int, keep: int | None, window: int | None) -> torch.Tensor:
    """Attention of the new queries over each window's cached + new keys (``rows`` batch rows per window).
    Extends each window's layer-i cache, keeping the last ``keep`` keys. Runs per window: no padding
    and no copy of the caches beyond the append."""
    outs = []
    for wi, cache in enumerate(caches):
        rs = slice(wi * rows, (wi + 1) * rows)
        kw, vw = k[rs], v[rs]
        if cache[i] is not None:
            kw, vw = torch.cat([cache[i][0], kw], dim=2), torch.cat([cache[i][1], vw], dim=2)
        start = 0 if keep is None else kw.shape[2] - min(keep, kw.shape[2])
        cache[i] = (kw[:, :, start:], vw[:, :, start:])
        mask = _causal_mask(n, kw.shape[2], tokens_per_frame, window, k.device)
        outs.append(F.scaled_dot_product_attention(q[rs], kw, vw, attn_mask=mask))
    return torch.cat(outs)


def _causal_mask(n: int, n_keys: int, tokens_per_frame: int, window: int | None,
                 device: torch.device) -> torch.Tensor:
    """Bool [n*tpf, n_keys]: query frame tq may see key frame tk iff 0 <= tq - tk < window."""
    n_new = n * tokens_per_frame
    tq = torch.arange(n_new, device=device) // tokens_per_frame
    key_idx = torch.arange(n_keys, device=device) - (n_keys - n_new)  # cached keys: negative idx
    tk = torch.div(key_idx, tokens_per_frame, rounding_mode="floor")
    diff = tq[:, None] - tk[None, :]
    mask = diff >= 0
    if window is not None:
        mask = mask & (diff < window)
    return mask
