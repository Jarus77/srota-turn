"""Training targets at the model's frame rate, built from 50 Hz voice activity and event lists.

Frame k of the model covers [k / fps, (k + 1) / fps) and may only use audio up to its end, so every
target for frame k is defined relative to the frame END, e_k = (k + 1) / fps.

- VAP: 256-class voice-activity projection over the 2 s after e_k (4 bins per speaker, 0.2/0.4/0.6/0.8 s;
  a bin is active when the speaker talks for at least half of it). Bit order: speaker 0 bins 0..3, then
  speaker 1 bins 0..3; class = sum(bit_j << j).
- EOT (per speaker, label for the speaker who stopped): at a pause event (hold=0, shift=1) frames from
  the last frame ending at or before the offset, while both speakers stay silent, for at most `eot_max_s`.
- INT (per speaker, label for the speaker who started): at an overlap onset (backchannel=0,
  interruption=1) frames from the last frame ending at or before (onset - `int_lead_s`, rounded to whole
  model frames), while both stay vocal, for at most `int_max_s` after the onset. The lead offsets Silero's
  late onsets (~0.1-0.15 s after human-marked ones); it moves labels only, the model input is unchanged.
- Non-content bursts (augmentation, type "noncontent"): INT=0 on the burst channel from its onset while
  the other speaker stays vocal, for at most `int_max_s` (the burst channel's VA stays silent).
- Clips (single-speaker Smart Turn utterances): EOT label on the clip channel's last valid frame.
Unlabelled frames hold IGNORE.
"""
from dataclasses import dataclass

import numpy as np
import torch

VA_HZ = 50
IGNORE = -100
VAP_BINS_S = (0.2, 0.4, 0.6, 0.8)
N_VAP = 2 ** (2 * len(VAP_BINS_S))
EVENT_IDS = {"hold": 0, "shift": 1, "backchannel": 2, "interruption": 3, "noncontent": 4}


@dataclass(frozen=True)
class TargetConfig:
    eot_max_s: float = 1.0
    int_max_s: float = 1.0
    int_lead_s: float = 0.0  # _frame_span already starts at the last frame ending by the onset


def _bin_edges_50() -> np.ndarray:
    edges = np.cumsum((0.0,) + VAP_BINS_S) * VA_HZ
    return np.round(edges).astype(np.int64)  # [0, 10, 30, 60, 100]


def frame_end_index(n_frames: int, fps: float) -> torch.Tensor:
    """50 Hz index of each model frame's end time."""
    k = torch.arange(n_frames, dtype=torch.float64)
    return torch.round((k + 1) / fps * VA_HZ).long()


def vap_targets(va: torch.Tensor, va_len: torch.Tensor, n_frames: int, fps: float) -> torch.Tensor:
    """va: [B, 2, T50] (0/1), va_len: [B] valid 50 Hz frames -> [B, n_frames] class ids or IGNORE."""
    b, _, t50 = va.shape
    cs = torch.zeros(b, 2, t50 + 1, dtype=torch.int32, device=va.device)
    cs[:, :, 1:] = torch.cumsum(va.to(torch.int32), dim=-1)
    edges = torch.as_tensor(_bin_edges_50(), device=va.device)
    start = frame_end_index(n_frames, fps).to(va.device)  # [n]
    idx = (start[:, None] + edges[None, :]).clamp(max=t50)  # [n, 5]
    sums = cs[:, :, idx]  # [B, 2, n, 5]
    counts = sums[..., 1:] - sums[..., :-1]  # [B, 2, n, 4]
    widths = (edges[1:] - edges[:-1]).to(torch.int32)
    active = (2 * counts >= widths).long()  # [B, 2, n, 4]
    bits = torch.cat([active[:, 0], active[:, 1]], dim=-1)  # [B, n, 8]
    weights = 2 ** torch.arange(bits.shape[-1], device=va.device)
    cls = (bits * weights).sum(-1)
    valid = (start[None, :] + edges[-1]) <= va_len[:, None].to(va.device)
    return torch.where(valid, cls, torch.full_like(cls, IGNORE))


def _first_change(row: np.ndarray, start: int, stop: int, want_active: bool) -> int:
    """First 50 Hz index in [start, stop) where `row` becomes (want_active) True; stop if none."""
    seg = row[start:stop]
    hit = np.flatnonzero(seg) if want_active else np.flatnonzero(~seg)
    return start + int(hit[0]) if hit.size else stop


def _frame_span(t_from: float, t_to: float, fps: float, n_frames: int) -> tuple[int, int]:
    """Frames whose end lies in [last frame end <= t_from, t_to]; always at least one frame."""
    f0 = max(int(np.floor(t_from * fps + 1e-9)) - 1, 0)
    f1 = max(int(np.floor(t_to * fps + 1e-9)), f0 + 1)
    return f0, min(f1, n_frames)


def _pause_span(va: np.ndarray, t: float, cfg: TargetConfig, t50: int) -> float:
    s = int(round(t * VA_HZ))
    cap = min(s + int(round(cfg.eot_max_s * VA_HZ)), t50)
    either = va[0, :t50] | va[1, :t50]
    return _first_change(either, s, cap, want_active=True) / VA_HZ


def _overlap_span(va: np.ndarray, t: float, cfg: TargetConfig, t50: int, spk: int, noncontent: bool) -> float:
    s = int(round(t * VA_HZ))
    cap = min(s + int(round(cfg.int_max_s * VA_HZ)), t50)
    vocal = va[1 - spk, :t50] if noncontent else va[0, :t50] & va[1, :t50]
    return max(_first_change(vocal, s, cap, want_active=False), s) / VA_HZ


def event_targets(
    va: torch.Tensor,
    va_len: torch.Tensor,
    events: torch.Tensor,
    n_frames: int,
    fps: float,
    cfg: TargetConfig = TargetConfig(),
) -> tuple[torch.Tensor, torch.Tensor]:
    """events: [B, E, 3] (t, type_id, speaker), padded with -1 -> eot, int labels [B, 2, n] (0/1/IGNORE)."""
    b = va.shape[0]
    eot = np.full((b, 2, n_frames), IGNORE, dtype=np.int64)
    itr = np.full((b, 2, n_frames), IGNORE, dtype=np.int64)
    va_np = va.cpu().numpy().astype(bool)
    ev_np = events.cpu().numpy()
    lens = va_len.cpu().numpy()
    for i in range(b):
        t50 = int(lens[i])
        for t, type_id, spk in ev_np[i]:
            if type_id < 0:
                continue
            spk = int(spk)
            if type_id in (EVENT_IDS["hold"], EVENT_IDS["shift"]):
                f0, f1 = _frame_span(t, _pause_span(va_np[i], t, cfg, t50), fps, n_frames)
                eot[i, spk, f0:f1] = int(type_id == EVENT_IDS["shift"])
            else:
                nc = type_id == EVENT_IDS["noncontent"]
                f0, f1 = _frame_span(t, _overlap_span(va_np[i], t, cfg, t50, spk, nc), fps, n_frames)
                lead = 0 if nc else int(round(cfg.int_lead_s * fps))
                itr[i, spk, max(f0 - lead, 0):f1] = int(type_id == EVENT_IDS["interruption"])
    return torch.from_numpy(eot), torch.from_numpy(itr)


def clip_targets(
    endpoint: torch.Tensor, clip_channel: torch.Tensor, n_valid: torch.Tensor, n_frames: int
) -> torch.Tensor:
    """EOT labels [B, 2, n] for clips: endpoint (1 complete / 0 cut) on the clip channel's last valid frame."""
    b = endpoint.shape[0]
    out = torch.full((b, 2, n_frames), IGNORE, dtype=torch.long)
    for i in range(b):
        if endpoint[i] < 0:
            continue
        last = int(min(max(int(n_valid[i]) - 1, 0), n_frames - 1))
        out[i, int(clip_channel[i]), last] = int(endpoint[i])
    return out


def decode_vap(cls: torch.Tensor) -> torch.Tensor:
    """Class ids [...] -> bits [..., 2, 4] (speaker, bin)."""
    bits = (cls[..., None] >> torch.arange(2 * len(VAP_BINS_S), device=cls.device)) & 1
    return bits.view(*cls.shape, 2, len(VAP_BINS_S))
