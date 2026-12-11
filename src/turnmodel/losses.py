"""Losses and validation metrics for the turn model."""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from turnmodel.targets import IGNORE, TargetConfig, clip_targets, event_targets, vap_targets


@dataclass(frozen=True)
class LossWeights:
    vap: float = 1.0
    eot: float = 1.0
    int: float = 1.0
    clip: float = 0.5


def build_targets(batch: dict, n_frames: int, fps: float, cfg: TargetConfig = TargetConfig()) -> dict:
    va, va_len = batch["va"], batch["va_len"]
    eot, itr = event_targets(va, va_len, batch["events"], n_frames, fps, cfg)
    n_valid = torch.clamp((va_len.float() / 50.0 * fps).floor().long(), min=1)
    clip = clip_targets(batch["endpoint"], batch["clip_channel"], n_valid, n_frames)
    return {"vap": vap_targets(va, va_len, n_frames, fps), "eot": eot, "int": itr, "clip": clip}


def _bce(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, int]:
    keep = labels != IGNORE
    n = int(keep.sum())
    if n == 0:
        return logits.sum() * 0.0, 0
    return F.binary_cross_entropy_with_logits(logits[keep].float(), labels[keep].float()), n


def compute_losses(out: dict, targets: dict, w: LossWeights) -> tuple[torch.Tensor, dict]:
    dev = out["vap"].device
    t = {k: v.to(dev, non_blocking=True) for k, v in targets.items()}
    vap_keep = t["vap"] != IGNORE
    if bool(vap_keep.any()):
        vap = F.cross_entropy(out["vap"][vap_keep].float(), t["vap"][vap_keep])
    else:
        vap = out["vap"].sum() * 0.0
    eot, n_eot = _bce(out["eot"], t["eot"])
    itr, n_int = _bce(out["int"], t["int"])
    clip, n_clip = _bce(out["eot"], t["clip"])
    total = w.vap * vap + w.eot * eot + w.int * itr + w.clip * clip
    logs = {
        "loss": total.item(), "vap": vap.item(), "eot": eot.item(), "int": itr.item(), "clip": clip.item(),
        "n_eot": n_eot, "n_int": n_int, "n_clip": n_clip,
    }
    return total, logs


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney U statistic (ties get half credit). NaN if one class is missing."""
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels).astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def decision_points(labels: torch.Tensor, offset_frames: int) -> torch.Tensor:
    """Pick one frame per labelled span: `offset_frames` after the span start (or the span's last frame).

    labels: [B, 2, T] with IGNORE outside spans -> bool [B, 2, T] selecting decision frames.
    """
    lab = labels != IGNORE
    start = lab & ~F.pad(lab, (1, 0))[..., :-1]
    sel = torch.zeros_like(lab)
    b_idx, c_idx, t_idx = torch.nonzero(start, as_tuple=True)
    for b, c, t0 in zip(b_idx.tolist(), c_idx.tolist(), t_idx.tolist()):
        t = t0
        while t + 1 < lab.shape[-1] and lab[b, c, t + 1] and t - t0 < offset_frames:
            t += 1
        sel[b, c, t] = True
    return sel


def turnbench_items(batch: dict, fps: float, task: str, delay_s: float, n_frames: int) -> list[tuple[int, int, int, int]]:
    """Decision items as TurnBench v2 defines them, from event times (not label spans).

    EOT (hold=0/shift=1, speaker who stopped): kept when neither speaker is vocal from the offset through
    max(offset + 200 ms, decision point). INT (backchannel=0/interruption=1, speaker who started): kept
    when both are vocal from the onset through the decision point. The frame read is the last frame
    that ends by the decision point: floor((t + delay) * fps) - 1. Returns (batch, speaker, frame, label).
    """
    va = batch["va"].numpy().astype(bool)
    lens = batch["va_len"].numpy()
    ev = batch["events"].numpy()
    want = (0, 1) if task == "eot" else (2, 3)
    items = []
    for b in range(ev.shape[0]):
        either = va[b, 0] | va[b, 1]
        both = va[b, 0] & va[b, 1]
        for t, type_id, spk in ev[b]:
            if int(type_id) not in want:
                continue
            s = int(round(t * 50))
            if task == "eot":
                e = int(round((t + max(delay_s, 0.2)) * 50))
                ok = e <= lens[b] and not either[s:e].any()
            else:
                e = int(round((t + delay_s) * 50))
                ok = e <= lens[b] and (e == s or both[s:e].all())
            frame = int(np.floor((t + delay_s) * fps + 1e-9)) - 1
            if ok and 0 <= frame < n_frames:
                items.append((b, int(spk), frame, int(type_id) % 2))
    return items
