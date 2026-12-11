"""Validation: losses plus TurnBench-style AUCs at decision points (+0, +200, +500 ms) on held-out dialogs."""
import itertools

import numpy as np
import torch

from turnmodel.losses import LossWeights, auc, build_targets, compute_losses, turnbench_items

OFFSETS_MS = (0, 200, 500)


def _collect(scores: dict, logits: torch.Tensor, batch: dict, fps: float, task: str) -> None:
    """Score at TurnBench v2 decision points (exact frames and keep-conditions, from event times)."""
    probs = torch.sigmoid(logits.float()).cpu().numpy()
    for ms in OFFSETS_MS:
        items = turnbench_items(batch, fps, task, ms / 1000, probs.shape[-1])
        bucket = scores.setdefault(f"{task}@{ms}", ([], []))
        bucket[0].append(np.array([probs[b, s, f] for b, s, f, _ in items], dtype=np.float64))
        bucket[1].append(np.array([lab for *_, lab in items], dtype=np.int64))


@torch.no_grad()
def run_validation(model: torch.nn.Module, loader: object, n_batches: int, device: torch.device,
                   bf16: bool) -> dict:
    was_training = model.training
    model.eval()
    totals: dict = {}
    scores: dict = {}
    n = 0
    for batch in itertools.islice(loader, n_batches):
        wav, va = batch["wav"].to(device), batch["va"].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
            out = model(wav, va, batch["va_hint_mask"].to(device))
        targets = build_targets(batch, out["vap"].shape[1], model.fps)
        _, logs = compute_losses(out, targets, LossWeights())
        for k, v in logs.items():
            totals[k] = totals.get(k, 0.0) + v
        _collect(scores, out["eot"], batch, model.fps, "eot")
        _collect(scores, out["int"], batch, model.fps, "int")
        n += 1
    model.train(was_training)
    result = {f"val_{k}": v / max(n, 1) for k, v in totals.items()}
    for key, (s, l) in scores.items():
        s_all, l_all = np.concatenate(s) if s else np.array([]), np.concatenate(l) if l else np.array([])
        result[f"auc_{key}"] = auc(s_all, l_all)
        result[f"n_{key}"] = int(l_all.size)
    result["val_batches"] = n
    return result
