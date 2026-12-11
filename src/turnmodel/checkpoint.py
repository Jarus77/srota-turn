"""Checkpoints that survive spot interruptions and machine changes: saved locally, mirrored to S3.

A checkpoint holds model, optimizer, scheduler, step, data-loader state and RNG state, so a run can
resume on a different machine or GPU count (the effective batch is kept by gradient accumulation).
"""
import logging
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

log = logging.getLogger("checkpoint")
LATEST = "latest.pt"


def _s3(*args: str, retries: int = 1) -> bool:
    for attempt in range(retries):
        res = subprocess.run(["aws", "s3", *args, "--only-show-errors"], capture_output=True, text=True)
        if res.returncode == 0:
            return True
        log.warning("aws s3 %s failed (attempt %d): %s", " ".join(args), attempt + 1, res.stderr.strip())
        time.sleep(min(60, 5 * 2 ** attempt))
    return False


def _s3_exists(uri: str) -> bool:
    """True if the object exists, False if it does not; raises on any other error (never guess)."""
    res = subprocess.run(["aws", "s3", "ls", uri], capture_output=True, text=True)
    if res.returncode == 0 and res.stdout.strip():
        return True
    if res.returncode == 1 and not res.stderr.strip():
        return False
    raise RuntimeError(f"cannot tell whether {uri} exists: {res.stderr.strip()}")


def rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available() and len(state["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state["cuda"])


def save(state: dict, local_dir: Path, s3_prefix: str | None, step: int, keep_s3_copy: bool = False) -> Path:
    """Write latest.pt atomically (and step-<n>.pt to S3 when keep_s3_copy), then mirror to S3."""
    local_dir.mkdir(parents=True, exist_ok=True)
    tmp = local_dir / f"{LATEST}.tmp"
    torch.save(state, tmp)
    path = local_dir / LATEST
    tmp.replace(path)
    if s3_prefix:
        if not _s3("cp", str(path), f"{s3_prefix}/ckpt/{LATEST}", retries=5):
            raise RuntimeError(f"checkpoint upload failed at step {step}")
        if keep_s3_copy and not _s3("cp", str(path), f"{s3_prefix}/ckpt/step-{step:07d}.pt", retries=5):
            raise RuntimeError(f"checkpoint copy upload failed at step {step}")
    log.info("saved checkpoint step %d", step)
    return path


def load_latest(local_dir: Path, s3_prefix: str | None) -> dict | None:
    """Return the newest checkpoint state (S3 copy preferred when a prefix is given), or None."""
    local_dir.mkdir(parents=True, exist_ok=True)
    path = local_dir / LATEST
    if s3_prefix and _s3_exists(f"{s3_prefix}/ckpt/{LATEST}"):
        if not _s3("cp", f"{s3_prefix}/ckpt/{LATEST}", str(path), retries=5):
            raise RuntimeError("checkpoint exists in S3 but could not be downloaded; not starting from scratch")
    if not path.exists():
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)
    log.info("resuming from step %d", state["step"])
    return state
