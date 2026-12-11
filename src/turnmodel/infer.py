"""Inference for trained turn models: checkpoint loading and causal prediction over whole conversations.

    model = load_model("s3://bucket/runs/<run>/ckpt/latest.pt", "cuda")
    probs = predict_long(model, ch0, ch1)          # {"eot": [2, T], "int": [2, T]} on the 12.5 Hz grid

Long conversations are cut into overlapping windows whose starts are multiples of the encoder's causal
chunk (13 frames = 1.04 s; the chunk-local positions 0..12 then line up with a single full pass). Each
window's first `context_s` is warm-up: only frames after it are kept, so every kept frame has seen at
least `context_s` of past audio (or all audio since the start). Everything is causal: a frame's output
depends only on audio up to the end of that frame.

Export a small weights-only file (no optimizer state) from a training checkpoint:

    python -m turnmodel.infer export s3://bucket/runs/<run>/ckpt/latest.pt weights.pt
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import logging
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soxr
import torch

from turnmodel.model import StubEncoder, TurnModel
from turnmodel.train import TrainConfig, _coerce
from turnmodel.turnbench_eval import Prediction

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
ALIGN_FRAMES = 13  # encoder causal chunk: 13 frames x 80 ms = 104 mel frames = 1.04 s
DEFAULT_CACHE = Path.home() / ".cache" / "turnmodel" / "ckpt"


# ---------------------------------------------------------------------------- checkpoint files


def _s3_stat(uri: str) -> tuple[int, str]:
    """(size, last-modified) of one S3 object; raises if it does not exist."""
    res = subprocess.run(["aws", "s3", "ls", uri], capture_output=True, text=True, check=False)
    name = uri.rsplit("/", 1)[-1]
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[3] == name:  # "ls" matches prefixes: latest.pt.tmp must not count
            return int(parts[2]), f"{parts[0]}T{parts[1]}"
    raise FileNotFoundError(f"{uri} not found ({res.stderr.strip() or 'no such object'})")


def _identity(raw: str) -> str:
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def checkpoint_identity(src: str) -> str:
    """Short content-identifying id: changes when the object is replaced (latest.pt moves on)."""
    if src.startswith("s3://"):
        size, stamp = _s3_stat(src)
        return _identity(f"s3|{src}|{size}|{stamp}")
    path = Path(src).resolve()
    stat = path.stat()
    return _identity(f"file|{path}|{stat.st_size}|{stat.st_mtime_ns}")


def fetch(src: str, cache_dir: Path = DEFAULT_CACHE, expect_identity: str | None = None, retries: int = 3) -> Path:
    """Local path of a checkpoint; s3:// objects are copied once into `cache_dir` (keyed by identity).

    The object is re-checked after the copy (training overwrites latest.pt every few minutes): a copy
    that straddled a replacement is discarded and retried. With `expect_identity`, a checkpoint that no
    longer matches it raises instead of silently evaluating different weights."""
    if not src.startswith("s3://"):
        path = Path(src)
        if not path.is_file():
            raise FileNotFoundError(src)
        return path
    name = src.rsplit("/", 1)[-1]
    if expect_identity is not None and (Path(cache_dir) / f"{expect_identity}-{name}").is_file():
        return Path(cache_dir) / f"{expect_identity}-{name}"  # verified when it was downloaded
    for _ in range(retries):
        before = _s3_stat(src)
        ident = _identity(f"s3|{src}|{before[0]}|{before[1]}")
        if expect_identity is not None and ident != expect_identity:
            raise RuntimeError(f"{src} changed since it was identified ({expect_identity} -> {ident}); "
                               "evaluate a fixed step-XXXXXXX.pt or re-run")
        local = Path(cache_dir) / f"{ident}-{name}"
        if local.is_file() and local.stat().st_size == before[0]:
            return local
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_name(local.name + ".part")
        log.info("downloading %s (%.2f GB) -> %s", src, before[0] / 1e9, local)
        res = subprocess.run(["aws", "s3", "cp", src, str(tmp), "--only-show-errors"],
                             capture_output=True, text=True, check=False)
        replaced = _s3_stat(src) != before  # aws ranged GETs fail with PreconditionFailed when replaced
        if res.returncode != 0 and not replaced:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"aws s3 cp {src} failed: {res.stderr.strip()}")
        if res.returncode == 0 and not replaced and tmp.stat().st_size == before[0]:
            tmp.replace(local)
            return local
        log.warning("%s was replaced during the download; retrying", src)
        tmp.unlink(missing_ok=True)
    raise RuntimeError(f"{src} kept changing during download")


# ---------------------------------------------------------------------------- model building


def _known_keys(cls: type, d: dict) -> dict:
    """Drop config keys this code version does not know (older/newer checkpoints), recursively."""
    out = {}
    for f in dataclasses.fields(cls):
        if f.name not in d:
            continue
        factory = f.default_factory if f.default_factory is not dataclasses.MISSING else None
        out[f.name] = _known_keys(factory, d[f.name]) if dataclasses.is_dataclass(factory) else d[f.name]
    dropped = set(d) - set(out)
    if dropped:
        log.warning("ignoring unknown %s keys from checkpoint: %s", cls.__name__, sorted(dropped))
    return out


def config_from_dict(d: dict) -> TrainConfig:
    return _coerce(TrainConfig, _known_keys(TrainConfig, d))


def _encoder_skeleton(cfg: TrainConfig) -> torch.nn.Module:
    """The encoder architecture without downloading its pretrained weights (only config.json)."""
    from turnmodel.encoder import CausalAudioEncoder, EncoderConfig, _audio_config

    local = Path(cfg.encoder)
    if local.is_dir():
        config_path = local / "config.json"
    else:
        from huggingface_hub import hf_hub_download

        config_path = Path(hf_hub_download(cfg.encoder, "config.json"))
    enc_cfg = EncoderConfig.from_dict(_audio_config(config_path))
    return CausalAudioEncoder(enc_cfg, causal=True, left_context_frames=cfg.encoder_left_context_frames)


def build_untrained(cfg: TrainConfig, pretrained_encoder: bool = True) -> TurnModel:
    """Model for `cfg` with seeded random fusion/heads; the encoder is the pretrained one by default."""
    torch.manual_seed(cfg.seed)
    if cfg.encoder == "stub":
        encoder: torch.nn.Module = StubEncoder()
    elif pretrained_encoder:
        from turnmodel.encoder import CausalAudioEncoder

        encoder = CausalAudioEncoder.from_pretrained(
            cfg.encoder, causal=True, left_context_frames=cfg.encoder_left_context_frames)
    else:
        encoder = _encoder_skeleton(cfg)
    return TurnModel(encoder, cfg.fusion)


@dataclass(frozen=True, eq=False)
class LoadedModel:
    model: TurnModel
    config: TrainConfig
    step: int | None
    source: str


def read_checkpoint(path: Path) -> tuple[dict, dict | None, int | None]:
    """(model state dict, config dict or None, step or None) from a training checkpoint, a weights-only
    export ({"model", "config", "step"}) or a bare state dict."""
    # Our own checkpoints hold RNG/numpy state, so weights_only=False: only load trusted files.
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if isinstance(state, dict) and isinstance(state.get("model"), dict):
        return state["model"], state.get("config"), state.get("step")
    if isinstance(state, dict) and all(isinstance(v, torch.Tensor) for v in state.values()):
        return state, None, None
    raise ValueError(f"{path}: not a turn-model checkpoint")


def load_bundle(src: str, device: str | torch.device = "cpu", config: TrainConfig | None = None,
                cache_dir: Path = DEFAULT_CACHE, expect_identity: str | None = None) -> LoadedModel:
    path = fetch(src, cache_dir, expect_identity)
    weights, cfg_dict, step = read_checkpoint(path)
    if config is None and cfg_dict is None:
        raise ValueError(f"{src} has no config; pass config=")
    cfg = config or config_from_dict(cfg_dict)
    model = build_untrained(cfg, pretrained_encoder=False)
    model.load_state_dict(weights, strict=True)
    model = model.to(device).eval()
    log.info("loaded %s (step %s, encoder %s) on %s", src, step, cfg.encoder, device)
    return LoadedModel(model, cfg, step, src)


def load_model(src: str, device: str | torch.device = "cpu", config: TrainConfig | None = None,
               cache_dir: Path = DEFAULT_CACHE) -> TurnModel:
    """TurnModel in eval mode from a local path or s3:// URI (training checkpoint or weights-only export)."""
    return load_bundle(src, device, config, cache_dir).model


def export_weights(src: str, out: Path, cache_dir: Path = DEFAULT_CACHE) -> Path:
    """Write {"model", "config", "step", "source"} without optimizer/scheduler/RNG state."""
    weights, cfg_dict, step = read_checkpoint(fetch(src, cache_dir))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": dict(weights), "config": cfg_dict, "step": step, "source": src}, out)
    log.info("exported %s (step %s) -> %s (%.2f GB)", src, step, out, out.stat().st_size / 1e9)
    return out


# ---------------------------------------------------------------------------- long-form prediction


@dataclass(frozen=True)
class Window:
    start: int  # first frame fed to the model
    keep: int  # first frame whose output is kept
    end: int  # exclusive end frame


def window_plan(n_frames: int, window_frames: int, context_frames: int, align: int = ALIGN_FRAMES) -> list[Window]:
    """Overlapping, chunk-aligned windows covering [0, n_frames); kept spans tile the range exactly."""
    if window_frames % align or context_frames % align:
        raise ValueError(f"window/context frames must be multiples of {align}")
    if window_frames <= context_frames:
        raise ValueError("window must be longer than its warm-up context")
    plan, start = [], 0
    while True:
        end = min(start + window_frames, n_frames)
        plan.append(Window(start, 0 if start == 0 else start + context_frames, end))
        if end >= n_frames:
            return plan
        start += window_frames - context_frames


def _to_frames(seconds: float, fps: float, align: int, rounding: str) -> int:
    chunks = seconds * fps / align
    return align * max(1, math.ceil(chunks - 1e-9) if rounding == "ceil" else round(chunks))


def stack_channels(ch0: np.ndarray, ch1: np.ndarray, sr: int) -> np.ndarray:
    """Two mono channels -> float32 [2, S] at 16 kHz (shorter channel zero-padded)."""
    chans = [np.asarray(c, dtype=np.float32) for c in (ch0, ch1)]
    if sr != SAMPLE_RATE:
        chans = [soxr.resample(c, sr, SAMPLE_RATE, quality="HQ").astype(np.float32) for c in chans]
    out = np.zeros((2, max(len(c) for c in chans)), dtype=np.float32)
    for i, c in enumerate(chans):
        out[i, : len(c)] = c
    return out


@torch.no_grad()
def predict_long(model: TurnModel, ch0: np.ndarray, ch1: np.ndarray, sr: int = SAMPLE_RATE,
                 window_s: float = 60.0, context_s: float = 30.0, batch_windows: int = 1,
                 amp: bool = True) -> dict[str, np.ndarray]:
    """Per-frame sigmoid probabilities {"eot": [2, T], "int": [2, T]} (float32) on the model's frame grid,
    T = samples_16k // hop. `batch_windows` > 1 runs several windows per forward pass (GPU); `amp` uses
    bf16 autocast on CUDA as in training."""
    wav = stack_channels(ch0, ch1, sr)
    hop = round(SAMPLE_RATE / model.fps)
    n_frames = wav.shape[1] // hop
    out = {k: np.zeros((2, n_frames), dtype=np.float32) for k in ("eot", "int")}
    if n_frames == 0:
        return out
    win = _to_frames(window_s, model.fps, ALIGN_FRAMES, "round")
    ctx = _to_frames(context_s, model.fps, ALIGN_FRAMES, "ceil")
    plan = window_plan(n_frames, win, ctx)
    device = next(model.parameters()).device
    use_amp = amp and device.type == "cuda"
    for i in range(0, len(plan), max(1, batch_windows)):
        group = plan[i : i + max(1, batch_windows)]
        length = max(w.end - w.start for w in group)
        x = np.zeros((len(group), 2, length * hop), dtype=np.float32)  # right padding: causal, harmless
        for j, w in enumerate(group):
            x[j, :, : (w.end - w.start) * hop] = wav[:, w.start * hop : w.end * hop]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(torch.from_numpy(x).to(device))
        for key, dest in out.items():
            probs = torch.sigmoid(logits[key].float()).cpu().numpy()
            for j, w in enumerate(group):
                dest[:, w.keep : w.end] = probs[j, :, w.keep - w.start : w.end - w.start]
    return out


class TurnModelPredictor:
    """turnbench_eval Predictor: speaker_1 -> channel 0, speaker_2 -> channel 1. eot = P(this speaker's
    turn is ending) and int = P(this speaker takes the floor), each from that speaker's channel heads."""

    def __init__(self, model: TurnModel | str, device: str | None = None, window_s: float = 60.0,
                 context_s: float = 30.0, batch_windows: int = 1, amp: bool = True) -> None:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_model(model, device) if isinstance(model, str) else model.eval()
        self.window_s, self.context_s, self.batch_windows, self.amp = window_s, context_s, batch_windows, amp

    def __call__(self, ch1: np.ndarray, ch2: np.ndarray, sr: int) -> Prediction:
        p = predict_long(self.model, ch1, ch2, sr, self.window_s, self.context_s, self.batch_windows, self.amp)
        return Prediction(fps=float(self.model.fps), eot={1: p["eot"][0], 2: p["eot"][1]},
                          int={1: p["int"][0], 2: p["int"][1]})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="turn-model checkpoint utilities")
    sub = ap.add_subparsers(dest="cmd", required=True)
    exp = sub.add_parser("export", help="write a weights-only copy of a checkpoint")
    exp.add_argument("src")
    exp.add_argument("out", type=Path)
    exp.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    export_weights(args.src, args.out, args.cache_dir)


if __name__ == "__main__":
    main()
