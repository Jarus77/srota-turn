"""Train the turn model. Single GPU or torchrun DDP; resumes from the latest checkpoint automatically.

    python -m turnmodel.train --config configs/stage1.json [--set key=value ...]
    torchrun --nproc_per_node 8 -m turnmodel.train --config configs/stage1.json
"""
import argparse
import dataclasses
import datetime
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from turnmodel import checkpoint
from turnmodel.losses import LossWeights, build_targets, compute_losses
from turnmodel.model import FusionConfig, StubEncoder, TurnModel
from turnmodel.validate import run_validation

log = logging.getLogger("train")


@dataclass(frozen=True)
class TrainConfig:
    run_name: str = "dev"
    out_dir: str = "runs"
    s3_prefix: str | None = None  # e.g. s3://bucket/runs/<run_name>
    init_from: str | None = None  # weights only (local path or s3://), used when no checkpoint exists yet
    shard_dirs: tuple[str, ...] = ()
    smartturn_dirs: tuple[str, ...] = ()
    manifest: str | None = None
    encoder: str = "Qwen/Qwen3-ASR-0.6B"  # or "stub" for CPU checks
    encoder_left_context_frames: int | None = None
    fusion: FusionConfig = field(default_factory=FusionConfig)
    losses: LossWeights = field(default_factory=LossWeights)
    lr_encoder: float = 2e-5
    lr_head: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_steps: int = 50000
    freeze_encoder_steps: int = 2000
    global_batch: int = 64
    micro_batch: int = 16
    crop_s: float = 20.0
    clip_ratio: float = 0.0
    agent_dropout_p: float = 0.3
    shuffle_size: int = 512  # crops buffered per loader worker; sessions are long, so keep this large
    augment: bool = True
    relabel_events: bool = False  # recompute dialog events from shard VA with the current turnprep.labels
    noncontent_p: float = 0.0  # share of training crops given non-speech bursts (INT=0 negatives)
    grad_clip: float = 1.0
    bf16: bool = True
    grad_checkpointing: bool = False
    num_workers: int = 8
    seed: int = 1234
    log_every: int = 20
    val_every: int = 1000
    val_batches: int = 50
    ckpt_every: int = 500
    keep_ckpt_every: int = 5000


def _coerce(cls: type, d: dict) -> object:
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in d:
            continue
        v = d[f.name]
        if dataclasses.is_dataclass(f.default_factory if f.default_factory is not dataclasses.MISSING else None):
            v = _coerce(f.default_factory, v)
        elif isinstance(v, list):
            v = tuple(v)
        kwargs[f.name] = v
    unknown = set(d) - {f.name for f in dataclasses.fields(cls)}
    if unknown:
        raise ValueError(f"unknown config keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**kwargs)


def load_config(path: str | None, overrides: list[str]) -> TrainConfig:
    d: dict = json.loads(Path(path).read_text()) if path else {}
    for item in overrides:
        key, _, raw = item.partition("=")
        try:
            val = json.loads(raw)
        except json.JSONDecodeError:
            val = raw
        node = d
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = val
    return _coerce(TrainConfig, d)


def fit_batch(cfg: TrainConfig, world: int) -> tuple[TrainConfig, int]:
    """Keep the effective batch fixed for any GPU count: shrink the per-GPU batch if needed, then accumulate."""
    micro = min(cfg.micro_batch, cfg.global_batch // world)
    accum = cfg.global_batch // (micro * world) if micro else 0
    if micro < 1 or accum * micro * world != cfg.global_batch:
        raise ValueError(f"global_batch {cfg.global_batch} cannot be split over {world} GPUs with micro {cfg.micro_batch}")
    return dataclasses.replace(cfg, micro_batch=micro), accum


def setup_dist() -> tuple[int, int, torch.device]:
    if "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        return rank, world, torch.device("cuda", local)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, dev


def build_model(cfg: TrainConfig) -> TurnModel:
    if cfg.encoder == "stub":
        encoder = StubEncoder()
    else:
        from turnmodel.encoder import CausalAudioEncoder

        encoder = CausalAudioEncoder.from_pretrained(
            cfg.encoder, causal=True, left_context_frames=cfg.encoder_left_context_frames
        )
        if cfg.grad_checkpointing and hasattr(encoder, "set_gradient_checkpointing"):
            encoder.set_gradient_checkpointing(True)
    return TurnModel(encoder, cfg.fusion)


def build_optimizer(model: TurnModel, cfg: TrainConfig) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    enc, head = [], []
    for name, p in model.named_parameters():
        (enc if name.startswith("encoder.") else head).append(p)
    groups = [
        {"params": enc, "lr": cfg.lr_encoder, "name": "encoder"},
        {"params": head, "lr": cfg.lr_head, "name": "head"},
    ]
    fused = torch.cuda.is_available()
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay, betas=(0.9, 0.98), fused=fused)

    def head_schedule(step: int) -> float:
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        progress = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))

    def encoder_schedule(step: int) -> float:
        # Frozen (lr 0, so neither updates nor weight decay) for the first steps, then its own warmup.
        # Freezing by learning rate keeps DDP's gradient hooks valid; requires_grad stays True.
        if step < cfg.freeze_encoder_steps:
            return 0.0
        since = step - cfg.freeze_encoder_steps
        return min(1.0, (since + 1) / cfg.warmup_steps) * head_schedule(step)

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, [encoder_schedule, head_schedule])


def build_loaders(cfg: TrainConfig, epoch: int) -> tuple[object, object, object]:
    """Returns (train_loader, train_dataset_for_state, val_loader)."""
    from turnmodel import data
    from turnmodel.augment import Augmenter, AugmentConfig

    keys = json.loads(Path(cfg.manifest).read_text()) if cfg.manifest else None
    aug = Augmenter(AugmentConfig(), seed=cfg.seed) if cfg.augment else None
    train_ds = data.DialogShards(
        list(cfg.shard_dirs), keys=set(keys["train"]) if keys else None, crop_s=cfg.crop_s, seed=cfg.seed,
        epoch=epoch, augment=aug, agent_dropout_p=cfg.agent_dropout_p, shuffle_size=cfg.shuffle_size,
        relabel_events=cfg.relabel_events, noncontent_p=cfg.noncontent_p,
    )
    clip_ds = None
    if cfg.clip_ratio > 0 and cfg.smartturn_dirs:
        clip_ds = data.SmartTurnClips(list(cfg.smartturn_dirs), seed=cfg.seed, epoch=epoch, augment=aug)
    train = data.mixed_loader(train_ds, clip_ds, cfg.clip_ratio, cfg.micro_batch, cfg.num_workers)
    val_loader = None
    if keys and keys.get("val"):
        val_ds = data.DialogShards(
            list(cfg.shard_dirs), keys=set(keys["val"]), crop_s=cfg.crop_s, seed=0, epoch=0,
            augment=None, agent_dropout_p=0.0, relabel_events=cfg.relabel_events,
        )
        val_loader = data.mixed_loader(val_ds, None, 0.0, cfg.micro_batch, max(1, cfg.num_workers // 2))
    return train, train_ds, val_loader


def train_step(model: torch.nn.Module, core: TurnModel, batches: list[dict], cfg: TrainConfig,
               device: torch.device, world: int) -> dict:
    logs: dict = {}
    for i, batch in enumerate(batches):
        wav = batch["wav"].to(device, non_blocking=True)
        va = batch["va"].to(device, non_blocking=True)
        hint = batch["va_hint_mask"].to(device, non_blocking=True)
        sync = i == len(batches) - 1
        ctx = model.no_sync() if (world > 1 and not sync) else _null()
        with ctx, torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.bf16 and device.type == "cuda"):
            out = model(wav, va, hint)
            targets = build_targets(batch, out["vap"].shape[1], core.fps)
            loss, step_logs = compute_losses(out, targets, cfg.losses)
            (loss / len(batches)).backward()
        for k, v in step_logs.items():
            logs[k] = logs.get(k, 0.0) + v / len(batches)
    return logs


class _null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *a: object) -> None:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    rank, world, device = setup_dist()
    if cfg.encoder != "stub" and device.type != "cuda":
        raise RuntimeError("CUDA not available: refusing to train the real model on CPU")
    logging.basicConfig(level=logging.INFO if rank == 0 else logging.WARNING,
                        format=f"%(asctime)s r{rank} %(levelname)s %(message)s")
    cfg, accum = fit_batch(cfg, world)
    torch.manual_seed(cfg.seed + rank)
    out_dir = Path(cfg.out_dir) / cfg.run_name
    core = build_model(cfg).to(device)
    opt, sched = build_optimizer(core, cfg)
    step, epoch, data_state = 0, 0, None
    state = checkpoint.load_latest(out_dir, cfg.s3_prefix) if rank == 0 or world == 1 else None
    if world > 1:
        holder = [state]
        dist.broadcast_object_list(holder, src=0)
        state = holder[0]
    if state:
        core.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        step, epoch, data_state = state["step"], state["epoch"], state.get("data")
        checkpoint.set_rng_state(state["rng"])
    elif cfg.init_from:
        core.load_state_dict(_load_weights(cfg.init_from, out_dir)["model"])
        if rank == 0:
            log.info("initialised weights from %s", cfg.init_from)
    model = DDP(core, device_ids=[device.index]) if world > 1 else core
    train_loader, train_ds, val_loader = build_loaders(cfg, epoch)
    if data_state and hasattr(train_ds, "load_state_dict"):
        train_ds.load_state_dict(data_state)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=2))
        log.info("world %d, micro %d, accum %d, effective batch %d, params %.1fM", world, cfg.micro_batch,
                 accum, cfg.global_batch, sum(p.numel() for p in core.parameters()) / 1e6)
    run_loop(cfg, model, core, opt, sched, train_loader, train_ds, val_loader, step, epoch, accum,
             device, rank, world, out_dir)
    if world > 1:
        dist.destroy_process_group()


def run_loop(cfg: TrainConfig, model: torch.nn.Module, core: TurnModel, opt: torch.optim.Optimizer,
             sched: torch.optim.lr_scheduler.LambdaLR, train_loader: object, train_ds: object,
             val_loader: object, step: int, epoch: int, accum: int, device: torch.device, rank: int,
             world: int, out_dir: Path) -> None:
    metrics_path = out_dir / "metrics.jsonl"
    it, t0 = iter(train_loader), time.time()
    while step < cfg.max_steps:
        batches, t_data = [], time.time()
        while len(batches) < accum:
            try:
                batches.append(next(it))
            except StopIteration:
                epoch += 1
                if hasattr(train_ds, "set_epoch"):
                    train_ds.set_epoch(epoch)
                it = iter(train_loader)
        data_wait = time.time() - t_data
        model.train()
        logs = train_step(model, core, batches, cfg, device, world)
        # Clip encoder and head separately: while the encoder is frozen (lr 0) its gradients must not
        # shrink the head's updates.
        enc_params = [p for n, p in core.named_parameters() if n.startswith("encoder.")]
        head_params = [p for n, p in core.named_parameters() if not n.startswith("encoder.")]
        gnorm = torch.nn.utils.clip_grad_norm_(head_params, cfg.grad_clip)
        enc_norm = torch.nn.utils.clip_grad_norm_(enc_params, cfg.grad_clip)
        gnorm = torch.maximum(gnorm, enc_norm)
        if not torch.isfinite(gnorm):
            raise FloatingPointError(f"non-finite gradient norm at step {step}")
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if rank == 0 and step % cfg.log_every == 0:
            logs.update(data_wait_s=round(data_wait, 3), step=step, epoch=epoch, gnorm=float(gnorm), lr=sched.get_last_lr()[-1],
                        sec_per_step=(time.time() - t0) / cfg.log_every)
            t0 = time.time()
            log.info(json.dumps(logs))
            with metrics_path.open("a") as f:
                f.write(json.dumps(logs) + "\n")
        if val_loader is not None and step % cfg.val_every == 0 and rank == 0:
            val = run_validation(core, val_loader, cfg.val_batches, device, cfg.bf16)
            val["step"] = step
            log.info("val %s", json.dumps(val))
            with metrics_path.open("a") as f:
                f.write(json.dumps({"val": val}) + "\n")
        if step % cfg.ckpt_every == 0 or step == cfg.max_steps:
            _save(cfg, core, opt, sched, train_ds, step, epoch, rank, out_dir)
        if world > 1 and step % cfg.ckpt_every == 0:
            dist.barrier()


def _load_weights(src: str, out_dir: Path) -> dict:
    if src.startswith("s3://"):
        local = out_dir / f"init-r{os.environ.get('LOCAL_RANK', '0')}.pt"
        out_dir.mkdir(parents=True, exist_ok=True)
        if not checkpoint._s3("cp", src, str(local)):
            raise FileNotFoundError(src)
        src = str(local)
    return torch.load(src, map_location="cpu", weights_only=False)


def _save(cfg: TrainConfig, core: TurnModel, opt: torch.optim.Optimizer, sched: object, train_ds: object,
          step: int, epoch: int, rank: int, out_dir: Path) -> None:
    if rank != 0:
        return
    state = {
        "model": core.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
        "step": step, "epoch": epoch, "rng": checkpoint.rng_state(), "config": dataclasses.asdict(cfg),
        "data": train_ds.state_dict() if hasattr(train_ds, "state_dict") else None,
    }
    checkpoint.save(state, out_dir, cfg.s3_prefix, step, keep_s3_copy=step % cfg.keep_ckpt_every == 0)
    if cfg.s3_prefix:
        checkpoint._s3("cp", str(out_dir / "metrics.jsonl"), f"{cfg.s3_prefix}/metrics.jsonl")


if __name__ == "__main__":
    main()
