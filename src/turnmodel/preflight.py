"""Pre-flight checks before any GPU run. CPU only. Exit code 0 means every check passed.

    python -m turnmodel.preflight --config configs/stage1.json --shards DIR [DIR ...] \
        [--manifest split.json] [--leak-report dev.json --leak-report test.json] [--out report.json]

Checks: unit tests; config and batch arithmetic for 1 and 8 GPUs; data licences; split hygiene; TurnBench
leak reports; real batches (shapes, audio/VA alignment, label balance, VAP diversity); end-to-end causality
of the real model; one real forward/backward with finite gradients; a tiny model overfitting real batches;
and a train -> checkpoint -> resume cycle through the real training entry point.
"""
import argparse
import dataclasses
import itertools
import json
import logging
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from turnmodel.losses import LossWeights, build_targets, compute_losses
from turnmodel.model import FusionConfig, StubEncoder, TurnModel
from turnmodel.targets import IGNORE
from turnmodel.train import TrainConfig, build_model, fit_batch, load_config

log = logging.getLogger("preflight")
ALLOWED_TRAIN_SOURCES = ("oto-141h", "oto-280h", "oto-task-20h", "oto-task-v2", "openyap", "smartturn-train-eng")
EVAL_ONLY_MARKERS = ("turnbench", "turn-benchmark", "smartturn-test", "mundo")


class CheckFailed(Exception):
    pass


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise CheckFailed(msg)


def check_unit_tests() -> dict:
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-m", "unit", "-p", "no:cacheprovider"],
                         capture_output=True, text=True)
    tail = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else res.stderr[-500:]
    require(res.returncode == 0, f"unit tests failed: {tail}")
    return {"summary": tail}


def check_config(cfg: TrainConfig) -> dict:
    out = {}
    for world in (1, 2, 4, 8):
        fitted, accum = fit_batch(cfg, world)
        out[f"world{world}"] = {"micro": fitted.micro_batch, "accum": accum}
    require(cfg.freeze_encoder_steps < cfg.max_steps, "encoder never unfreezes")
    require(cfg.warmup_steps < cfg.max_steps, "warmup longer than training")
    require(0.0 <= cfg.agent_dropout_p < 0.6, "agent dropout probability out of range")
    for path in (*cfg.shard_dirs, *cfg.smartturn_dirs):
        low = path.lower()
        require(not any(m in low for m in EVAL_ONLY_MARKERS), f"evaluation-only data in training paths: {path}")
        require(Path(path).name in ALLOWED_TRAIN_SOURCES, f"training source not on the licence allow-list: {path}")
    return out


def check_manifest(path: str | None) -> dict:
    if not path:
        return {"skipped": "no manifest given"}
    m = json.loads(Path(path).read_text())
    train, val, test = (set(m.get(k, [])) for k in ("train", "val", "test"))
    require(train and val and test, "manifest needs non-empty train, val and test")
    require(not (train & val) and not (train & test) and not (val & test), "keys shared between splits")
    return {"train": len(train), "val": len(val), "test": len(test), "stats": m.get("stats", {}).get("hours", {})}


def check_leak_reports(paths: list[str]) -> dict:
    if not paths:
        return {"skipped": "no leak reports given"}
    out = {}
    for p in paths:
        rep = json.loads(Path(p).read_text())
        flagged = rep.get("summary", {}).get("flagged", [])
        require(not flagged, f"TurnBench audio found in training data ({p}): {flagged[:5]}")
        out[Path(p).name] = {"conversations": rep.get("summary", {}).get("n_conversations"), "flagged": 0}
    return out


def check_labels_current(shards: list[str], relabel: bool = False) -> dict:
    """Without relabelling, stored events must equal what the current labeller produces from the stored VA
    (catches stale prep). With `relabel` (TrainConfig.relabel_events) the loader recomputes events itself:
    check that its path (data.session_events) matches the labeller and yields overlap events; stale shard
    JSON is reported, not failed."""
    import io
    import tarfile

    from turnmodel.data import session_events
    from turnprep.labels import LabelConfig, detect_events

    key = lambda e: (e["type"], e["speaker"], round(e["t"], 2))  # noqa: E731
    out = {}
    for d in shards:
        tar_path = sorted(Path(d).glob("*.tar"))[0]
        same = total = path_ok = 0
        counts: dict[str, int] = {}
        with tarfile.open(tar_path) as tar:
            members = {m.name: m for m in tar.getmembers()}
            for name, mem in members.items():
                if not name.endswith(".json"):
                    continue
                meta = json.load(tar.extractfile(mem))
                va = np.load(io.BytesIO(tar.extractfile(members[name[:-5] + ".va.npy"]).read())).astype(bool)
                fresh = detect_events(va, 50, LabelConfig(), meta.get("redacted") or None)
                same += [key(e) for e in fresh] == [key(e) for e in meta["events"]]
                total += 1
                if relabel:
                    loaded = session_events(meta, va.astype(np.uint8), relabel=True)
                    path_ok += [key(e) for e in loaded] == [key(e) for e in fresh]
                    for e in loaded:
                        counts[e["type"]] = counts.get(e["type"], 0) + 1
        require(total > 0, f"{tar_path}: no sessions")
        if relabel:
            require(path_ok == total, f"{tar_path}: loader relabelling differs from the labeller in "
                                      f"{total - path_ok}/{total} sessions")
            require(counts.get("interruption", 0) > 0 and counts.get("backchannel", 0) > 0,
                    f"{tar_path}: relabelling produced no overlap events {counts}")
            out[Path(d).name] = {"relabel_path": f"{path_ok}/{total} match", "events": counts,
                                 "stored_json_current": f"{same}/{total} (informational: relabel_events is on)"}
        else:
            require(same == total, f"{tar_path}: {total - same}/{total} sessions have stale labels")
            out[Path(d).name] = f"{same}/{total} identical"
    return out


def _loader(cfg: TrainConfig, shards: list[str], n_workers: int) -> object:
    from turnmodel import data
    from turnmodel.augment import AugmentConfig, Augmenter

    aug = Augmenter(AugmentConfig(), seed=cfg.seed) if cfg.augment else None
    ds = data.DialogShards(shards, keys=None, crop_s=cfg.crop_s, seed=cfg.seed, epoch=0, augment=aug,
                           agent_dropout_p=cfg.agent_dropout_p, shuffle_size=cfg.shuffle_size,
                           relabel_events=cfg.relabel_events, noncontent_p=cfg.noncontent_p)
    return data.mixed_loader(ds, None, 0.0, 4, n_workers)


def _alignment_db(batch: dict) -> float:
    """Median over channels of (speech-frame RMS / silence-frame RMS) in dB, on channels that kept audio."""
    ratios = []
    wav, va = batch["wav"].numpy(), batch["va"].numpy().astype(bool)
    for b in range(wav.shape[0]):
        for ch in range(2):
            if batch["va_hint_mask"][b, ch]:
                continue
            t = min(va.shape[-1], wav.shape[-1] // 320)
            frames = wav[b, ch, : t * 320].reshape(t, 320)
            rms = np.sqrt((frames ** 2).mean(1) + 1e-12)
            on, off = va[b, ch, :t], ~va[b, ch, :t]
            if on.sum() > 50 and off.sum() > 50:
                ratios.append(20 * np.log10(np.median(rms[on]) / np.median(rms[off])))
    return float(np.median(ratios)) if ratios else float("nan")


def check_batches(cfg: TrainConfig, shards: list[str], n_batches: int = 24) -> tuple[dict, list[dict]]:
    batches = list(itertools.islice(iter(_loader(cfg, shards, 2)), n_batches))
    require(len(batches) == n_batches, f"loader produced {len(batches)} of {n_batches} batches")
    fps = 12.5
    eot_pos, eot_n, int_pos, int_n, vap_classes, hint = 0, 0, 0, 0, set(), []
    align = []
    for b in batches:
        require(torch.isfinite(b["wav"]).all(), "non-finite audio after augmentation")
        require(b["wav"].abs().max() <= 1.0 + 1e-4, "audio exceeds full scale")
        require(b["wav"].shape[-1] // 320 >= b["va"].shape[-1], "VA longer than audio")
        n = b["wav"].shape[-1] // 1280
        t = build_targets(b, n, fps)
        e, i = t["eot"][t["eot"] != IGNORE], t["int"][t["int"] != IGNORE]
        eot_pos, eot_n, int_pos, int_n = eot_pos + int(e.sum()), eot_n + e.numel(), int_pos + int(i.sum()), int_n + i.numel()
        vap_classes |= set(t["vap"][t["vap"] != IGNORE].tolist())
        hint.append(float(b["va_hint_mask"].float().mean()))
        align.append(_alignment_db(b))
    stats = {
        "eot_frames": eot_n, "eot_shift_frac": eot_pos / max(eot_n, 1),
        "int_frames": int_n, "int_interrupt_frac": int_pos / max(int_n, 1),
        "vap_distinct_classes": len(vap_classes), "agent_hint_frac": float(np.mean(hint)),
        "speech_vs_silence_db": float(np.nanmedian(align)),
        "sessions_seen": len({k for b in batches for k in b["key"]}),
        "max_sessions_per_batch": max(len(set(b["key"])) for b in batches),
    }
    require(stats["max_sessions_per_batch"] >= 3, "batches are drawn from too few conversations (shuffle buffer)")
    require(eot_n > 0 and int_n > 0, "no end-of-turn or interruption labels in real batches")
    require(0.05 < stats["eot_shift_frac"] < 0.7, f"implausible shift share {stats['eot_shift_frac']:.2f}")
    require(0.05 < stats["int_interrupt_frac"] < 0.8, f"implausible interruption share {stats['int_interrupt_frac']:.2f}")
    require(len(vap_classes) >= 20, f"VAP targets nearly constant ({len(vap_classes)} classes)")
    require(stats["speech_vs_silence_db"] > 6.0, f"audio and VA look misaligned ({stats['speech_vs_silence_db']:.1f} dB)")
    return stats, batches


def check_causality(model: TurnModel) -> dict:
    model.eval()
    torch.manual_seed(0)
    sr, cut_s = 16000, 3.0
    wav = torch.randn(1, 2, 6 * sr) * 0.1
    va = (torch.rand(1, 2, 300) > 0.5).to(torch.uint8)
    wav2, va2 = wav.clone(), va.clone()
    wav2[..., int(cut_s * sr):] = torch.randn_like(wav2[..., int(cut_s * sr):]) * 0.1
    va2[..., int(cut_s * 50):] = 1 - va2[..., int(cut_s * 50):]
    hint = torch.tensor([[False, True]])
    with torch.no_grad():
        a, b = model(wav, va, hint), model(wav2, va2, hint)
    k = int(cut_s * model.fps)
    past = max(float((a[x][..., :k] - b[x][..., :k]).abs().max()) for x in ("eot", "int"))
    past = max(past, float((a["vap"][:, :k] - b["vap"][:, :k]).abs().max()))
    future = float((a["eot"][..., k:] - b["eot"][..., k:]).abs().max())
    require(past < 1e-4, f"model output before {cut_s}s changed when later audio changed (max diff {past:.2e})")
    require(future > 1e-4, "model ignores audio after the cut: causality test has no teeth")
    require(a["eot"].shape[-1] == 6 * sr // 1280, "frame count does not match samples // 1280 (12.5 Hz)")
    return {"past_max_diff": past, "future_max_diff": future, "fps": model.fps}


def check_real_step(model: TurnModel, batch: dict) -> dict:
    model.train()
    sub = {k: (v[:2].clone() if torch.is_tensor(v) else v[:2]) for k, v in batch.items()}
    sub["va_hint_mask"][0] = torch.tensor([False, True])  # exercise the agent-hint path too
    sub["wav"][0, 1] = 0.0
    t0 = time.time()
    out = model(sub["wav"], sub["va"], sub["va_hint_mask"])
    loss, logs = compute_losses(out, build_targets(sub, out["vap"].shape[1], model.fps), LossWeights())
    loss.backward()
    bad = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    no_grad = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    require(torch.isfinite(loss), "non-finite loss on a real batch")
    require(not bad, f"non-finite gradients: {bad[:5]}")
    require(not no_grad, f"parameters without gradients: {no_grad[:5]}")
    model.zero_grad(set_to_none=True)
    return {"loss": logs, "seconds_cpu": round(time.time() - t0, 1)}


def check_overfit(batches: list[dict], steps: int = 150) -> dict:
    torch.manual_seed(0)
    model = TurnModel(StubEncoder(12.5, 64), FusionConfig(d_model=64, n_layers=2, n_heads=4, dropout=0.0))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    fixed = batches[:2]
    first = last = None
    for step in range(steps):
        b = fixed[step % len(fixed)]
        out = model(b["wav"], b["va"], b["va_hint_mask"])
        loss, _ = compute_losses(out, build_targets(b, out["vap"].shape[1], model.fps), LossWeights())
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = loss.item() if first is None else first
        last = loss.item()
    require(last < 0.6 * first, f"tiny model failed to fit 2 real batches ({first:.3f} -> {last:.3f})")
    return {"first": first, "last": last}


def check_resume(shards: list[str]) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        common = [sys.executable, "-m", "turnmodel.train", "--set", "encoder=stub", f"out_dir={tmp}", "run_name=pf",
                  f"shard_dirs={json.dumps(shards)}", "global_batch=2", "micro_batch=2", "num_workers=0",
                  "crop_s=10.0", "warmup_steps=2", "freeze_encoder_steps=1", "log_every=1", "ckpt_every=3",
                  "fusion.d_model=32", "fusion.n_layers=1", "fusion.n_heads=4", "bf16=false"]
        for steps in (3, 5):
            res = subprocess.run(common + [f"max_steps={steps}"], capture_output=True, text=True)
            require(res.returncode == 0, f"training entry point failed: {res.stderr[-800:]}")
        lines = [json.loads(x) for x in (Path(tmp) / "pf" / "metrics.jsonl").read_text().splitlines()]
        steps = [x["step"] for x in lines if "step" in x and "val" not in x]
        require(steps == [1, 2, 3, 4, 5], f"resume did not continue the step count: {steps}")
        state = torch.load(Path(tmp) / "pf" / "latest.pt", map_location="cpu", weights_only=False)
        require(state["step"] == 5 and state["data"] is not None, "checkpoint lacks step or data state")
    return {"steps": steps}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--shards", nargs="+", required=True, help="local prepared shard dirs (a sample is enough)")
    ap.add_argument("--manifest")
    ap.add_argument("--leak-report", action="append", default=[])
    ap.add_argument("--skip-real-encoder", action="store_true")
    ap.add_argument("--out", default="preflight.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config, [])
    report: dict = {"config": args.config, "checks": {}}
    batches: list[dict] = []

    def run(name: str, fn: Callable[[], object]) -> None:
        t0 = time.time()
        try:
            result = fn()
            report["checks"][name] = {"ok": True, "seconds": round(time.time() - t0, 1), "result": result}
            log.info("PASS %s %s", name, json.dumps(result, default=str)[:300])
        except Exception as exc:  # report every failure, keep checking
            report["checks"][name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            log.error("FAIL %s: %s", name, exc)

    run("unit_tests", check_unit_tests)
    run("config", lambda: check_config(cfg))
    run("manifest", lambda: check_manifest(args.manifest))
    run("leak_reports", lambda: check_leak_reports(args.leak_report))

    def batches_check() -> dict:
        stats, got = check_batches(cfg, args.shards)
        batches.extend(got)
        return stats

    run("labels_current", lambda: check_labels_current(args.shards, cfg.relabel_events))
    run("real_batches", batches_check)
    if not args.skip_real_encoder:
        model = build_model(dataclasses.replace(cfg, grad_checkpointing=False))
        run("causality_real_model", lambda: check_causality(model))
        if batches:
            run("real_forward_backward", lambda: check_real_step(model, batches[0]))
    if batches:
        run("overfit_real_batches", lambda: check_overfit(batches))
    run("train_checkpoint_resume", lambda: check_resume(args.shards))
    report["ok"] = all(c["ok"] for c in report["checks"].values())
    Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    log.info("PRE-FLIGHT %s -> %s", "PASSED" if report["ok"] else "FAILED", args.out)
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
