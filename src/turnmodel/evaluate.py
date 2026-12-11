"""Checkpoint evaluation: does each training stage actually improve the model?

    python -m turnmodel.evaluate --checkpoints A B C [--baseline vad init] \\
        --sets val test test_phone turnbench_dev --split split.json --shard-dirs DIR ... \\
        [--turnbench-dev-dir DIR] --out report.json [--device cuda]

- val / test: whole held-out conversations (split.json keys), predicted with infer.predict_long and scored
  at TurnBench-v2-style decision items (+0/+200/+500 ms): AUC and balanced accuracy for EOT and INT with
  95% conversation-bootstrap CIs. bAcc uses each system's best threshold at +200 ms on val.
  Events come from the shard JSON, or with --relabel-events are recomputed from VA by the current labeller.
  Diagnostic INT subsets (eval_metrics.DIAG_ITEM_KEYS) are reported alongside: interruptions the interrupted
  speaker talks through for > 1.5 s, and backchannels longer than 1 s.
- test_phone: the test conversations through a fixed, seeded telephone channel (eval_data.phone_sim).
- turnbench_dev: official turnbench.v2 scorer on the dev split (evaluation only, never train on it).
- Baselines: `vad` (Silero heuristic, turnbench_vad_baseline) and `init` (same config as the first
  checkpoint or --init-config: pretrained causal encoder, seeded random fusion/heads).
- Verdicts for consecutive systems ([init,] A, B, C) and each checkpoint vs vad on EOT AUC@200 and
  INT AUC@200: significant when the paired bootstrap CI of the difference excludes 0.
Predictions are cached per (system, set, conversation) under --cache-dir, so re-runs only score.
Writes report.json and report.md.
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import itertools
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from turnmodel import eval_data as ed
from turnmodel import eval_metrics as em
from turnmodel.infer import (
    TurnModelPredictor,
    build_untrained,
    checkpoint_identity,
    config_from_dict,
    fetch,
    load_bundle,
    predict_long,
    read_checkpoint,
)
from turnmodel.model import TurnModel
from turnmodel.train import TrainConfig

log = logging.getLogger("evaluate")

HELD_OUT = {"val": "val", "test": "test", "test_phone": "test"}  # set -> split.json key
SETS = (*HELD_OUT, "turnbench_dev")
DEFAULT_EVAL_CACHE = Path.home() / ".cache" / "turnmodel" / "eval"
CACHE_VERSION = 2
# Source files whose change alters predictions: their hash is part of every cache key, so a fix to windowing,
# the phone simulation, the model or the VAD baseline never reuses stale probabilities.
_PREDICTION_SOURCES = ("infer.py", "eval_data.py", "augment.py", "model.py", "encoder.py",
                       "turnbench_vad_baseline.py")


def _code_hash() -> str:
    h = hashlib.sha1()
    for name in _PREDICTION_SOURCES:
        h.update((Path(__file__).parent / name).read_bytes())
    return h.hexdigest()[:12]


@dataclass(frozen=True, eq=False)
class System:
    label: str
    kind: str  # "checkpoint" | "init" | "vad"
    ident: str  # content id used for the prediction cache
    source: str | None = None
    config: TrainConfig | None = None
    step: int | None = None


# ---------------------------------------------------------------------------- systems


def _meta(src: str, cache: Path) -> tuple[str, dict]:
    """(identity, {"config", "step"}) of a checkpoint. Cached per identity so re-runs never re-download just
    to read them; on a first download the identity is the one fetch verified (latest.pt may move on)."""
    ident = checkpoint_identity(src)
    path = cache / "meta" / f"{ident}.json"
    if not path.is_file():
        local = fetch(src, cache / "ckpt")
        if src.startswith("s3://"):
            ident = local.name.split("-", 1)[0]
            path = cache / "meta" / f"{ident}.json"
        _, cfg, step = read_checkpoint(local)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"source": src, "config": cfg, "step": step}, indent=1, default=str))
    return ident, json.loads(path.read_text())


def _ckpt_label(src: str, step: int | None) -> str:
    parts = src.rstrip("/").split("/")
    run = parts[-3] if len(parts) >= 3 and parts[-2] == "ckpt" else parts[-2] if len(parts) >= 2 else ""
    name = parts[-1].removesuffix(".pt")
    label = f"{run}/{name}" if run else name
    return label if step is None or f"{step:07d}" in name else f"{label}@{step}"


def make_systems(args: argparse.Namespace) -> list[System]:
    cache = Path(args.cache_dir)
    ckpts = []
    for src in args.checkpoints:
        ident, meta = _meta(src, cache)
        cfg = config_from_dict(meta["config"]) if meta.get("config") else None
        ckpts.append(System(_ckpt_label(src, meta.get("step")), "checkpoint", ident, src, cfg, meta.get("step")))
    systems = []
    if "vad" in args.baseline:
        systems.append(System("vad", "vad", "vad-v1"))
    if "init" in args.baseline:
        cfg = config_from_dict(json.loads(Path(args.init_config).read_text())) if args.init_config else \
            next((s.config for s in ckpts if s.config), None)
        if cfg is None:
            raise ValueError("--baseline init needs --init-config or a checkpoint that carries its config")
        digest = hashlib.sha1(json.dumps(dataclasses.asdict(cfg), sort_keys=True, default=str).encode()).hexdigest()
        systems.append(System("init", "init", f"init-{digest[:12]}", config=cfg))
    systems += ckpts
    labels = [s.label for s in systems]
    return [dataclasses.replace(s, label=f"{s.label}#{s.ident[:6]}") if labels.count(s.label) > 1 else s
            for s in systems]


class Runner:
    """Lazily loads each system's model once and runs it on two-channel 16 kHz audio."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._models: dict[str, object] = {}
        self.timing: dict[str, list[float]] = {}  # label -> [compute seconds, audio seconds]

    def _get(self, s: System) -> object:
        if s.ident not in self._models:
            if s.kind == "vad":
                threads = torch.get_num_threads()  # importing silero_vad forces 1 thread process-wide
                from turnmodel.turnbench_vad_baseline import VadBaseline

                self._models[s.ident] = VadBaseline()
                torch.set_num_threads(threads)
            elif s.kind == "init":
                self._models[s.ident] = build_untrained(s.config, pretrained_encoder=True).to(self.device).eval()
            else:
                self._models[s.ident] = load_bundle(s.source, self.device, cache_dir=Path(self.args.cache_dir) / "ckpt",
                                                    expect_identity=s.ident).model
        return self._models[s.ident]

    def predict(self, s: System, wav: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        start, model, a = time.perf_counter(), self._get(s), self.args
        if isinstance(model, TurnModel):
            probs = predict_long(model, wav[0], wav[1], 16_000, a.window_s, a.context_s, a.batch_windows, not a.no_amp)
            fps = model.fps
        else:
            pred = model(wav[0], wav[1], 16_000)
            fps = float(pred["fps"])
            probs = {t: np.stack([pred[t][1], pred[t][2]]).astype(np.float32) for t in em.TASKS}
        t = self.timing.setdefault(s.label, [0.0, 0.0])
        t[0] += time.perf_counter() - start
        t[1] += wav.shape[1] / 16_000
        return fps, probs

    def turnbench_predictor(self, s: System) -> object:
        model, a = self._get(s), self.args
        if isinstance(model, TurnModel):
            return TurnModelPredictor(model, None, a.window_s, a.context_s, a.batch_windows, not a.no_amp)
        return model

    def release(self, s: System) -> None:
        self._models.pop(s.ident, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------- prediction cache


def settings_tag(args: argparse.Namespace, set_name: str) -> str:
    raw = {"v": CACHE_VERSION, "code": _code_hash(), "window_s": args.window_s, "context_s": args.context_s, "amp": not args.no_amp,
           "max_seconds": args.max_seconds, "phone_seed": args.phone_seed if set_name == "test_phone" else None,
           "limit": args.limit if set_name == "turnbench_dev" else None}  # held-out caches are per conversation
    return f"{set_name}-" + hashlib.sha1(json.dumps(raw, sort_keys=True).encode()).hexdigest()[:10]


def _pred_path(args: argparse.Namespace, s: System, set_name: str, key: str) -> Path:
    return Path(args.cache_dir) / "preds" / s.ident / settings_tag(args, set_name) / f"{key}.npz"


def _load_pred(path: Path) -> tuple[float, dict[str, np.ndarray]] | None:
    if not path.is_file():
        return None
    with np.load(path) as z:
        return float(z["fps"]), {t: z[t] for t in em.TASKS}


def _save_pred(path: Path, fps: float, probs: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, fps=np.float64(fps), **probs)
    tmp.replace(path)


# ---------------------------------------------------------------------------- sets


def run_held_out(set_name: str, keys: list[str], index: dict, systems: list[System], runner: Runner,
                 args: argparse.Namespace) -> dict[str, list[em.ConvScores]]:
    """{system label: per-conversation item scores, in `keys` order}."""
    out: dict[str, list[em.ConvScores]] = {s.label: [] for s in systems}
    for n, key in enumerate(keys, 1):
        cached = {s.label: _load_pred(_pred_path(args, s, set_name, key)) for s in systems}
        todo = [s for s in systems if cached[s.label] is None]
        session = ed.read_session(index, key, audio=bool(todo), max_seconds=args.max_seconds,
                                  relabel=args.relabel_events)
        wav = session.wav
        if todo and set_name == "test_phone":
            wav = ed.phone_sim(wav, key, args.phone_seed)
        events = ed.scorable_events(session)
        items_by_fps: dict[tuple[float, int], dict] = {}
        for s in systems:
            pred = cached[s.label]
            if pred is None:
                pred = runner.predict(s, wav)
                _save_pred(_pred_path(args, s, set_name, key), *pred)
            fps, probs = pred
            shape_key = (fps, probs["eot"].shape[1])
            if shape_key not in items_by_fps:
                items_by_fps[shape_key] = em.decision_items(session.va, events, fps, shape_key[1])
            out[s.label].append(em.score_items(probs, items_by_fps[shape_key]))
        log.info("%s %d/%d %s (%.0f s audio, %d computed, %d cached)", set_name, n, len(keys), key,
                 session.va.shape[1] / ed.VA_HZ, len(todo), len(systems) - len(todo))
    return out


def _official_to_metrics(scores: dict) -> dict:
    if "error" in scores:
        return {"metrics": {}, "n": {}, "error": scores["error"]}
    metrics, counts = {}, {}
    for key, value in scores.items():
        parts = key.split("_")
        if len(parts) < 3:
            continue
        task, kind, *rest = parts
        if kind in ("auc", "bacc", "n") and rest and rest[0].endswith("ms"):
            ms = rest[0].removesuffix("ms")
            if kind == "n":
                counts[f"{task}@{ms}"] = list(value)
            else:
                metrics[f"{task}_{kind}@{ms}"] = {"value": value, "ci": None}
    return {"metrics": metrics, "n": counts, "threshold_source": "official best-on-dev @200",
            "thresholds": {t: scores.get(f"{t}_threshold") for t in em.TASKS}}


def _predict_turnbench_dev(todo: list[System], dirs: dict[str, Path], runner: Runner, args: argparse.Namespace) -> None:
    """Decode each dev conversation once and run every pending system on it; write submission files."""
    from turnmodel import turnbench_eval as tb

    convs = ed.iter_turnbench_dir(args.turnbench_dev_dir) if args.turnbench_dev_dir else tb.load_turnbench("dev")
    preds: dict[str, list] = {s.label: [] for s in todo}
    predictors = {s.label: runner.turnbench_predictor(s) for s in todo}
    for i, conv in enumerate(convs):
        if args.limit is not None and i >= args.limit:
            break
        for s in todo:
            preds[s.label].extend(tb.predict_split(predictors[s.label], [conv]))
    for s in todo:
        tb.write_submission(preds[s.label], dirs[s.label], "dev")


def run_turnbench_dev(systems: list[System], runner: Runner, args: argparse.Namespace) -> dict[str, dict]:
    """Official turnbench.v2 dev scores per system. Scoring failures are reported, not raised, so the
    held-out results still get written; a re-run re-scores the cached submission files."""
    from turnmodel import turnbench_eval as tb

    dirs = {s.label: Path(args.cache_dir) / "preds" / s.ident / settings_tag(args, "turnbench_dev") for s in systems}
    scored = {s.label: dirs[s.label] / "scores.json" for s in systems}
    todo = [s for s in systems if not scored[s.label].is_file()
            and not all(p.is_file() for p in tb.submission_paths(dirs[s.label], "dev").values())]
    if todo:
        _predict_turnbench_dev(todo, dirs, runner, args)
    out = {}
    for s in systems:
        if not scored[s.label].is_file():
            try:
                scores = tb.score_dev(dirs[s.label]) if args.limit is None else {}
            except Exception as exc:  # scorer env (uv, git, network): keep the rest of the report
                log.exception("turnbench_dev scoring failed for %s", s.label)
                out[s.label] = _official_to_metrics({"error": f"{type(exc).__name__}: {exc}"[:2000]})
                continue
            scored[s.label].write_text(json.dumps(scores, indent=1))
        out[s.label] = _official_to_metrics(json.loads(scored[s.label].read_text()))
    return out


# ---------------------------------------------------------------------------- report


def build_report(systems: list[System], held_out: dict[str, dict], dev: dict | None, args: argparse.Namespace,
                 runner: Runner) -> dict:
    thresholds = {s.label: (em.pick_thresholds(held_out["val"][s.label]), "val") if "val" in held_out else None
                  for s in systems}
    results, stats = {}, {}
    for set_name, by_system in held_out.items():
        n_conv = len(next(iter(by_system.values())))
        boot = em.bootstrap_indices(n_conv, args.bootstrap if n_conv >= args.min_conversations else 0, args.seed)
        if n_conv < args.min_conversations:
            log.warning("%s: only %d conversations (< %d): no CIs or significance verdicts", set_name, n_conv,
                        args.min_conversations)
        results[set_name] = {}
        for s in systems:
            thr, src = thresholds[s.label] or (em.pick_thresholds(by_system[s.label]), "own set (optimistic)")
            metrics, point, reps = em.summarize(by_system[s.label], thr, boot)
            stats[(set_name, s.label)] = (point, reps)
            results[set_name][s.label] = {"metrics": metrics, "n": em.item_counts(by_system[s.label]),
                                          "thresholds": thr, "threshold_source": src,
                                          "conversations": len(by_system[s.label])}
    if dev is not None:
        results["turnbench_dev"] = dev
        for label, res in dev.items():
            values = [(res["metrics"].get(m) or {}).get("value") for m in em.METRICS]
            point = np.array([np.nan if v is None else v for v in values], dtype=float)
            stats[("turnbench_dev", label)] = (point, np.zeros((0, len(em.METRICS))))
    comparisons = []
    learned = [s for s in systems if s.kind != "vad"]
    pairs = [(a, b, "consecutive") for a, b in itertools.pairwise(learned)]
    pairs += [(a, b, "vs_vad") for a in systems if a.kind == "vad" for b in systems if b.kind == "checkpoint"]
    for set_name in results:
        for a, b, kind in pairs:
            cmp = em.paired(*stats[(set_name, a.label)], *stats[(set_name, b.label)])
            comparisons.append({"set": set_name, "a": a.label, "b": b.label, "kind": kind, **cmp})
    speed = {label: {"sec_per_audio_min": 60 * c / a if a else None, "audio_min": a / 60}
             for label, (c, a) in runner.timing.items()}
    return {
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "settings": json.loads(json.dumps(vars(args), default=str)),
        "systems": [{"label": s.label, "kind": s.kind, "source": s.source, "step": s.step, "id": s.ident}
                    for s in systems],
        "primary_metrics": list(em.PRIMARY), "results": results, "comparisons": comparisons, "speed": speed,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoints", nargs="*", default=[], help="local paths or s3:// URIs, in training order")
    ap.add_argument("--baseline", nargs="*", default=[], choices=["vad", "init"])
    ap.add_argument("--init-config", help="TrainConfig JSON for the init baseline (default: first checkpoint's)")
    ap.add_argument("--sets", nargs="+", default=["val", "test", "test_phone"], choices=SETS)
    ap.add_argument("--split", type=Path, help="split.json with val/test keys")
    ap.add_argument("--shard-dirs", nargs="*", type=Path, default=[], help="dirs holding the prepared *.tar shards")
    ap.add_argument("--turnbench-dev-dir", type=Path, help="local TurnBench dev parquet dir (else HF download)")
    ap.add_argument("--out", type=Path, required=True, help="report JSON path (markdown written next to it)")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_EVAL_CACHE)
    ap.add_argument("--device", default=None)
    ap.add_argument("--window-s", type=float, default=60.0)
    ap.add_argument("--context-s", type=float, default=30.0)
    ap.add_argument("--batch-windows", type=int, default=1)
    ap.add_argument("--no-amp", action="store_true", help="disable bf16 autocast on CUDA")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-conversations", type=int, default=5,
                    help="fewer conversations than this in a set: report no CI / verdict (bootstrap unreliable)")
    ap.add_argument("--phone-seed", type=int, default=0)
    ap.add_argument("--limit", type=int, help="first N conversations per set (smoke tests)")
    ap.add_argument("--max-seconds", type=float, help="score only each conversation's first N seconds (smoke)")
    ap.add_argument("--relabel-events", action="store_true",
                    help="score held-out sets with events recomputed from VA by the current turnprep.labels "
                         "(as TrainConfig.relabel_events), not the shard JSON's; AUCs under the two label "
                         "definitions are not comparable")
    ap.add_argument("--prune-downloads", action="store_true", help="delete downloaded checkpoints when done")
    args = ap.parse_args(argv)
    if not args.checkpoints and not args.baseline:
        ap.error("nothing to evaluate: give --checkpoints and/or --baseline")
    if any(s in HELD_OUT for s in args.sets) and (args.split is None or not args.shard_dirs):
        ap.error("val/test/test_phone need --split and --shard-dirs")
    return args


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    systems = make_systems(args)
    trained_relabelled = [s.label for s in systems if s.config is not None and s.config.relabel_events]
    if trained_relabelled and not args.relabel_events:
        log.warning("%s trained with relabel_events but held-out sets use the shard's stored events; "
                    "pass --relabel-events to score with the labels they were trained on", trained_relabelled)
    runner = Runner(args)
    log.info("systems: %s; sets: %s; device %s", [s.label for s in systems], args.sets, runner.device)
    held_out: dict[str, dict] = {}
    if any(s in HELD_OUT for s in args.sets):
        index = ed.build_index(args.shard_dirs)
        for set_name in [s for s in HELD_OUT if s in args.sets]:  # val first: it sets the thresholds
            keys = ed.load_split(args.split, HELD_OUT[set_name])[: args.limit]
            missing = [k for k in keys if k not in index]
            if missing:
                raise KeyError(f"{set_name}: {len(missing)} keys not in shards, e.g. {missing[:3]}")
            held_out[set_name] = run_held_out(set_name, keys, index, systems, runner, args)
    dev = run_turnbench_dev(systems, runner, args) if "turnbench_dev" in args.sets else None
    for s in systems:
        runner.release(s)
        if args.prune_downloads and s.source and s.source.startswith("s3://"):
            for f in (Path(args.cache_dir) / "ckpt").glob(f"{s.ident}-*"):
                f.unlink()
    report = build_report(systems, held_out, dev, args, runner)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, allow_nan=False))
    md = args.out.with_suffix(".md")
    md.write_text(em.markdown(report))
    log.info("wrote %s and %s\n%s", args.out, md, md.read_text())
    return report


if __name__ == "__main__":
    main()
