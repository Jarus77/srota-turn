"""TurnBench v2 evaluation harness: load the benchmark audio, run a two-channel
predictor, write the four per-frame probability files, check and score them.

TurnBench v2 (https://github.com/SesameAILabs/turnbench, docs/V2.md) scores
per-frame probabilities per speaker at hidden decision points:

    probs-eot.json / probs-test-eot.json   P(this speaker's turn is ending)
    probs-int.json / probs-test-int.json   P(this speaker is taking the floor)

Schema (turnbench/sweep.py, pydantic, extra keys forbidden)::

    {"schema_version": 1, "task": "eot" | "int", "frame_rate_hz": <fps>,
     "probs": [{"conversation_id": "20",
                "speaker_1": {"prob": [...]}, "speaker_2": {"prob": [...]}}, ...]}

Each array holds exactly floor(duration_s * fps) values in [0, 1]; frame i covers
[i / fps, (i + 1) / fps) and the scorer reads the last frame that ends by the
decision time. Values must be causal (depend on audio up to the frame's end).

The official check/score CLIs run inside the turnbench repo's own uv environment
(its pinned deps clash with ours), located via $TURNBENCH_DIR or cloned on demand.

DATA LICENSE: the TurnBench audio is non-commercial, evaluation only. Never train
or fit anything on it.

    python -m turnmodel.turnbench_eval --predictor vad_baseline --split dev --out runs/vad
    python -m turnmodel.turnbench_eval --predictor turnmodel --checkpoint s3://.../latest.pt --split dev --out runs/tm
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
import subprocess
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypedDict

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
SPEAKERS = (1, 2)
TASKS = ("eot", "int")
PROB_DECIMALS = 4
# (HF repo, pinned revision). Dev is pinned to the revision turnbench scores against
# (turnbench/data.py DEV_REVISION); test to the sha current when this was written.
DATASETS = {
    "dev": ("mundo-ai/turn-benchmark-dev", "8fa18a24be51528a45397b35cbcaecd84202062b"),
    "test": ("mundo-ai/turn-benchmark-test", "0c12a77a0134449757e4fd4144913bfcff0c376d"),
}
FILE_PREFIX = {"dev": "probs", "test": "probs-test"}
TURNBENCH_REPO = "https://github.com/SesameAILabs/turnbench"
TURNBENCH_COMMIT = "56d2bce5a95a5053d3d320b5dd988e536b189a19"
DEFAULT_TURNBENCH_DIR = Path.home() / ".cache" / "turnmodel" / "turnbench-src"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "turnmodel" / "turnbench-data"


# ---- data ----------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Conversation:
    """One benchmark conversation: both channels as mono float32 at 16 kHz.
    `duration_s` is the source header duration (48 kHz frames / rate), the same
    number turnbench's durations-{split}.json holds and frame counts derive from."""

    conversation_id: str
    speaker_1: np.ndarray
    speaker_2: np.ndarray
    duration_s: float


def shard_names(split: str) -> list[str]:
    from huggingface_hub import HfApi

    repo, revision = DATASETS[split]
    files = HfApi().list_repo_files(repo, revision=revision, repo_type="dataset")
    return sorted(name for name in files if name.endswith(".parquet"))


def download_shard(split: str, name: str, cache_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    repo, revision = DATASETS[split]
    local_dir = cache_dir / split
    path = hf_hub_download(repo, name, repo_type="dataset", revision=revision, local_dir=local_dir)
    return Path(path)


def decode_channel(data: bytes) -> tuple[np.ndarray, float]:
    """Decode one encoded channel to (mono float32 at SAMPLE_RATE, header duration_s)."""
    wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    mono = wav.mean(axis=1) if wav.shape[1] > 1 else wav[:, 0]
    resampled = soxr.resample(mono, sr, SAMPLE_RATE, quality="HQ").astype(np.float32)
    return resampled, wav.shape[0] / sr


def iter_shard(path: Path) -> Iterator[Conversation]:
    """Conversations of one parquet shard, one row in memory at a time."""
    columns = ["conversation_id", "speaker_1_audio", "speaker_2_audio"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1, columns=columns):
        row = batch.to_pylist()[0]
        ch1, dur1 = decode_channel(row["speaker_1_audio"]["bytes"])
        ch2, dur2 = decode_channel(row["speaker_2_audio"]["bytes"])
        if abs(dur1 - dur2) > 1e-6:
            logger.warning("conversation %s: channel durations differ (%.4f vs %.4f)", row["conversation_id"], dur1, dur2)
        yield Conversation(str(row["conversation_id"]), ch1, ch2, dur1)


def load_turnbench(split: str, cache_dir: Path = DEFAULT_CACHE_DIR, delete_shards: bool = False) -> Iterator[Conversation]:
    """Yield every conversation of `split` ("dev" or "test"), downloading parquet
    shards into `cache_dir/<split>` on demand. `delete_shards` removes each shard
    once consumed (test is 13.3 GB). Uses the 48 kHz FLAC columns, never *_preview."""
    if split not in DATASETS:
        raise ValueError(f"unknown split {split!r}; expected one of {sorted(DATASETS)}")
    for name in shard_names(split):
        path = download_shard(split, name, Path(cache_dir))
        logger.info("reading %s", path)
        yield from iter_shard(path)
        if delete_shards:
            path.unlink()
            logger.info("deleted %s", path)


# ---- predictor contract -----------------------------------------------------------


class Prediction(TypedDict):
    """Predictor output: per-speaker per-frame probabilities, frame i covering
    [i / fps, (i + 1) / fps). Keys of "eot"/"int" are speaker numbers 1 and 2."""

    fps: float
    eot: dict[int, np.ndarray]
    int: dict[int, np.ndarray]


class Predictor(Protocol):
    """A causal two-channel turn-taking model. `ch1`/`ch2` are speaker_1/speaker_2
    mono float32 at `sr`; returns probabilities for both speakers."""

    def __call__(self, ch1: np.ndarray, ch2: np.ndarray, sr: int) -> Prediction: ...


@dataclass(frozen=True, eq=False)
class ConversationPrediction:
    conversation_id: str
    duration_s: float
    prediction: Prediction


def predict_split(predictor: Predictor, conversations: Iterable[Conversation]) -> list[ConversationPrediction]:
    results = []
    for conv in conversations:
        start = time.perf_counter()
        prediction = predictor(conv.speaker_1, conv.speaker_2, SAMPLE_RATE)
        logger.info("conversation %s (%.0f s audio) in %.1f s", conv.conversation_id, conv.duration_s, time.perf_counter() - start)
        results.append(ConversationPrediction(conv.conversation_id, conv.duration_s, prediction))
    return results


# ---- submission files ---------------------------------------------------------------


def frame_count(duration_s: float, fps: float) -> int:
    """turnbench.sweep.frame_count: the canonical grid length."""
    return math.floor(duration_s * fps)


def fit_to_grid(prob: np.ndarray, n_frames: int, label: str) -> np.ndarray:
    """Clip to [0, 1] and truncate / edge-pad (causal: repeats the last value) to
    the canonical frame count. Large mismatches mean a misaligned time axis."""
    prob = np.nan_to_num(np.asarray(prob, dtype=np.float64), nan=0.0)
    if abs(len(prob) - n_frames) > 2:
        logger.warning("%s: %d frames, grid has %d; fitting", label, len(prob), n_frames)
    if len(prob) == 0:
        prob = np.zeros(1)
    fitted = prob[:n_frames] if len(prob) >= n_frames else np.pad(prob, (0, n_frames - len(prob)), mode="edge")
    return np.round(np.clip(fitted, 0.0, 1.0), PROB_DECIMALS)


def submission_paths(out_dir: Path, split: str) -> dict[str, Path]:
    return {task: Path(out_dir) / f"{FILE_PREFIX[split]}-{task}.json" for task in TASKS}


def common_fps(predictions: list[ConversationPrediction]) -> float:
    rates = {float(p.prediction["fps"]) for p in predictions}
    if len(rates) != 1:
        raise ValueError(f"all conversations must share one fps, got {sorted(rates)}")
    return rates.pop()


def write_probs_file(path: Path, task: str, fps: float, predictions: list[ConversationPrediction]) -> None:
    """Stream one probabilities file (avoids building tens of MB of JSON in memory)."""
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f'{{"schema_version": 1, "task": "{task}", "frame_rate_hz": {json.dumps(fps)}, "probs": [')
        for index, item in enumerate(predictions):
            n_frames = frame_count(item.duration_s, fps)
            speakers = {
                f"speaker_{s}": {"prob": fit_to_grid(item.prediction[task][s], n_frames, f"{task} {item.conversation_id}/{s}").tolist()}
                for s in SPEAKERS
            }
            entry = {"conversation_id": item.conversation_id, **speakers}
            handle.write(("," if index else "") + json.dumps(entry, separators=(",", ":")))
        handle.write("]}\n")


def write_submission(predictions: Iterable[ConversationPrediction], out_dir: Path, split: str) -> dict[str, Path]:
    """Write `probs[-test]-{eot,int}.json` for `split` into `out_dir`; returns task -> path."""
    if split not in FILE_PREFIX:
        raise ValueError(f"unknown split {split!r}")
    items = sorted(predictions, key=lambda p: int(p.conversation_id))
    ids = [p.conversation_id for p in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate conversation_ids in predictions")
    fps = common_fps(items)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    paths = submission_paths(out_dir, split)
    for task, path in paths.items():
        write_probs_file(path, task, fps, items)
        logger.info("wrote %s (%d conversations, %.1f MB)", path, len(items), path.stat().st_size / 1e6)
    return paths


# ---- official check / score ----------------------------------------------------------


def resolve_turnbench_dir(turnbench_dir: Path | None = None) -> Path:
    """The turnbench checkout: argument, else $TURNBENCH_DIR, else a pinned clone
    under ~/.cache/turnmodel (cloned on first use)."""
    path = Path(turnbench_dir or os.environ.get("TURNBENCH_DIR") or DEFAULT_TURNBENCH_DIR)
    if not (path / "turnbench" / "v2" / "score.py").exists():
        logger.info("cloning %s@%s into %s", TURNBENCH_REPO, TURNBENCH_COMMIT[:8], path)
        subprocess.run(["git", "clone", "--quiet", TURNBENCH_REPO, str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--quiet", TURNBENCH_COMMIT], check=True)
    return path


def run_turnbench(args: list[str], turnbench_dir: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run `python <args>` inside the turnbench repo's own uv environment."""
    root = resolve_turnbench_dir(turnbench_dir)
    command = ["uv", "run", "--quiet", "--project", str(root), "--directory", str(root), "python", *args]
    return subprocess.run(command, capture_output=True, text=True, check=False)


def official_durations(split: str, turnbench_dir: Path | None = None) -> dict[str, float]:
    """{conversation_id: duration_s} from turnbench's committed durations-{split}.json."""
    path = resolve_turnbench_dir(turnbench_dir) / "turnbench" / f"durations-{split}.json"
    return json.loads(path.read_text(encoding="utf-8"))["durations"]


def check_submission(out_dir: Path, turnbench_dir: Path | None = None) -> tuple[bool, str]:
    """`python -m turnbench.v2.check <dir>`: requires all four files (dev AND test)."""
    result = run_turnbench(["-m", "turnbench.v2.check", str(Path(out_dir).resolve())], turnbench_dir)
    return result.returncode == 0, result.stdout + result.stderr


# Runs inside the turnbench env. Picks each task's threshold with the best balanced
# accuracy at +200 ms on dev (how the published baselines declare theirs), then
# scores with the official score_probs.
_SCORE_SCRIPT = """
import json, sys
import numpy as np
from turnbench.data import DEV_DATASET, conversation, conversation_ids, resolve_dataset
from turnbench.v2.points import PRIMARY_OFFSET_S, conversation_gold, eot_points, int_points
from turnbench.v2.score import TaskItems, best_threshold, load_validated, score_probs, speaker_arrays
ds = resolve_dataset(DEV_DATASET, skip_audio=True)
files = {"eot": load_validated(sys.argv[1], "eot", ds), "int": load_validated(sys.argv[2], "int", ds)}
golds = {cid: conversation_gold(conversation(ds, cid)) for cid in conversation_ids(ds)}
thresholds = {}
for task, probs in files.items():
    arrays, items = speaker_arrays(probs), TaskItems()
    make = eot_points if task == "eot" else int_points
    for cid in conversation_ids(ds):
        items.add(make(golds[cid], PRIMARY_OFFSET_S), arrays[cid], probs.frame_rate_hz)
    thresholds[task] = best_threshold(np.asarray(items.labels), np.asarray(items.scores))
scores = score_probs(ds, files["eot"], files["int"], thresholds["eot"], thresholds["int"], golds=golds)
print(json.dumps({"thresholds": thresholds, "results": [r.__dict__ for r in scores.results]}))
"""


def parse_scores(payload: dict) -> dict:
    """Flatten the scorer output to {"eot_auc_200ms": ..., "eot_bacc_200ms": ..., ...}."""
    metrics: dict = {f"{task}_threshold": value for task, value in payload["thresholds"].items()}
    for result in payload["results"]:
        tag = f"{result['offset_s'] * 1000:.0f}ms"
        metrics[f"{result['task']}_auc_{tag}"] = result["auc"]
        metrics[f"{result['task']}_bacc_{tag}"] = result["balanced_accuracy"]
        metrics[f"{result['task']}_n_{tag}"] = (result["n_positive"], result["n_negative"])
    return metrics


def score_dev(out_dir: Path, turnbench_dir: Path | None = None) -> dict:
    """Score `out_dir/probs-{eot,int}.json` against the dev gold with the official
    turnbench.v2 scorer. Balanced accuracy uses the best-on-dev threshold at +200 ms."""
    paths = submission_paths(out_dir, "dev")
    result = run_turnbench(["-c", _SCORE_SCRIPT, str(paths["eot"].resolve()), str(paths["int"].resolve())], turnbench_dir)
    if result.returncode != 0:
        raise RuntimeError(f"turnbench scoring failed:\n{result.stderr[-4000:]}")
    return parse_scores(json.loads(result.stdout.strip().splitlines()[-1]))


# ---- CLI ---------------------------------------------------------------------------


def load_predictor(name: str, checkpoint: str | None = None, device: str | None = None,
                   window_s: float = 20.0, context_s: float = 10.0, batch_windows: int = 1) -> Predictor:
    factories: dict[str, Callable[[], Predictor]] = {}
    if name == "vad_baseline":
        from turnmodel.turnbench_vad_baseline import VadBaseline

        factories[name] = VadBaseline
    if name == "turnmodel":
        if not checkpoint:
            raise ValueError("--predictor turnmodel needs --checkpoint <path|s3://...>")
        from turnmodel.infer import TurnModelPredictor

        factories[name] = lambda: TurnModelPredictor(checkpoint, device, window_s, context_s, batch_windows)
    if name not in factories:
        raise ValueError(f"unknown predictor {name!r}; available: vad_baseline, turnmodel")
    return factories[name]()


def run(predictor_name: str, split: str, out_dir: Path, cache_dir: Path, delete_shards: bool, limit: int | None,
        checkpoint: str | None = None, device: str | None = None, window_s: float = 20.0, context_s: float = 10.0,
        batch_windows: int = 1) -> dict[str, Path]:
    predictor = load_predictor(predictor_name, checkpoint, device, window_s, context_s, batch_windows)
    conversations = load_turnbench(split, cache_dir, delete_shards=delete_shards)
    if limit is not None:
        conversations = (conv for index, conv in enumerate(conversations) if index < limit)
    start = time.perf_counter()
    predictions = predict_split(predictor, conversations)
    logger.info("predicted %d conversations in %.0f s", len(predictions), time.perf_counter() - start)
    return write_submission(predictions, out_dir, split)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--predictor", default="vad_baseline", choices=["vad_baseline", "turnmodel"])
    parser.add_argument("--checkpoint", help="turnmodel checkpoint: local path or s3:// URI")
    parser.add_argument("--device", default=None, help="turnmodel device (default: cuda if available)")
    parser.add_argument("--split", choices=sorted(DATASETS), default="dev")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--delete-shards", action="store_true", help="delete each parquet shard after use")
    parser.add_argument("--limit", type=int, default=None, help="only the first N conversations (debug)")
    # 20 s windows with 10 s warm-up, as in training crops and turnmodel.evaluate (infra/eval_job.sh).
    parser.add_argument("--window-s", type=float, default=20.0)
    parser.add_argument("--context-s", type=float, default=10.0)
    parser.add_argument("--batch-windows", type=int, default=1)
    parser.add_argument("--no-score", action="store_true", help="skip official dev scoring")
    parser.add_argument("--check", action="store_true", help="run turnbench.v2.check (needs dev + test files)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(args.predictor, args.split, args.out, args.cache_dir, args.delete_shards, args.limit, args.checkpoint, args.device,
        args.window_s, args.context_s, args.batch_windows)
    if args.split == "dev" and not args.no_score and args.limit is None:
        logger.info("dev scores: %s", json.dumps(score_dev(args.out), indent=2))
    if args.check:
        ok, output = check_submission(args.out)
        logger.info("turnbench.v2.check %s:\n%s", "passed" if ok else "FAILED", output)


if __name__ == "__main__":
    main()
