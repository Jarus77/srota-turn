"""Prepare the Open Yap corpus (two separately recorded speaker tracks per conversation) as two-channel shards
in the same format as prep_twochannel:
  <key>.ch0.flac  <key>.ch1.flac  <key>.va.npy (uint8, 2 x T at 50 Hz)  <key>.json (meta + events)
ch0 = speaker_a, ch1 = speaker_b. Keys are <conversation_id>-cNN: conversations (up to ~4 h) are cut into
equal chunks of at most --chunk-max-s, each labelled exactly like one oto session (same Silero VA, same
detect_events), so chunks behave like oto sessions in the loader and in preflight's label check.

VA: Silero per channel (turnprep.audio.voice_activity), as for oto. On tracks the delivery's bleed.json flags as
bleeding ("yes"/"unknown"), VA is additionally gated to the speaker's own transcribed words / aligned words /
tagged vocal events (+- gate_pad_s), so the partner's voice leaking into the track cannot create fake overlap,
backchannels or interruptions. Inside the gate, Silero still sets the boundaries (label semantics stay oto's).

Input (--in-dir): the delivery's part-*.tar files (extracted one or two parts at a time into --work-dir), or an
already extracted tree holding conversations/<conv_id>/... Output: shards, conversations.jsonl (one record per
conversation: status, exclusion reason, speakers, chunk keys, events) and stats.json.
Only conversation/speaker ids are carried over (for speaker-disjoint splits): no demographic fields.

    python -m turnprep.prep_openyap --in-dir /scratch/raw/open-yap-1k --out-dir /scratch/prepared/openyap
"""
import argparse
import json
import logging
import random
import shutil
import tarfile
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from turnprep import openyap_va as ova

log = logging.getLogger("prep_openyap")
SOURCE = "openyap"
META_FILES = ("manifest.json", "bleed.json", "verification.json", "pair_sessions.json")
CONV_FILES = ("meta.json", "speaker_a.flac", "speaker_b.flac", "speaker_a_transcript.json",
              "speaker_b_transcript.json", "speaker_a_alignment.json", "speaker_b_alignment.json",
              "speaker_a_events.json", "speaker_b_events.json")  # speaker_*_meta.json (demographics) never read
SUFFIXES = (".ch0.flac", ".ch1.flac", ".va.npy", ".json")


@dataclass(frozen=True)
class PrepConfig:
    chunk_max_s: float = 1800.0  # oto sessions are 15-25 min; Open Yap runs to 4 h
    gate_pad_s: float = 0.2
    gate_tracks: str = "bleed"  # "bleed": gate tracks flagged yes/unknown; "all"; "none"
    max_clipping_pct: float = 1.0
    max_duration_mismatch_s: float = 0.1
    min_duration_s: float = 10.0
    max_echo_words: float = 0.3  # share of a track's words duplicated from the partner (bled into the transcript)
    shard_target_s: float = 7200.0  # ~2 h of conversation per shard, like the oto shards
    seed: int = 0


@dataclass(frozen=True)
class Delivery:
    conversation_ids: frozenset[str]
    bleed: dict
    verification: dict
    pair_sessions: dict
    durations: dict  # conversation id -> seconds (speaker_a.flac per verification.json)

    @classmethod
    def load(cls, meta_dir: Path) -> "Delivery":
        read = lambda name: json.loads((meta_dir / name).read_text())  # noqa: E731
        ver = read("verification.json")
        durations = {}
        for name, f in (ver.get("files") or {}).items():
            audio = f.get("audio") or {}
            if name.endswith("/speaker_a.flac") and audio.get("sampleRateHz"):
                durations[name.split("/")[-2]] = audio["samples"] / audio["sampleRateHz"]
        return cls(frozenset(read("manifest.json")["conversation_ids"]), read("bleed.json"),
                   ver.get("conversations") or {}, read("pair_sessions.json"), durations)


# ---------------------------------------------------------------- screening (metadata only)

def screen(conv_id: str, meta: dict, delivery: Delivery, cfg: PrepConfig) -> str | None:
    """Exclusion reason from metadata alone, or None."""
    if conv_id not in delivery.conversation_ids:
        return "not_in_manifest"
    if meta.get("is_segment") and meta.get("source_conversation_id") in delivery.conversation_ids:
        return "segment_of_delivered_conversation"  # the full conversation is delivered too: no double counting
    if not meta.get("speaker_a_id") or not meta.get("speaker_b_id"):
        return "missing_speaker_id"
    clip = (delivery.verification.get(conv_id) or {}).get("clipping_pct") or {}
    if max(clip.values(), default=0.0) > cfg.max_clipping_pct:
        return "clipping"
    return None


def gated_tracks(conv_id: str, delivery: Delivery, mode: str) -> tuple[bool, bool]:
    if mode not in ("bleed", "all", "none"):
        raise ValueError(f"gate_tracks must be bleed|all|none, got {mode!r}")
    if mode != "bleed":
        return (mode == "all",) * 2
    tracks = (delivery.bleed.get(conv_id) or {}).get("tracks") or {}
    return tuple((tracks.get(f"speaker_{t}") or {}).get("bleed", "unknown") != "no" for t in "ab")


def chunk_bounds(n_frames: int, max_frames: int) -> list[tuple[int, int]]:
    """Equal chunks of at most max_frames covering [0, n_frames)."""
    n = max(1, -(-n_frames // max_frames))
    edges = [round(i * n_frames / n) for i in range(n + 1)]
    return list(zip(edges[:-1], edges[1:]))


# ---------------------------------------------------------------- one conversation

def process_conversation(conv_dir: Path, delivery: Delivery, cfg: PrepConfig, stage_dir: Path,
                         vad: Callable[[np.ndarray, float], np.ndarray] | None = None) -> dict:
    """Label one conversation; write its chunks to stage_dir/<key>.<suffix>. Returns the conversation record."""
    conv_id = conv_dir.name
    rec: dict = {"conversation_id": conv_id, "status": "excluded", "reason": None, "chunks": []}
    missing = [f for f in CONV_FILES if not (conv_dir / f).is_file()]
    if missing:
        return {**rec, "reason": "missing_files", "detail": missing}
    meta = json.loads((conv_dir / "meta.json").read_text())
    rec["speakers"] = [meta.get("speaker_a_id"), meta.get("speaker_b_id")]
    rec["segment"] = {k: meta.get(k) for k in ("is_segment", "source_conversation_id", "segment_index",
                                                 "segment_start_seconds", "segment_end_seconds")}
    reason = screen(conv_id, meta, delivery, cfg)
    if reason:
        return {**rec, "reason": reason}
    try:
        lab = ova.label_conversation(conv_dir, gated_tracks(conv_id, delivery, cfg.gate_tracks), cfg.gate_pad_s, vad)
    except ova.AudioMismatch as e:
        return {**rec, "reason": "duration_mismatch", "detail": str(e)}
    if abs(lab.durations[0] - lab.durations[1]) > cfg.max_duration_mismatch_s:
        return {**rec, "reason": "duration_mismatch", "detail": lab.durations}
    if min(lab.durations) < cfg.min_duration_s:
        return {**rec, "reason": "too_short"}
    if max(lab.echo_words) > cfg.max_echo_words:
        return {**rec, "reason": "transcript_bleed", "detail": lab.echo_words}
    rec.update(status="ok", reason=None, duration_s=round(lab.n_frames / ova.FRAME_HZ, 3), gated=list(lab.gated),
               va_removed=lab.va_removed, echo_words=lab.echo_words, events={})
    stage_dir.mkdir(parents=True, exist_ok=True)
    bounds = chunk_bounds(lab.n_frames, int(cfg.chunk_max_s * ova.FRAME_HZ))
    for i, (f0, f1) in enumerate(bounds):
        key = f"{conv_id}-c{i:02d}"
        files = ova.chunk_files(lab, key, f0, f1, {
            "key": key, "source": SOURCE, "session_type": "conversation", "conversation_id": conv_id,
            "chunk_index": i, "chunk_count": len(bounds), "offset_s": round(f0 / ova.FRAME_HZ, 3),
            "va_gated": list(lab.gated), "redacted": [],
            "speakers": [{"channel": c, "speaker_id": rec["speakers"][c]} for c in (0, 1)],
        })
        for name, data in files.items():
            (stage_dir / name).write_bytes(data)
        n_ev = Counter(e["type"] for e in json.loads(files[f"{key}.json"])["events"])
        rec["chunks"].append({"key": key, "duration_s": round((f1 - f0) / ova.FRAME_HZ, 3)})
        rec["events"] = dict(Counter(rec["events"]) + n_ev)
    return rec


def safe_process(conv_dir: Path, delivery: Delivery, cfg: PrepConfig, stage_dir: Path) -> dict:
    try:
        return process_conversation(conv_dir, delivery, cfg, stage_dir)
    except Exception as e:  # one bad conversation must not kill a multi-hour job
        log.exception("failed %s", conv_dir.name)
        shutil.rmtree(stage_dir, ignore_errors=True)
        return {"conversation_id": conv_dir.name, "status": "excluded", "reason": "error", "detail": repr(e)[:300],
                "chunks": []}


# ---------------------------------------------------------------- input layout

def _member_ok(m: tarfile.TarInfo) -> bool:
    parts = m.name.split("/")
    return m.isfile() and len(parts) in (2, 3) and parts[0] == "conversations" and all(
        p and p not in (".", "..") and not p.startswith(".") for p in parts)


def extract_part(tar_path: Path, dest: Path, only: frozenset[str] | None = None) -> Path:
    """Extract conversations/... members (regular files only, no path tricks) and return dest/conversations."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tar:
        members = [m for m in tar.getmembers() if _member_ok(m) and (only is None or m.name.split("/")[-1] in only)]
        tar.extractall(dest, members=members, filter="data")
    return dest / "conversations"


def find_delivery_meta(in_dir: Path, work_dir: Path) -> Path:
    """Directory holding manifest/bleed/verification/pair_sessions.json (extracted from the small last part)."""
    if (in_dir / "conversations" / "manifest.json").is_file():
        return in_dir / "conversations"
    for tar_path in sorted(in_dir.glob("part-*.tar"), key=lambda p: p.stat().st_size):
        meta_dir = extract_part(tar_path, work_dir / "_meta", frozenset(META_FILES))
        if all((meta_dir / f).is_file() for f in META_FILES):
            return meta_dir
    raise FileNotFoundError(f"no conversations/manifest.json under {in_dir}")


def conversation_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("conv_")) if root.is_dir() else []


# ---------------------------------------------------------------- shards

def pack_shards(stage_root: Path, records: list[dict], out_dir: Path, prefix: str, cfg: PrepConfig) -> list[str]:
    """Shuffle all chunks of `records` (seeded) and write ~shard_target_s shards named <prefix>-NNN.tar."""
    chunks = [(r["conversation_id"], c) for r in records if r["status"] == "ok" for c in r["chunks"]]
    random.Random(f"{cfg.seed}:{prefix}").shuffle(chunks)
    shards: list[list] = [[]]
    for item in chunks:
        if shards[-1] and sum(c["duration_s"] for _, c in shards[-1]) >= cfg.shard_target_s:
            shards.append([])
        shards[-1].append(item)
    names = []
    for j, group in enumerate(s for s in shards if s):
        out = out_dir / f"{prefix}-{j:03d}.tar"
        tmp = out.with_suffix(".tmp")
        with tarfile.open(tmp, "w") as tar:
            for conv_id, c in group:
                for suf in SUFFIXES:
                    tar.add(stage_root / conv_id / f"{c['key']}{suf}", arcname=f"{c['key']}{suf}")
        tmp.rename(out)
        names.append(out.name)
    return names


class InlineExecutor(Executor):
    """Runs tasks in the calling process (workers <= 1): debugging and tests."""

    def submit(self, fn: Callable, /, *args: object, **kwargs: object) -> Future:
        fut: Future = Future()
        fut.set_result(fn(*args, **kwargs))
        return fut


def run_batch(pool: Executor, conv_dirs: list[Path], delivery: Delivery, cfg: PrepConfig,
              stage_root: Path) -> list[Future]:
    return [pool.submit(safe_process, d, delivery, cfg, stage_root / d.name) for d in conv_dirs]


def finish_batch(futures: list[Future], name: str, stage_root: Path, out_dir: Path, cfg: PrepConfig,
                 complete: bool = True) -> list[dict]:
    """Pack a batch's chunks into shards and log its records; `complete` marks the part done (skipped on re-runs)."""
    records = [f.result() for f in futures]
    shards = pack_shards(stage_root, records, out_dir, f"shard-{name}", cfg)
    with open(out_dir / "conversations.jsonl", "a") as f:
        for r in records:
            f.write(json.dumps({**r, "batch": name}) + "\n")
    if complete:
        (out_dir / "_done").mkdir(exist_ok=True)
        (out_dir / "_done" / name).write_text(json.dumps(shards))
    for r in records:
        shutil.rmtree(stage_root / r["conversation_id"], ignore_errors=True)
    ok = [r for r in records if r["status"] == "ok"]
    log.info("%s: %d ok, %d excluded %s, %d shards", name, len(ok), len(records) - len(ok),
             dict(Counter(r["reason"] for r in records if r["status"] != "ok")), len(shards))
    return records


def iter_batches(in_dir: Path, work_dir: Path, done: set[str]) -> Iterator[tuple[str, list[Path], Path | None]]:
    """(batch name, conversation dirs, extracted dir to delete afterwards) per part tar, or one extracted tree."""
    if (in_dir / "conversations").is_dir() and conversation_dirs(in_dir / "conversations"):
        if "extracted" not in done:
            yield "extracted", conversation_dirs(in_dir / "conversations"), None
        return
    for tar_path in sorted(in_dir.glob("part-*.tar")):
        name = tar_path.stem.replace("part-", "")
        if name in done:
            continue
        dest = work_dir / tar_path.stem
        dirs = conversation_dirs(extract_part(tar_path, dest))
        if dirs:
            yield name, dirs, dest
        else:
            shutil.rmtree(dest, ignore_errors=True)


def convert(in_dir: Path, out_dir: Path, work_dir: Path, workers: int, limit: int, cfg: PrepConfig) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    delivery = Delivery.load(find_delivery_meta(in_dir, work_dir))
    done = {p.name for p in (out_dir / "_done").glob("*")} if (out_dir / "_done").is_dir() else set()
    stage_root = work_dir / "_stage"
    log.info("%d conversations in the manifest; %d batches already done", len(delivery.conversation_ids), len(done))
    submitted, pending = 0, None  # pending: the previous batch, finished after the next one is extracted+submitted
    with (ProcessPoolExecutor(workers) if workers > 1 else InlineExecutor()) as pool:
        for name, dirs, extracted in iter_batches(in_dir, work_dir, done):
            complete = not limit or len(dirs) <= limit - submitted
            dirs = dirs if complete else dirs[: max(0, limit - submitted)]
            submitted += len(dirs)
            current = (name, run_batch(pool, dirs, delivery, cfg, stage_root), extracted, complete)
            if pending:
                _finish(pending, stage_root, out_dir, cfg)
            pending = current
            if limit and submitted >= limit:
                break
        if pending:
            _finish(pending, stage_root, out_dir, cfg)
    stats = summarize(read_records(out_dir), delivery, cfg)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def _finish(batch: tuple[str, list[Future], Path | None, bool], stage_root: Path, out_dir: Path,
            cfg: PrepConfig) -> None:
    name, futures, extracted, complete = batch
    finish_batch(futures, name, stage_root, out_dir, cfg, complete)
    if extracted:
        shutil.rmtree(extracted, ignore_errors=True)


# ---------------------------------------------------------------- stats

def read_records(out_dir: Path) -> list[dict]:
    path = out_dir / "conversations.jsonl"
    recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    return list({r["conversation_id"]: r for r in recs}.values())  # a re-run batch supersedes earlier lines


def summarize(records: list[dict], delivery: Delivery, cfg: PrepConfig) -> dict:
    ok = [r for r in records if r["status"] == "ok"]
    hours = sum(r["duration_s"] for r in ok) / 3600
    events = sum((Counter(r.get("events") or {}) for r in ok), Counter())
    removed = [v for r in ok for v, g in zip(r["va_removed"], r["gated"]) if g]
    seen = {r["conversation_id"] for r in records}
    return {
        "source": SOURCE, "config": asdict(cfg),
        "conversations_in_manifest": len(delivery.conversation_ids),
        "conversations_seen": len(records), "conversations_not_seen": len(delivery.conversation_ids - seen),
        "conversations_ok": len(ok), "chunks": sum(len(r["chunks"]) for r in ok), "hours": round(hours, 2),
        "speakers": len({s for r in ok for s in r["speakers"]}),
        "excluded": dict(Counter(r["reason"] for r in records if r["status"] != "ok")),
        "excluded_hours": dict(_excluded_hours(records, delivery)),
        "segments_ok": sum(bool((r.get("segment") or {}).get("is_segment")) for r in ok),
        "events": dict(events), "events_per_hour": {k: round(v / hours, 1) for k, v in events.items()} if hours else {},
        "gated_tracks": sum(sum(r["gated"]) for r in ok),
        "gated_va_removed_frac": {"mean": round(float(np.mean(removed)), 4), "p90": round(float(np.percentile(removed, 90)), 4),
                                  "max": round(float(np.max(removed)), 4)} if removed else {},
        "bleed_flags": dict(Counter(b.get("bleed") for b in delivery.bleed.values())),
    }


def _excluded_hours(records: list[dict], delivery: Delivery) -> Counter:
    out: Counter = Counter()
    for r in records:
        if r["status"] != "ok":
            out[r["reason"]] += round(delivery.durations.get(r["conversation_id"], 0.0) / 3600, 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", type=Path, required=True, help="dir with part-*.tar, or with an extracted conversations/")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, help="extraction/staging space (default: <out-dir>/../openyap-work)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="process only the first N conversations (smoke test)")
    ap.add_argument("--chunk-max-s", type=float, default=PrepConfig.chunk_max_s)
    ap.add_argument("--gate-tracks", choices=("bleed", "all", "none"), default=PrepConfig.gate_tracks)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = PrepConfig(chunk_max_s=args.chunk_max_s, gate_tracks=args.gate_tracks)
    work = args.work_dir or args.out_dir.parent / "openyap-work"
    stats = convert(args.in_dir, args.out_dir, work, args.workers, args.limit, cfg)
    log.info("%s", json.dumps({k: v for k, v in stats.items() if k != "config"}))


if __name__ == "__main__":
    main()
