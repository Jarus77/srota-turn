"""Prepare two-channel conversation shards (WebDataset .tar with .flac + .json per session).

For each session: resample both speaker channels to 16 kHz mono, run VAD per channel,
derive turn-taking events, and write an output shard with
  <key>.ch0.flac  <key>.ch1.flac  <key>.va.npy (uint8, 2 x T at 50 Hz)  <key>.json (meta + events)
"""
import argparse
import io
import json
import logging
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from turnprep.audio import FRAME_HZ, encode_flac, load_channels, voice_activity
from turnprep.labels import LabelConfig, detect_events

log = logging.getLogger("prep_twochannel")
CFG = LabelConfig()


def _redacted(meta: dict) -> list[tuple[float, float]]:
    return [(r["start_sec"], r["end_sec"]) for r in meta.get("redacted_segments") or []]


def process_session(key: str, flac: bytes, meta: dict, source: str) -> dict[str, bytes] | None:
    chans, duration = load_channels(flac)
    if chans.shape[0] != 2:
        log.warning("skip %s: %d channels", key, chans.shape[0])
        return None
    va = np.stack([voice_activity(chans[c], duration) for c in (0, 1)])
    events = detect_events(va, FRAME_HZ, CFG, _redacted(meta))
    speech = va.mean(axis=1).round(3).tolist()
    out_meta = {
        "key": key, "source": source, "duration_s": round(duration, 3), "frame_hz": FRAME_HZ,
        "speech_ratio": speech, "redacted": _redacted(meta), "events": events,
        "session_type": meta.get("session_type"),
        "speakers": [{"channel": s.get("channel"), "speaker_id": s.get("speaker_id")} for s in meta.get("speakers", [])],
    }
    va_buf = io.BytesIO()
    np.save(va_buf, va.astype(np.uint8))
    return {
        f"{key}.ch0.flac": encode_flac(chans[0]), f"{key}.ch1.flac": encode_flac(chans[1]),
        f"{key}.va.npy": va_buf.getvalue(), f"{key}.json": json.dumps(out_meta).encode(),
    }


def read_sessions(tar_path: Path) -> list[tuple[str, bytes, dict]]:
    """Group .flac and .json members of a WebDataset shard by key."""
    groups: dict[str, dict[str, bytes]] = {}
    with tarfile.open(tar_path) as tar:
        for m in tar.getmembers():
            if not m.isfile():
                continue
            name = Path(m.name).name
            key, _, ext = name.partition(".")
            if ext in ("flac", "json"):
                groups.setdefault(key, {})[ext] = tar.extractfile(m).read()
    return [(k, g["flac"], json.loads(g["json"])) for k, g in groups.items() if "flac" in g and "json" in g]


def process_shard(tar_path: Path, out_dir: Path, source: str, skip: frozenset[str]) -> dict:
    out_path = out_dir / tar_path.name
    if out_path.exists():
        return {"shard": tar_path.name, "status": "exists"}
    t0, stats = time.time(), {"sessions": 0, "skipped": 0, "events": {}}
    tmp = out_path.with_suffix(".tmp")
    with tarfile.open(tmp, "w") as out:
        for key, flac, meta in read_sessions(tar_path):
            sid = meta.get("session_id", key)
            if sid in skip:
                stats["skipped"] += 1
                continue
            try:
                files = process_session(sid, flac, meta, source)
            except Exception:  # one bad file must not kill a multi-hour job
                log.exception("failed %s in %s", sid, tar_path.name)
                files = None
            if not files:
                stats["skipped"] += 1
                continue
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                out.addfile(info, io.BytesIO(data))
            stats["sessions"] += 1
            for e in json.loads(files[f"{sid}.json"])["events"]:
                stats["events"][e["type"]] = stats["events"].get(e["type"], 0) + 1
    tmp.rename(out_path)
    return {"shard": tar_path.name, "status": "done", "seconds": round(time.time() - t0, 1), **stats}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-dir", type=Path, required=True, help="directory with input .tar shards (searched recursively)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--source", required=True, help="dataset name recorded in each session's metadata")
    ap.add_argument("--skip-ids", type=Path, help="file with one session id per line to skip (dedup)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="process only the first N shards (smoke test)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    shards = sorted(p for p in args.in_dir.rglob("*.tar") if "artifact" not in p.name)
    shards = shards[: args.limit] if args.limit else shards
    skip = frozenset(args.skip_ids.read_text().split()) if args.skip_ids else frozenset()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log.info("%s: %d shards, %d ids to skip", args.source, len(shards), len(skip))

    with ProcessPoolExecutor(args.workers) as pool, open(args.out_dir / "stats.jsonl", "a") as stats_f:
        futures = [pool.submit(process_shard, s, args.out_dir, args.source, skip) for s in shards]
        for f in futures:
            result = f.result()
            stats_f.write(json.dumps(result) + "\n")
            stats_f.flush()
            log.info("%s", result)


if __name__ == "__main__":
    main()
