"""Check whether TurnBench (eval-only) audio leaked into our training shards.

Audio content only: landmark fingerprints (spectral peak pairs, Wang 2003 / Shazam style) on log
spectrograms at 8 kHz, 300-3500 Hz. No speaker embeddings, no speaker identification.
The small benchmark side (~30 h) is fingerprinted once into an in-memory hash table; training shards
(~500 h) are streamed shard-by-shard through worker processes and looked up against it. A benchmark
channel is flagged when one training channel matches it at a consistent time offset for
>= --min-match-s seconds.

    python -m turnprep.leakcheck --train /data/prepared/oto-280h --turnbench-split dev --out leak_dev.json
"""
import argparse
import io
import json
import logging
import os
import tarfile
import tempfile
import time
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

log = logging.getLogger("leakcheck")

FP_SR = 8_000
N_FFT = 512
HOP = 128
FPS = FP_SR / HOP  # 62.5 spectrogram frames per second
F_LO, F_HI = round(300 / (FP_SR / N_FFT)), round(3500 / (FP_SR / N_FFT))  # bins 19..224
HASH_BITS = 21
TB_REPO = {"dev": "mundo-ai/turn-benchmark-dev", "test": "mundo-ai/turn-benchmark-test"}
TB_CHANNELS = ("speaker_1_audio", "speaker_2_audio")


@dataclass(frozen=True)
class FpConfig:
    floor_db: float = -70.0  # ignore spectral peaks below this (dB re full-scale sine)
    peak_dt: int = 8  # local-max neighbourhood half-width in frames (128 ms)
    peak_df: int = 10  # ... and in frequency bins (156 Hz)
    min_contrast_db: float = 6.0  # peak must rise this far above its own band's local minimum in time
    peaks_per_s: int = 12  # keep at most this many strongest peaks per second
    fan_out: int = 3  # pairs per anchor peak
    max_dt: int = 63  # target zone: up to ~1 s after the anchor
    max_df: int = 63
    max_repeat: int = 30  # drop hash values repeated more often than this in one channel (tones, hum)


@dataclass(frozen=True)
class MatchConfig:
    min_hits: int = 8  # minimum hits at one offset to consider a candidate at all
    max_gap_s: int = 3  # bridge silent gaps up to this long inside a matched run
    min_match_s: float = 8.0  # flag a leak when a run spans at least this many seconds
    min_hits_per_s: float = 1.0  # ... and contains at least this many hits per spanned second
    max_bucket: int = 2_000  # benchmark stop-list: drop hash values this common


def spectrogram_db(x16k: np.ndarray, phase: int = 0, chunk: int = 4096) -> np.ndarray:
    """Log-magnitude spectrogram (frames x bins F_LO..F_HI) in dB re a full-scale sine."""
    x = soxr.resample(np.asarray(x16k, dtype=np.float32), 16_000, FP_SR, quality="HQ")[phase:]
    x = np.pad(x, (0, max(0, N_FFT - len(x))))
    n_frames = 1 + (len(x) - N_FFT) // HOP
    win = np.hanning(N_FFT).astype(np.float32)
    ref = win.sum() / 2
    out = np.empty((n_frames, F_HI - F_LO), dtype=np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP]
    for s in range(0, n_frames, chunk):
        mag = np.abs(np.fft.rfft(frames[s:s + chunk] * win, axis=1))[:, F_LO:F_HI]
        out[s:s + chunk] = 20 * np.log10(mag / ref + 1e-10)
    return out


def _max_filter(a: np.ndarray, half: int, axis: int) -> np.ndarray:
    out = a.copy()
    n = a.shape[axis]
    for k in range(1, min(half, n - 1) + 1):
        lo, hi = [slice(None)] * 2, [slice(None)] * 2
        lo[axis], hi[axis] = slice(0, n - k), slice(k, n)
        np.maximum(out[tuple(lo)], a[tuple(hi)], out=out[tuple(lo)])
        np.maximum(out[tuple(hi)], a[tuple(lo)], out=out[tuple(hi)])
    return out


def find_peaks(spec: np.ndarray, cfg: FpConfig) -> tuple[np.ndarray, np.ndarray]:
    """Local spectral maxima above the floor, capped per second. Returns (t, f) sorted by t, f."""
    if spec.size == 0:
        return np.empty(0, np.int32), np.empty(0, np.int32)
    local = _max_filter(_max_filter(spec, cfg.peak_df, 1), cfg.peak_dt, 0)
    trough = -_max_filter(-spec, cfg.peak_dt, 0)  # stationary tones/hum have no temporal contrast
    t, f = np.nonzero((spec == local) & (spec > cfg.floor_db) & (spec - trough >= cfg.min_contrast_db))
    v = spec[t, f]
    block = (t / FPS).astype(np.int64)
    order = np.lexsort((-v, block))
    t, f, block = t[order], f[order], block[order]
    first = np.searchsorted(block, block, side="left")
    keep = (np.arange(len(t)) - first) < cfg.peaks_per_s
    t, f = t[keep], f[keep]
    order = np.lexsort((f, t))
    return t[order].astype(np.int32), f[order].astype(np.int32)


def peak_pair_hashes(t: np.ndarray, f: np.ndarray, cfg: FpConfig, window: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Pair each anchor peak with its next `fan_out` peaks in the target zone; hash (f1, df, dt)."""
    n = len(t)
    if n < 2:
        return np.empty(0, np.uint32), np.empty(0, np.int32)
    j = np.arange(n)[:, None] + np.arange(1, window + 1)[None, :]
    inside = j < n
    j = np.minimum(j, n - 1)
    dt, df = t[j] - t[:, None], f[j] - f[:, None]
    valid = inside & (dt >= 1) & (dt <= cfg.max_dt) & (np.abs(df) <= cfg.max_df)
    valid &= np.cumsum(valid, axis=1) <= cfg.fan_out
    a, k = np.nonzero(valid)
    h = (f[a].astype(np.uint32) << 13) | ((df[a, k] + 64).astype(np.uint32) << 6) | dt[a, k].astype(np.uint32)
    return h, t[a]


def fingerprint(x16k: np.ndarray, cfg: FpConfig = FpConfig(), phase: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Hashes (uint32 < 2**HASH_BITS) and their anchor frame times for one mono 16 kHz channel."""
    h, t = peak_pair_hashes(*find_peaks(spectrogram_db(x16k, phase), cfg), cfg)
    if len(h):
        _, inv, counts = np.unique(h, return_inverse=True, return_counts=True)
        keep = counts[inv] <= cfg.max_repeat
        h, t = h[keep], t[keep]
    return h, t


@dataclass
class HashIndex:
    """CSR hash table: entries for hash value v are ref[starts[v]:starts[v+1]], t[...]."""
    starts: np.ndarray
    ref: np.ndarray
    t: np.ndarray

    @classmethod
    def build(cls, items: Iterable[tuple[int, np.ndarray, np.ndarray]], max_bucket: int) -> "HashIndex":
        items = list(items)
        h = np.concatenate([np.empty(0, np.uint32)] + [h for _, h, _ in items]).astype(np.uint32)
        ref = np.concatenate([np.empty(0, np.int32)] + [np.full(len(h), r, np.int32) for r, h, _ in items])
        t = np.concatenate([np.empty(0, np.int32)] + [t for _, _, t in items]).astype(np.int32)
        counts = np.bincount(h, minlength=1 << HASH_BITS)
        keep = counts[h] <= max_bucket
        log.info("index: %d hashes, %d dropped by stop-list (> %d per bucket)", len(h), (~keep).sum(), max_bucket)
        h, ref, t = h[keep], ref[keep], t[keep]
        order = np.argsort(h, kind="stable")
        starts = np.zeros((1 << HASH_BITS) + 1, np.int64)
        np.cumsum(np.bincount(h, minlength=1 << HASH_BITS), out=starts[1:])
        return cls(starts, ref[order], t[order])

    def save(self, path: Path) -> None:
        np.savez(path, starts=self.starts, ref=self.ref, t=self.t)

    @classmethod
    def load(cls, path: Path) -> "HashIndex":
        with np.load(path) as z:
            return cls(z["starts"], z["ref"], z["t"])

    def lookup(self, h: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """All (ref, ref_time, offset = ref_time - query_time) pairs sharing a hash value."""
        lo, hi = self.starts[h], self.starts[h.astype(np.int64) + 1]
        counts = hi - lo
        total = int(counts.sum())
        if total == 0:
            return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.int32)
        q = np.repeat(np.arange(len(h)), counts)
        pos = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts) + np.repeat(lo, counts)
        ref_t = self.t[pos]
        return self.ref[pos], ref_t, ref_t - t[q]


def best_run(ref_t: np.ndarray, max_gap_s: int) -> tuple[int, int, int]:
    """Longest run of hit seconds with gaps <= max_gap_s. Returns (start_s, end_s, hits)."""
    secs = (ref_t / FPS).astype(np.int64)
    uniq, counts = np.unique(secs, return_counts=True)
    breaks = np.nonzero(np.diff(uniq) > max_gap_s + 1)[0]
    starts, ends = np.r_[0, breaks + 1], np.r_[breaks, len(uniq) - 1]
    spans = uniq[ends] - uniq[starts]
    i = int(np.argmax(spans))
    return int(uniq[starts[i]]), int(uniq[ends[i]]) + 1, int(counts[starts[i]:ends[i] + 1].sum())


def score_matches(ref: np.ndarray, ref_t: np.ndarray, off: np.ndarray, mc: MatchConfig,
                  per_ref: int = 2) -> list[dict]:
    """Per benchmark channel, the best consistent-offset matches (offset tolerance +-1 frame)."""
    if len(ref) == 0:
        return []
    key = (ref.astype(np.int64) << 32) | (off.astype(np.int64) + (1 << 30))
    order = np.argsort(key, kind="stable")
    key, ref_t = key[order], ref_t[order]
    uk, uc = np.unique(key, return_counts=True)
    smooth = uc.copy()
    for d in (-1, 1):
        nb = np.searchsorted(uk, uk + d)
        nb_c = np.minimum(nb, len(uk) - 1)
        smooth += np.where((nb < len(uk)) & (uk[nb_c] == uk + d), uc[nb_c], 0)
    cand = np.nonzero(smooth >= mc.min_hits)[0]
    cand = cand[np.lexsort((-smooth[cand], uk[cand] >> 32))]
    out, taken = [], {}
    for i in cand:
        r, o = int(uk[i] >> 32), int(uk[i] & 0xFFFFFFFF) - (1 << 30)
        prev = taken.setdefault(r, [])
        if len(prev) >= per_ref or any(abs(o - p) <= 2 for p in prev):
            continue
        prev.append(o)
        lo, hi = np.searchsorted(key, [uk[i] - 1, uk[i] + 2])
        start, end, hits = best_run(ref_t[lo:hi], mc.max_gap_s)
        out.append({"ref": r, "offset_s": round(o / FPS, 3), "tb_start_s": start, "tb_end_s": end,
                    "matched_s": end - start, "hits": hits})
    return out


def is_leak(m: dict, mc: MatchConfig) -> bool:
    return m["matched_s"] >= mc.min_match_s and m["hits"] >= mc.min_hits_per_s * m["matched_s"]


def decode_16k(data: bytes) -> np.ndarray:
    """Decode any soundfile-readable audio to mono float32 at 16 kHz."""
    wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)
    return mono if sr == 16_000 else soxr.resample(mono, sr, 16_000, quality="HQ").astype(np.float32)


def iter_shard_channels(tar_path: Path) -> Iterator[tuple[str, int, bytes]]:
    """Yield (key, channel, flac bytes) for every K.chN.flac member of a prepared shard."""
    with tarfile.open(tar_path) as tar:
        for m in tar:
            name = Path(m.name).name
            if m.isfile() and name.endswith(".flac") and ".ch" in name:
                key, _, rest = name.rpartition(".ch")
                yield key, int(rest.split(".")[0]), tar.extractfile(m).read()


def find_shards(dirs: Iterable[Path]) -> list[Path]:
    return sorted({p for d in dirs for p in (Path(d).rglob("*.tar") if Path(d).is_dir() else [Path(d)])})


def turnbench_parquets(split: str, local: list[Path] | None) -> list[Path]:
    if local:
        return sorted({p for d in local for p in (d.rglob("*.parquet") if d.is_dir() else [d])})
    from huggingface_hub import snapshot_download
    root = snapshot_download(TB_REPO[split], repo_type="dataset", allow_patterns=["data/*.parquet"])
    return sorted(Path(root).rglob("*.parquet"))


def iter_turnbench(parquets: list[Path]) -> Iterator[tuple[str, list[bytes]]]:
    """Yield (conversation_id, [speaker_1 audio bytes, speaker_2 audio bytes]) one row at a time."""
    import pyarrow.parquet as pq

    for path in parquets:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=1, columns=["conversation_id", *TB_CHANNELS]):
            row = batch.to_pylist()[0]
            chans = [row[c]["bytes"] if isinstance(row[c], dict) else row[c] for c in TB_CHANNELS]
            yield row["conversation_id"], chans


_INDEX: HashIndex | None = None


def _init_worker(index_path: str | None) -> None:
    global _INDEX
    _INDEX = HashIndex.load(Path(index_path)) if index_path else None


def _fingerprint_conv(conv_id: str, chans: list[bytes], cfg: FpConfig, phases: tuple[int, ...]) -> tuple:
    out = []
    for audio in chans:
        x = decode_16k(audio)
        fps = [fingerprint(x, cfg, p) for p in phases]
        out.append((np.concatenate([h for h, _ in fps]), np.concatenate([t for _, t in fps]), len(x) / 16_000))
    return conv_id, out


def _scan_shard(tar_path: str, cfg: FpConfig, mc: MatchConfig) -> dict:
    t0, n_ch, seconds, matches = time.time(), 0, 0.0, []
    for key, ch, flac in iter_shard_channels(Path(tar_path)):
        try:
            x = decode_16k(flac)
        except Exception:  # one corrupt member must not kill a multi-hour scan
            log.exception("decode failed: %s ch%d in %s", key, ch, tar_path)
            continue
        n_ch, seconds = n_ch + 1, seconds + len(x) / 16_000
        for m in score_matches(*_INDEX.lookup(*fingerprint(x, cfg)), mc):
            matches.append({**m, "train_key": key, "train_channel": ch, "train_shard": tar_path})
    return {"shard": tar_path, "channels": n_ch, "seconds": seconds, "matches": matches,
            "elapsed_s": round(time.time() - t0, 1)}


def build_benchmark_index(convs: Iterable[tuple[str, list[bytes]]], cfg: FpConfig, mc: MatchConfig,
                          workers: int, phases: tuple[int, ...] = (0, HOP // 2)) -> tuple[HashIndex, list[dict]]:
    """Fingerprint every benchmark channel (ref = conv_index * 2 + channel) and index them."""
    meta: list[dict] = []
    items: list[tuple[int, np.ndarray, np.ndarray]] = []

    def collect(fut) -> None:
        cid, chans = fut.result()
        items.extend((len(meta) * 2 + c, h, t) for c, (h, t, _) in enumerate(chans))
        meta.append({"conversation_id": cid, "duration_s": round(max(d for _, _, d in chans), 1)})

    pending: deque = deque()  # bounded, so the (large) benchmark audio is never all in memory at once
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(None,)) as pool:
        for cid, chans in convs:
            pending.append(pool.submit(_fingerprint_conv, cid, chans, cfg, phases))
            if len(pending) >= 2 * workers:
                collect(pending.popleft())
        while pending:
            collect(pending.popleft())
    log.info("fingerprinted %d benchmark conversations", len(meta))
    return HashIndex.build(items, mc.max_bucket), meta


def scan_training(index: HashIndex, shards: list[Path], cfg: FpConfig, mc: MatchConfig, workers: int) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "index.npz"
        index.save(path)
        results = []
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(str(path),)) as pool:
            futs = [pool.submit(_scan_shard, str(s), cfg, mc) for s in shards]
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                results.append(r)
                log.info("[%d/%d] %s: %d ch, %.1f h, %d candidates, %.0f s", i, len(shards), Path(r["shard"]).name,
                         r["channels"], r["seconds"] / 3600, len(r["matches"]), r["elapsed_s"])
    return results


def _rank(m: dict, mc: MatchConfig) -> tuple:
    return is_leak(m, mc), m["matched_s"], m["hits"]


def build_report(meta: list[dict], scans: list[dict], mc: MatchConfig) -> dict:
    best: dict[int, dict] = {}
    for m in (m for s in scans for m in s["matches"]):
        ci = m["ref"] // 2
        if ci not in best or _rank(m, mc) > _rank(best[ci], mc):
            best[ci] = m
    convs = []
    for ci, info in enumerate(meta):
        m = best.get(ci)
        bm = m and {"tb_channel": TB_CHANNELS[m["ref"] % 2], **{k: v for k, v in m.items() if k != "ref"}}
        convs.append({**info, "leak": bool(m and is_leak(m, mc)), "best_match": bm})
    flagged = [c["conversation_id"] for c in convs if c["leak"]]
    return {"conversations": convs, "summary": {
        "n_conversations": len(convs), "n_flagged": len(flagged), "flagged": flagged,
        "benchmark_hours": round(sum(c["duration_s"] for c in meta) / 3600, 2),
        "train_shards": len(scans), "train_channels": sum(s["channels"] for s in scans),
        "train_channel_hours": round(sum(s["seconds"] for s in scans) / 3600, 2),
        "offset_convention": "offset_s = benchmark_time - train_time",
        "max_matched_s": max((c["best_match"]["matched_s"] for c in convs if c["best_match"]), default=0)}}


def run(convs: Iterable[tuple[str, list[bytes]]], shards: list[Path], workers: int,
        cfg: FpConfig = FpConfig(), mc: MatchConfig = MatchConfig()) -> dict:
    t0 = time.time()
    index, meta = build_benchmark_index(convs, cfg, mc, workers)
    t1 = time.time()
    report = build_report(meta, scan_training(index, shards, cfg, mc, workers), mc)
    report["summary"].update(index_s=round(t1 - t0, 1), scan_s=round(time.time() - t1, 1))
    report["params"] = {"fingerprint": asdict(cfg), "match": asdict(mc)}
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, action="append", required=True, help="dir of prepared shards (repeatable)")
    ap.add_argument("--turnbench-split", choices=sorted(TB_REPO), required=True)
    ap.add_argument("--turnbench-parquet", type=Path, action="append",
                    help="local parquet file/dir instead of downloading from the HF hub (repeatable)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--min-match-s", type=float, default=MatchConfig.min_match_s)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    shards = find_shards(args.train)
    if not shards:
        raise SystemExit(f"no .tar shards under {args.train}")
    parquets = turnbench_parquets(args.turnbench_split, args.turnbench_parquet)
    log.info("%d training shards; TurnBench %s: %d parquet files", len(shards), args.turnbench_split, len(parquets))
    report = run(iter_turnbench(parquets), shards, args.workers, mc=MatchConfig(min_match_s=args.min_match_s))
    report["summary"]["turnbench_split"] = args.turnbench_split
    args.out.write_text(json.dumps(report, indent=2))
    s = report["summary"]
    log.info("flagged %d / %d conversations (max matched %s s) -> %s",
             s["n_flagged"], s["n_conversations"], s["max_matched_s"], args.out)


if __name__ == "__main__":
    main()
