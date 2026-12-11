"""Held-out evaluation data: whole conversations from the prepared shards, a fixed telephone simulation,
and local TurnBench dev parquet shards.

Shards are uncompressed tars, so a key -> member index is built from tar headers alone (seeking past
the audio), and one conversation is read by random access without streaming the shard.
"""
from __future__ import annotations

import io
import json
import logging
import tarfile
import zlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from turnmodel.augment import (
    FRAME,
    add_noise,
    coloured_noise,
    gilbert_elliott_mask,
    packet_loss,
    telephone,
)
from turnmodel.data import EVENT_TYPE_IDS, session_events
from turnmodel.turnbench_eval import Conversation, iter_shard

log = logging.getLogger(__name__)

SUFFIXES = (".ch0.flac", ".ch1.flac", ".va.npy", ".json")
VA_HZ = 50
REDACT_MARGIN_S = 1.0  # events this close to a redacted (silenced) span are not scored

# Fixed phone channel for the test_phone set (applied to both channels).
PHONE_SNR_DB = 20.0
PHONE_NOISE_ALPHA = 1.0  # pink
PHONE_LOSS_RATE = 0.02
PHONE_BURST = 1.5  # mean lost packets per burst
PHONE_REF_DBFS = -26.0


@dataclass(frozen=True, eq=False)
class Session:
    key: str
    source: str
    va: np.ndarray  # uint8 [2, T50]
    events: tuple[dict, ...]
    redacted: tuple[tuple[float, float], ...]
    wav: np.ndarray | None = None  # float32 [2, S] at 16 kHz


def load_split(path: Path, split: str) -> list[str]:
    """Sorted keys of `split` from split.json (sorted so bootstrap resamples line up across systems)."""
    keys = json.loads(Path(path).read_text())[split]
    return sorted(keys)


def build_index(shard_dirs: Sequence[Path | str]) -> dict[str, tuple[Path, dict[str, str]]]:
    """{key: (tar path, {suffix: member name})} over every *.tar under `shard_dirs` (headers only)."""
    index: dict[str, tuple[Path, dict[str, str]]] = {}
    tars = sorted({p for d in shard_dirs for p in Path(d).rglob("*.tar")})
    for path in tars:
        with tarfile.open(path, mode="r:") as tar:
            for m in tar.getmembers():
                name = Path(m.name).name
                suffix = next((s for s in SUFFIXES if name.endswith(s)), None)
                if m.isfile() and suffix:
                    key = name[: -len(suffix)]
                    index.setdefault(key, (path, {}))[1][suffix] = m.name
    log.info("indexed %d sessions in %d shards", len(index), len(tars))
    return index


def _read_members(path: Path, members: dict[str, str], suffixes: Sequence[str]) -> dict[str, bytes]:
    with tarfile.open(path, mode="r:") as tar:
        return {s: tar.extractfile(members[s]).read() for s in suffixes}


def read_session(index: dict, key: str, audio: bool = True, max_seconds: float | None = None,
                 relabel: bool = False) -> Session:
    """One conversation; `max_seconds` keeps only a leading excerpt (events after it are dropped).
    relabel: events recomputed from the full-length VA with the current labeller (as training's
    `relabel_events`), else the shard JSON's stored events."""
    if key not in index:
        raise KeyError(f"session {key} not found in the shard index")
    path, members = index[key]
    missing = [s for s in SUFFIXES if s not in members]
    if missing:
        raise ValueError(f"session {key} in {path} lacks {missing}")
    files = _read_members(path, members, SUFFIXES if audio else SUFFIXES[2:])
    meta = json.loads(files[".json"])
    va = np.load(io.BytesIO(files[".va.npy"])).astype(np.uint8)
    wav = None
    if audio:
        chans = [sf.read(io.BytesIO(files[s]), dtype="float32")[0] for s in SUFFIXES[:2]]
        n = min(len(c) for c in chans)
        wav = np.stack([c[:n] for c in chans]).astype(np.float32)
    events = tuple(e for e in session_events(meta, va, relabel) if e.get("type") in EVENT_TYPE_IDS)
    if max_seconds is not None:
        va = va[:, : int(max_seconds * VA_HZ)]
        wav = None if wav is None else wav[:, : int(max_seconds * 16_000)]
        events = tuple(e for e in events if e["t"] < max_seconds)
    redacted = tuple((float(s), float(e)) for s, e in meta.get("redacted") or [])
    return Session(key, meta.get("source", ""), va, events, redacted, wav)


def scorable_events(session: Session) -> list[dict]:
    """Events that are not next to redacted (silenced) audio."""
    return [e for e in session.events
            if not any(s - REDACT_MARGIN_S <= e["t"] <= t + REDACT_MARGIN_S for s, t in session.redacted)]


def phone_channel(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pink noise at PHONE_SNR_DB -> 300-3400 Hz, 8 kHz G.711 round trip -> light packet loss (zeros)."""
    if len(x) == 0:
        return x.copy()
    y = add_noise(x, coloured_noise(len(x), PHONE_NOISE_ALPHA, rng), PHONE_SNR_DB, 10 ** (PHONE_REF_DBFS / 10))
    y = telephone(y, rng)
    lost = gilbert_elliott_mask(-(-len(y) // FRAME), PHONE_LOSS_RATE, PHONE_BURST, rng)
    return np.clip(packet_loss(y, lost, repeat=False), -1.0, 1.0).astype(np.float32)


def phone_sim(wav: np.ndarray, key: str, seed: int = 0) -> np.ndarray:
    """Deterministic telephone simulation of both channels: same (key, seed) -> identical audio."""
    return np.stack([phone_channel(wav[ch], np.random.default_rng([seed, zlib.crc32(key.encode()), ch]))
                     for ch in range(wav.shape[0])])


def iter_turnbench_dir(dev_dir: Path) -> Iterator[Conversation]:
    """TurnBench conversations from local parquet shards (e.g. synced from S3), no HF download."""
    paths = sorted(Path(dev_dir).rglob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no parquet shards under {dev_dir}")
    for path in paths:
        log.info("reading %s", path)
        yield from iter_shard(path)
