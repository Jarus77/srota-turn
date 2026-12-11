"""Streaming training data: two-channel dialog crops + Smart Turn clips, sharded over DDP ranks x workers.

Augment callables are called as `augment(x, babble=list_of_speech_clips, rng=np.random.Generator)` on one
float32 16 kHz channel and must keep its length (turnmodel.augment.Augmenter). Randomness derives from
(seed, epoch, key, crop), so crops/augmentations don't depend on the worker layout (shuffle order does)."""
import io
import json
import logging
import tarfile
import zlib
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from turnmodel.augment import (
    FRAME,
    SR,
    BabblePool,
    clip_voice_activity,
    inject_noncontent,
    pad_clip,
    resample_mono,
)
from turnprep.labels import LabelConfig, detect_events

log = logging.getLogger(__name__)
FRAME_HZ = SR // FRAME  # 50
EVENT_TYPE_IDS = {"hold": 0, "shift": 1, "backchannel": 2, "interruption": 3, "noncontent": 4}
_SUFFIXES = (".ch0.flac", ".ch1.flac", ".va.npy", ".json")
_SESSION_DRAW = 1 << 31  # example_rng index reserved for per-session draws (crop placement, babble)
PathLike = str | Path
AugmentFn = Callable[..., np.ndarray]


@dataclass(frozen=True)
class Example:
    wav: np.ndarray  # float32 [2, S], S a multiple of 320
    va: np.ndarray  # uint8 [2, S // 320] at 50 Hz
    events: list[dict]  # t in seconds relative to the crop start
    source: str
    key: str
    kind: str  # "dialog" | "clip"
    endpoint: int  # -1 dialog; clip: 1 complete, 0 cut mid-turn
    va_hint_mask: np.ndarray  # bool [2]: channel audio zeroed, model gets that channel's VA as a hint
    clip_channel: int = -1  # channel holding the Smart Turn clip, -1 for dialogs
    offset_s: float = 0.0  # crop start within the session


def load_split_keys(manifest: PathLike | None, split: str) -> frozenset[str] | None:
    """Keys of `split` from a {"train": [...], "val": [...], "test": [...]} manifest; None -> all keys."""
    return None if manifest is None else frozenset(json.loads(Path(manifest).read_text())[split])


def list_files(roots: Sequence[PathLike] | PathLike, pattern: str) -> list[Path]:
    roots = [roots] if isinstance(roots, (str, Path)) else roots
    found: set[Path] = set()
    for root in map(Path, roots):
        found.update([root] if root.is_file() else root.rglob(pattern))
    return sorted(found)


def consumer_info() -> tuple[int, int, int]:
    """(consumer index, number of consumers, workers per rank) over DDP ranks x DataLoader workers."""
    rank, world = 0, 1
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank, world = torch.distributed.get_rank(), torch.distributed.get_world_size()
    info = get_worker_info()
    wid, nw = (info.id, info.num_workers) if info else (0, 1)
    return rank * nw + wid, world * nw, nw


def assign_units(n_units: int, consumer: int, n_consumers: int) -> list[tuple[int, int, int]]:
    """(unit, part, n_parts) for one consumer, which takes items i of the unit with i % n_parts == part. Units
    (shards/files) go whole to consumers when there are enough of them, else co-assigned consumers split items."""
    if n_units == 0:
        return []
    if n_units >= n_consumers:
        return [(u, 0, 1) for u in range(consumer, n_units, n_consumers)]
    unit = consumer % n_units
    return [(unit, consumer // n_units, len(range(unit, n_consumers, n_units)))]


def example_rng(seed: int, epoch: int, key: str, idx: int) -> np.random.Generator:
    return np.random.default_rng([seed, epoch, zlib.crc32(key.encode()), idx])


def shuffle_buffer(items: Iterable, size: int, rng: np.random.Generator) -> Iterator:
    buf: list = []
    for item in items:
        buf.append(item)
        if len(buf) > size:
            i = int(rng.integers(len(buf)))
            buf[i], buf[-1] = buf[-1], buf[i]
            yield buf.pop()
    rng.shuffle(buf)
    yield from buf


def iter_tar_sessions(path: Path, keys: frozenset[str] | None, part: int = 0, n_parts: int = 1) -> Iterator[tuple]:
    """Stream complete sessions (key, {suffix: bytes}); sessions of other parts/keys are never read."""
    cur, files, index = None, {}, -1
    with tarfile.open(path, mode="r|") as tar:
        for m in tar:
            name = Path(m.name).name
            suffix = next((s for s in _SUFFIXES if name.endswith(s)), None)
            if not m.isfile() or suffix is None:
                continue
            key = name[: -len(suffix)]
            if key != cur:
                if len(files) == len(_SUFFIXES):
                    yield cur, files
                cur, files = key, {}
                index += keys is None or key in keys
            if (keys is None or key in keys) and index % n_parts == part:
                files[suffix] = tar.extractfile(m).read()
    if len(files) == len(_SUFFIXES):
        yield cur, files


def crop_starts(n_frames: int, crop_frames: int, redacted: Sequence[tuple[int, int]],
                rng: np.random.Generator) -> list[int]:
    """Random non-overlapping crop starts (frames), n_frames // crop_frames of them, minus redacted overlaps."""
    if n_frames <= crop_frames:
        starts, length = ([0] if n_frames >= FRAME_HZ else []), n_frames
    else:
        n = n_frames // crop_frames
        offsets = np.sort(rng.integers(0, n_frames - n * crop_frames + 1, size=n))
        starts, length = [int(o) + i * crop_frames for i, o in enumerate(offsets)], crop_frames
    return [s for s in starts if not any(rs < s + length and re > s for rs, re in redacted)]


def session_events(meta: dict, va: np.ndarray, relabel: bool) -> list[dict]:
    """A session's events: as stored in the shard JSON, or recomputed from its VA with the current labeller
    (turnprep.labels), so label-definition changes take effect without re-sharding."""
    if not relabel:
        return list(meta.get("events", []))
    redacted = [(float(s), float(e)) for s, e in meta.get("redacted") or []]
    return detect_events(np.asarray(va).astype(bool), FRAME_HZ, LabelConfig(), redacted or None)


def slice_events(events: Sequence[dict], start_s: float, length_s: float, margin_s: float) -> list[dict]:
    """Events in [start, start + length - margin], re-timed relative to the crop start (new dicts)."""
    return [{**e, "t": round(e["t"] - start_s, 4)} for e in events if 0.0 <= e["t"] - start_s <= length_s - margin_s]


def swap_channels(ex: Example) -> Example:
    return replace(ex, wav=ex.wav[::-1].copy(), va=ex.va[::-1].copy(), va_hint_mask=ex.va_hint_mask[::-1].copy(),
                   events=[{**e, "speaker": 1 - int(e["speaker"])} for e in ex.events],
                   clip_channel=1 - ex.clip_channel if ex.clip_channel >= 0 else -1)


def drop_channel_audio(ex: Example, ch: int) -> Example:
    """Zero one channel's audio and flag it: the model gets that channel's VA as a speaking hint instead."""
    wav, mask = ex.wav.copy(), ex.va_hint_mask.copy()
    wav[ch], mask[ch] = 0.0, True
    return replace(ex, wav=wav, va_hint_mask=mask)


def augment_example(ex: Example, augment: AugmentFn | None, babble: list[np.ndarray],
                    rng: np.random.Generator) -> Example:
    return ex if augment is None else replace(ex, wav=np.stack([augment(c, babble=babble, rng=rng) for c in ex.wav]))


class _ShardedSource(IterableDataset):
    """Files split over DDP ranks x workers, shuffle buffer, set_epoch and approximate resume
    (state_dict counts consumed examples; a resumed epoch skips ~that many items, split over workers)."""

    pattern, salt = "*", 0

    def __init__(self, roots: Sequence[PathLike] | PathLike, keys: Iterable[str] | None, seed: int, epoch: int,
                 augment: AugmentFn | None, agent_dropout_p: float, shuffle_size: int) -> None:
        self.paths = list_files(roots, self.pattern)
        if not self.paths:
            raise FileNotFoundError(f"no {self.pattern} files under {roots}")
        self.keys = frozenset(keys) if keys is not None else None
        self.seed, self.epoch, self._yielded, self._resume = seed, epoch, 0, 0
        self.augment, self.agent_dropout_p, self.shuffle_size = augment, agent_dropout_p, shuffle_size
        log.info("%s: %d files, keys=%s", type(self).__name__, len(self.paths), len(self.keys) if keys else "all")

    def set_epoch(self, epoch: int) -> None:
        if epoch != self.epoch:
            self._yielded, self._resume = 0, 0
        self.epoch = epoch

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "yielded": self._yielded}

    def load_state_dict(self, state: dict) -> None:
        self.epoch = int(state["epoch"])
        self._yielded = self._resume = int(state["yielded"])

    def mark_consumed(self, n: int) -> None:
        self._yielded += n

    def __iter__(self) -> Iterator[Example]:
        consumer, n_consumers, workers = consumer_info()
        in_main, skip = get_worker_info() is None, self._resume // workers
        self._resume = 0 if in_main else self._resume
        order = np.random.default_rng([self.seed, self.epoch, self.salt]).permutation(len(self.paths))
        units = [(self.paths[order[u]], p, n) for u, p, n in assign_units(len(order), consumer, n_consumers)]
        babble = BabblePool()
        rng = np.random.default_rng([self.seed, self.epoch, consumer, self.salt])
        for item in shuffle_buffer(self._items(units, skip, babble), self.shuffle_size, rng):
            ex = self._finish(item, babble)
            self._yielded += in_main  # in workers, CountingLoader credits the main-process copy
            yield ex

    def _items(self, units: list[tuple[Path, int, int]], skip: int, babble: BabblePool) -> Iterator:
        raise NotImplementedError

    def _finish(self, item: object, babble: BabblePool) -> Example:
        raise NotImplementedError


class DialogShards(_ShardedSource):
    pattern, salt = "*.tar", 1

    def __init__(self, shard_dirs: Sequence[PathLike] | PathLike, keys: Iterable[str] | None = None,
                 crop_s: float = 20.0, seed: int = 0, epoch: int = 0, augment: AugmentFn | None = None,
                 agent_dropout_p: float = 0.3, event_margin_s: float = 2.5, swap_p: float = 0.5,
                 shuffle_size: int = 32, relabel_events: bool = False, noncontent_p: float = 0.0) -> None:
        """relabel_events: recompute events from each session's VA with the current labeller (else use the
        shard JSON). noncontent_p: probability per crop of injecting non-speech bursts (augment.inject_noncontent)."""
        super().__init__(shard_dirs, keys, seed, epoch, augment, agent_dropout_p, shuffle_size)
        self.crop_frames = int(round(crop_s * FRAME_HZ))
        self.event_margin_s, self.swap_p = event_margin_s, swap_p
        self.relabel_events, self.noncontent_p = relabel_events, noncontent_p

    def _items(self, units: list[tuple[Path, int, int]], skip: int, babble: BabblePool) -> Iterator[tuple]:
        """Un-augmented crops (int16 audio, to halve shuffle-buffer memory); audio decoded once per session."""
        for path, part, n_parts in units:
            for key, files in iter_tar_sessions(path, self.keys, part, n_parts):
                meta, va = json.loads(files[".json"]), np.load(io.BytesIO(files[".va.npy"]))
                n_samples = min(sf.info(io.BytesIO(files[s])).frames for s in _SUFFIXES[:2])
                n_frames = min(va.shape[1], n_samples // FRAME)
                rng = example_rng(self.seed, self.epoch, key, _SESSION_DRAW)
                red = [(int(s * FRAME_HZ), int(np.ceil(e * FRAME_HZ))) for s, e in meta.get("redacted") or []]
                starts = list(enumerate(crop_starts(n_frames, self.crop_frames, red, rng)))
                rng.shuffle(starts)
                if skip >= len(starts):  # resume: skip without decoding audio
                    skip -= len(starts)
                    continue
                starts, skip = starts[skip:], 0
                wav = np.stack([sf.read(io.BytesIO(files[s]), dtype="int16")[0][:n_samples] for s in _SUFFIXES[:2]])
                self._feed_babble(babble, key, wav, va, rng)
                length = min(self.crop_frames, n_frames)
                events = session_events(meta, va, self.relabel_events)
                for idx, st in starts:
                    yield idx, Example(
                        wav=wav[:, st * FRAME:(st + length) * FRAME].copy(), va=va[:, st:st + length].astype(np.uint8),
                        events=slice_events(events, st / FRAME_HZ, length / FRAME_HZ, self.event_margin_s),
                        source=meta.get("source", ""), key=key, kind="dialog", endpoint=-1,
                        va_hint_mask=np.zeros(2, dtype=np.bool_), offset_s=st / FRAME_HZ)

    @staticmethod
    def _feed_babble(pool: BabblePool, key: str, wav: np.ndarray, va: np.ndarray, rng: np.random.Generator) -> None:
        win = 4 * FRAME_HZ
        for _ in range(4 if va.shape[1] > win else 0):
            ch, st = int(rng.integers(2)), int(rng.integers(va.shape[1] - win))
            if va[ch, st:st + win].mean() > 0.5:
                pool.add(key, wav[ch, st * FRAME:(st + win) * FRAME].astype(np.float32) / 32768.0)

    def _finish(self, item: tuple[int, Example], babble: BabblePool) -> Example:
        idx, raw = item
        rng = example_rng(self.seed, self.epoch, raw.key, idx)
        ex = replace(raw, wav=raw.wav.astype(np.float32) / 32768.0)
        if rng.random() < self.swap_p:
            ex = swap_channels(ex)
        dropped = int(rng.integers(2)) if rng.random() < self.agent_dropout_p else None
        if self.noncontent_p > 0 and rng.random() < self.noncontent_p:
            wav, extra = inject_noncontent(ex.wav, ex.va, rng)
            extra = [e for e in extra if int(e["speaker"]) != dropped]  # a burst on a muted channel is invisible
            ex = replace(ex, wav=wav, events=sorted([*ex.events, *extra], key=lambda e: e["t"]))
        ex = augment_example(ex, self.augment, babble.sample(rng, 6, exclude=raw.key), rng)
        if dropped is not None:
            ex = drop_channel_audio(ex, dropped)
        return ex


class SmartTurnClips(_ShardedSource):
    """Smart Turn utterances as two-channel examples: clip in a random channel, the other silent.
    clip_va: "silero" (same VAD as the dialog shards), "energy" (cheap) or "zeros"."""

    pattern, salt = "*.parquet", 2
    COLUMNS = ["audio", "id", "language", "endpoint_bool"]

    def __init__(self, parquet_dirs: Sequence[PathLike] | PathLike, keys: Iterable[str] | None = None,
                 seed: int = 0, epoch: int = 0, augment: AugmentFn | None = None, agent_dropout_p: float = 0.3,
                 languages: Sequence[str] | None = ("eng",), pad_max_s: float = 0.3, clip_va: str = "silero",
                 shuffle_size: int = 128) -> None:
        if clip_va not in ("silero", "energy", "zeros"):
            raise ValueError(f"clip_va must be silero|energy|zeros, got {clip_va!r}")
        super().__init__(parquet_dirs, keys, seed, epoch, augment, agent_dropout_p, shuffle_size)
        self.languages = frozenset(languages) if languages else None
        self.pad_max_s, self.clip_va = pad_max_s, clip_va

    def _items(self, units: list[tuple[Path, int, int]], skip: int, babble: BabblePool) -> Iterator[dict]:
        for path, part, n_parts in units:
            row = -1
            for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=self.COLUMNS):
                for rec in batch.to_pylist():
                    row += 1
                    if row % n_parts != part or not self._wanted(rec):
                        continue
                    if skip > 0:
                        skip -= 1
                        continue
                    yield rec

    def _wanted(self, rec: dict) -> bool:
        return ((self.languages is None or rec["language"] in self.languages)
                and (self.keys is None or rec["id"] in self.keys) and rec["endpoint_bool"] is not None)

    def _finish(self, rec: dict, babble: BabblePool) -> Example:
        key = str(rec["id"])
        rng = example_rng(self.seed, self.epoch, key, 0)
        x, sr = sf.read(io.BytesIO(rec["audio"]["bytes"]), dtype="float32", always_2d=True)
        x = resample_mono(x.mean(axis=1), sr)
        x, va_row = pad_clip(x, clip_voice_activity(x, self.clip_va), rng, self.pad_max_s)
        ch = int(rng.integers(2))
        wav, va = np.zeros((2, len(x)), dtype=np.float32), np.zeros((2, len(va_row)), dtype=np.uint8)
        wav[ch], va[ch] = x, va_row
        ex = Example(wav=wav, va=va, events=[], source="smart-turn", key=key, kind="clip",
                     endpoint=int(bool(rec["endpoint_bool"])), va_hint_mask=np.zeros(2, dtype=np.bool_),
                     clip_channel=ch)
        ex = augment_example(ex, self.augment, babble.sample(rng, 6, exclude=key), rng)
        babble.add(key, x)
        if rng.random() < self.agent_dropout_p:
            ex = drop_channel_audio(ex, 1 - ch)  # the silent "agent" side, whose all-zero VA is exact
        return ex


class MixedTurnDataset(IterableDataset):
    """Each item is a clip with probability clip_ratio, else a dialog crop. The epoch ends with the dialog
    stream; clips restart if they run out first. Clips follow the dialog dataset's epoch."""

    def __init__(self, dialog: DialogShards, clips: SmartTurnClips, clip_ratio: float, seed: int = 0) -> None:
        if not 0.0 <= clip_ratio < 1.0:
            raise ValueError("clip_ratio must be in [0, 1)")
        self.dialog, self.clips, self.clip_ratio, self.seed = dialog, clips, clip_ratio, seed

    def __iter__(self) -> Iterator[Example]:
        self.clips.set_epoch(self.dialog.epoch)
        rng = np.random.default_rng([self.seed, self.dialog.epoch, consumer_info()[0], 3])
        clips = self._cycle_clips()
        for ex in self.dialog:  # geometric number of clips before each dialog crop -> clip share = clip_ratio
            while rng.random() < self.clip_ratio and (clip := next(clips, None)) is not None:
                yield clip
            yield ex

    def _cycle_clips(self) -> Iterator[Example]:
        while True:  # restart the clip stream until a pass comes back empty
            n = 0
            for ex in self.clips:
                n += 1
                yield ex
            if n == 0:
                return


def collate(examples: Sequence[Example]) -> dict:
    """wav [B,2,S] f32 (zero padded), wav_len [B], va [B,2,T] u8, va_len [B], frame_mask [B,T] bool,
    events [B,E,3] f32 (t_s rel. crop start, type_id, speaker; pad -1), endpoint/kind/clip_channel [B] long,
    va_hint_mask [B,2] bool, offset_s [B], key/source lists."""
    b = len(examples)
    wav_len = np.array([e.wav.shape[1] for e in examples], dtype=np.int64)
    va_len = np.array([e.va.shape[1] for e in examples], dtype=np.int64)
    wav = np.zeros((b, 2, int(wav_len.max())), dtype=np.float32)
    va = np.zeros((b, 2, int(va_len.max())), dtype=np.uint8)
    events = np.full((b, max(1, max(len(e.events) for e in examples)), 3), -1.0, dtype=np.float32)
    for i, e in enumerate(examples):
        wav[i, :, : wav_len[i]], va[i, :, : va_len[i]] = e.wav, e.va
        rows = [(x["t"], EVENT_TYPE_IDS[x["type"]], x["speaker"]) for x in e.events if x["type"] in EVENT_TYPE_IDS]
        if rows:
            events[i, : len(rows)] = rows

    return {
        "wav": torch.from_numpy(wav), "wav_len": torch.from_numpy(wav_len),
        "va": torch.from_numpy(va), "va_len": torch.from_numpy(va_len),
        "frame_mask": torch.from_numpy(np.arange(va.shape[2])[None, :] < va_len[:, None]),
        "events": torch.from_numpy(events), "endpoint": torch.tensor([e.endpoint for e in examples], dtype=torch.long),
        "clip_channel": torch.tensor([e.clip_channel for e in examples], dtype=torch.long),
        "kind": torch.tensor([int(e.kind == "clip") for e in examples], dtype=torch.long),
        "va_hint_mask": torch.from_numpy(np.stack([e.va_hint_mask for e in examples]).astype(np.bool_)),
        "offset_s": torch.tensor([e.offset_s for e in examples], dtype=torch.float32),
        "key": [e.key for e in examples], "source": [e.source for e in examples],
    }


class CountingLoader(DataLoader):
    """Credits consumed examples to the main-process datasets (so state_dict tracks progress) and clears their
    resume offset once workers hold a copy. persistent_workers stays off so set_epoch reaches new workers."""

    def __iter__(self) -> Iterator[dict]:
        it = super().__iter__()  # workers start (and receive the dataset) here
        if self.num_workers == 0:  # datasets count themselves in the main process
            yield from it
            return
        ds = self.dataset
        dialog, clips = (ds.dialog, ds.clips) if isinstance(ds, MixedTurnDataset) else (ds, ds)
        dialog._resume = clips._resume = 0  # workers already hold the offset
        for batch in it:  # a single dataset is both "dialog" and "clips": it gets the full count
            n_clip = int(batch["kind"].sum())
            dialog.mark_consumed(len(batch["key"]) - n_clip)
            clips.mark_consumed(n_clip)
            yield batch


def mixed_loader(dialog_ds: DialogShards, clip_ds: SmartTurnClips | None, clip_ratio: float, batch_size: int,
                 num_workers: int, seed: int = 0, pin_memory: bool | None = None,
                 prefetch_factor: int = 4) -> DataLoader:
    use_clips = clip_ds is not None and clip_ratio > 0
    ds = MixedTurnDataset(dialog_ds, clip_ds, clip_ratio, seed) if use_clips else dialog_ds
    return CountingLoader(
        ds, batch_size=batch_size, num_workers=num_workers, collate_fn=collate,
        pin_memory=torch.cuda.is_available() if pin_memory is None else pin_memory,
        prefetch_factor=prefetch_factor if num_workers > 0 else None, persistent_workers=False,
    )
