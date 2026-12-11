import io
import json
import os
import logging
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf
import torch

from turnmodel import data
from turnmodel.augment import FRAME, SR, Augmenter
from turnmodel.data import (
    EVENT_TYPE_IDS,
    DialogShards,
    Example,
    MixedTurnDataset,
    SmartTurnClips,
    assign_units,
    collate,
    crop_starts,
    drop_channel_audio,
    mixed_loader,
    session_events,
    slice_events,
    swap_channels,
)

log = logging.getLogger(__name__)
HZ = 50
SCRATCH = Path(os.environ.get("TURNPREP_SAMPLE_DIR", "sample-shards"))


# ---------------------------------------------------------------- synthetic data
def session_files(key: str, duration_s: float, seed: int, redacted: list | None = None) -> dict[str, bytes]:
    """Random on/off speech per channel; audio is non-zero exactly on VA frames (ch0 at 0.3, ch1 at 0.6)
    and every speech onset becomes an "interruption" event by that channel, so alignment is checkable."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * HZ)
    va = np.zeros((2, n), dtype=np.uint8)
    for c in (0, 1):
        t = int(rng.integers(0, 50))
        while t < n:
            length = int(rng.integers(20, 120))
            va[c, t:t + length] = 1
            t += length + int(rng.integers(30, 150))
    events = [{"type": "interruption", "speaker": c, "t": float(s) / HZ}
              for c in (0, 1) for s in np.flatnonzero(np.diff(np.concatenate([[0], va[c]])) == 1)]
    files = {}
    for c, amp in ((0, 0.3), (1, 0.6)):
        audio = np.repeat(va[c].astype(np.float32) * amp, FRAME)
        buf = io.BytesIO()
        sf.write(buf, audio, SR, format="FLAC", subtype="PCM_16")
        files[f"{key}.ch{c}.flac"] = buf.getvalue()
    buf = io.BytesIO()
    np.save(buf, va)
    files[f"{key}.va.npy"] = buf.getvalue()
    meta = {"key": key, "source": "synthetic", "duration_s": duration_s, "frame_hz": HZ,
            "redacted": redacted or [], "events": sorted(events, key=lambda e: e["t"])}
    files[f"{key}.json"] = json.dumps(meta).encode()
    return files


def write_shard(path: Path, sessions: list[dict[str, bytes]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as tar:
        for files in sessions:
            for name, payload in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
    return path


@pytest.fixture
def shards(tmp_path: Path) -> Path:
    for s in range(3):
        write_shard(tmp_path / "dlg" / f"shard-{s:06d}.tar",
                    [session_files(f"s{s}k{k}", 50.0 + 7 * k, seed=10 * s + k) for k in range(3)])
    return tmp_path / "dlg"


def write_clips(path: Path, n: int = 12) -> Path:
    rng = np.random.default_rng(0)
    audio, ids, ends = [], [], []
    for i in range(n):
        x = np.zeros(int(SR * rng.uniform(1.0, 3.0)), dtype=np.float32)
        x[: len(x) - (SR // 4 if i % 2 else 0)] = 0.3 * np.sin(np.arange(len(x) - (SR // 4 if i % 2 else 0)) * 0.05)
        buf = io.BytesIO()
        sf.write(buf, x, SR, format="FLAC", subtype="PCM_16")
        audio.append({"bytes": buf.getvalue(), "path": f"c{i}.flac"})
        ids.append(f"c{i}")
        ends.append(bool(i % 3))
    table = pa.table({"audio": audio, "id": ids, "language": ["eng"] * (n - 1) + ["deu"], "endpoint_bool": ends})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path


def frame_level(ex: Example, ch: int) -> np.ndarray:
    return np.abs(ex.wav[ch]).reshape(-1, FRAME).max(axis=1)


def as_worker(monkeypatch: pytest.MonkeyPatch, wid: int | None, n: int = 1) -> None:
    info = None if wid is None else SimpleNamespace(id=wid, num_workers=n)
    monkeypatch.setattr(data, "get_worker_info", lambda: info)


# ---------------------------------------------------------------- pure functions
@pytest.mark.unit
def test_crop_starts_non_overlapping_and_in_bounds() -> None:
    for seed in range(20):
        starts = sorted(crop_starts(4321, 1000, [], np.random.default_rng(seed)))
        assert len(starts) == 4 and starts[0] >= 0 and starts[-1] + 1000 <= 4321
        assert all(b - a >= 1000 for a, b in zip(starts, starts[1:], strict=False))
    assert crop_starts(600, 1000, [], np.random.default_rng(0)) == [0]
    assert crop_starts(20, 1000, [], np.random.default_rng(0)) == []


@pytest.mark.unit
def test_crop_starts_skip_redacted() -> None:
    for seed in range(20):
        starts = crop_starts(10_000, 1000, [(4500, 5000)], np.random.default_rng(seed))
        assert all(s + 1000 <= 4500 or s >= 5000 for s in starts) and len(starts) >= 8


@pytest.mark.unit
def test_slice_events_shifts_and_keeps_lookahead_margin() -> None:
    events = [{"type": "hold", "speaker": 0, "t": t} for t in (9.9, 10.0, 15.0, 27.5, 27.6, 31.0)]
    out = slice_events(events, 10.0, 20.0, 2.5)
    assert [e["t"] for e in out] == [0.0, 5.0, 17.5]
    assert events[1]["t"] == 10.0  # inputs untouched


def _example(n_frames: int = 10, events: list | None = None) -> Example:
    wav = np.stack([np.full(n_frames * FRAME, 0.1, np.float32), np.full(n_frames * FRAME, 0.2, np.float32)])
    va = np.stack([np.ones(n_frames, np.uint8), np.zeros(n_frames, np.uint8)])
    return Example(wav=wav, va=va, events=events or [], source="s", key="k", kind="dialog", endpoint=-1,
                   va_hint_mask=np.array([True, False]))


@pytest.mark.unit
def test_swap_channels_moves_audio_va_events_and_mask_together() -> None:
    ex = _example(events=[{"type": "shift", "speaker": 0, "t": 0.1}, {"type": "backchannel", "speaker": 1, "t": 0.2}])
    sw = swap_channels(ex)
    assert np.allclose(sw.wav[0], 0.2) and np.allclose(sw.wav[1], 0.1)
    assert sw.va[1].all() and not sw.va[0].any()
    assert [e["speaker"] for e in sw.events] == [1, 0] and list(sw.va_hint_mask) == [False, True]
    assert ex.events[0]["speaker"] == 0 and np.allclose(ex.wav[0], 0.1)  # original unchanged
    assert swap_channels(sw).events == ex.events


@pytest.mark.unit
def test_drop_channel_audio_zeroes_audio_sets_mask_keeps_va() -> None:
    ex = drop_channel_audio(_example(), 0)
    assert not ex.wav[0].any() and np.allclose(ex.wav[1], 0.2)
    assert list(ex.va_hint_mask) == [True, False] and ex.va[0].all()


@pytest.mark.unit
@pytest.mark.parametrize("n_units,n_consumers", [(10, 3), (3, 3), (2, 7), (1, 4), (5, 16), (0, 2)])
def test_assign_units_disjoint_and_covering(n_units: int, n_consumers: int) -> None:
    items = 23
    seen: list[tuple[int, int]] = []
    for c in range(n_consumers):
        for unit, part, n_parts in assign_units(n_units, c, n_consumers):
            seen += [(unit, i) for i in range(items) if i % n_parts == part]
    assert len(seen) == len(set(seen)) == n_units * items


@pytest.mark.unit
def test_consumer_info_combines_ranks_and_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    as_worker(monkeypatch, 1, 3)
    assert data.consumer_info() == (4, 6, 3)


@pytest.mark.unit
def test_collate_shapes_and_padding() -> None:
    a = _example(10, [{"type": "hold", "speaker": 1, "t": 0.04}, {"type": "unknown", "speaker": 0, "t": 0.1}])
    b = Example(wav=np.ones((2, 4 * FRAME), np.float32), va=np.ones((2, 4), np.uint8), events=[], source="st",
                key="c", kind="clip", endpoint=1, va_hint_mask=np.array([False, True]), clip_channel=0)
    out = collate([a, b])
    assert out["wav"].shape == (2, 2, 10 * FRAME) and out["wav"].dtype == torch.float32
    assert out["wav"][1, :, 4 * FRAME:].abs().sum() == 0
    assert out["wav_len"].tolist() == [10 * FRAME, 4 * FRAME] and out["va_len"].tolist() == [10, 4]
    assert out["va"].shape == (2, 2, 10) and out["va"].dtype == torch.uint8 and out["va"][1, :, 4:].sum() == 0
    assert out["frame_mask"].tolist()[1] == [True] * 4 + [False] * 6
    assert out["events"].shape == (2, 2, 3) and out["events"][1].tolist() == [[-1, -1, -1]] * 2
    assert out["events"][0, 1].tolist() == [-1, -1, -1]  # unknown event types are dropped
    assert out["events"][0, 0].tolist() == pytest.approx([0.04, EVENT_TYPE_IDS["hold"], 1])
    assert out["endpoint"].tolist() == [-1, 1] and out["kind"].tolist() == [0, 1]
    assert out["clip_channel"].tolist() == [-1, 0]
    assert out["va_hint_mask"].tolist() == [[True, False], [False, True]]


# ---------------------------------------------------------------- datasets on synthetic shards
def _check_alignment(ex: Example) -> None:
    assert ex.wav.shape[1] == ex.va.shape[1] * FRAME
    for c in (0, 1):
        if ex.va_hint_mask[c]:
            assert not ex.wav[c].any()
            continue
        level = frame_level(ex, c)
        on = level > 0.01
        assert np.array_equal(on, ex.va[c].astype(bool)), "audio and VA misaligned"
        if on.any():  # each channel carries one of the two source amplitudes (0.3 / 0.6)
            assert min(abs(level[on].max() - a) for a in (0.3, 0.6)) < 0.01
    for e in ex.events:
        f = int(round(e["t"] * HZ))
        assert ex.va[e["speaker"], f] == 1 and (f == 0 or ex.va[e["speaker"], f - 1] == 0), "event speaker/time drifted"


@pytest.mark.unit
def test_dialog_crops_align_audio_va_events_after_swap_and_dropout(shards: Path) -> None:
    ds = DialogShards(shards, crop_s=8.0, seed=3, swap_p=0.5, agent_dropout_p=0.5, event_margin_s=2.5)
    exs = list(ds)
    assert len(exs) > 40 and ds.state_dict() == {"epoch": 0, "yielded": len(exs)}
    swapped = 0
    for ex in exs:
        _check_alignment(ex)
        assert ex.wav.shape == (2, 8 * SR) and all(0 <= e["t"] <= 8.0 - 2.5 for e in ex.events)
        ch0_level = frame_level(ex, 0).max()
        swapped += bool(ch0_level == pytest.approx(0.6, abs=0.01))
    assert 0 < swapped < len(exs)
    dropped = [ex for ex in exs if ex.va_hint_mask.any()]
    assert 0.3 < len(dropped) / len(exs) < 0.7 and all(ex.va_hint_mask.sum() == 1 for ex in dropped)


@pytest.mark.unit
def test_relabel_events_recomputes_from_va(shards: Path) -> None:
    from turnprep.labels import LabelConfig, detect_events

    stored = list(DialogShards(shards, crop_s=8.0, seed=3, swap_p=0.0, agent_dropout_p=0.0))
    fresh = list(DialogShards(shards, crop_s=8.0, seed=3, swap_p=0.0, agent_dropout_p=0.0, relabel_events=True))
    assert [(e.key, e.offset_s) for e in stored] == [(e.key, e.offset_s) for e in fresh]  # same crops
    assert all(ev["type"] == "interruption" for ex in stored for ev in ex.events)  # the fixture's stored events
    files = session_files("s0k0", 50.0, seed=0)
    va, meta = np.load(io.BytesIO(files["s0k0.va.npy"])), json.loads(files["s0k0.json"])
    want = detect_events(va.astype(bool), HZ, LabelConfig(), None)
    assert session_events(meta, va, relabel=True) == want and session_events(meta, va, relabel=False) == meta["events"]
    got = [ev for ex in fresh if ex.key == "s0k0" for ev in ex.events]
    in_crops = [{**e, "t": round(e["t"] - ex.offset_s, 4)} for ex in fresh if ex.key == "s0k0" for e in want
                if 0.0 <= e["t"] - ex.offset_s <= 8.0 - 2.5]
    assert got == in_crops and {e["type"] for e in got} != {"interruption"}


@pytest.mark.unit
def test_noncontent_bursts_only_on_va_silent_channel(shards: Path) -> None:
    plain = {(e.key, e.offset_s): e for e in DialogShards(shards, crop_s=8.0, seed=3, swap_p=0.0, agent_dropout_p=0.0)}
    exs = list(DialogShards(shards, crop_s=8.0, seed=3, swap_p=0.0, agent_dropout_p=0.0, noncontent_p=1.0))
    n_bursts = 0
    for ex in exs:
        ref = plain[(ex.key, ex.offset_s)]
        assert np.array_equal(ex.va, ref.va)
        nc = [e for e in ex.events if e["type"] == "noncontent"]
        assert [e for e in ex.events if e["type"] != "noncontent"] == ref.events
        changed = np.abs(ex.wav - ref.wav).reshape(2, -1, FRAME).max(axis=2) > 1e-4
        assert not (changed & ex.va.astype(bool)).any()  # never on top of that channel's own speech
        for e in nc:
            f = int(round(e["t"] * HZ))
            assert ex.va[1 - e["speaker"], f] and not ex.va[e["speaker"], f]
        n_bursts += len(nc)
    assert n_bursts > len(exs) // 2


@pytest.mark.unit
def test_redacted_spans_are_never_cropped(tmp_path: Path) -> None:
    write_shard(tmp_path / "r" / "a.tar", [session_files("red", 100.0, 1, redacted=[[30.0, 41.0], [70.0, 71.0]])])
    for seed in range(5):
        for ex in DialogShards(tmp_path / "r", crop_s=10.0, seed=seed, swap_p=0.0, agent_dropout_p=0.0):
            s, e = ex.offset_s, ex.offset_s + 10.0
            assert e <= 30.0 or s >= 41.0
            assert e <= 70.0 or s >= 71.0


@pytest.mark.unit
def test_keys_filter_and_determinism(shards: Path) -> None:
    keys = {"s0k1", "s2k2"}
    a = [(ex.key, ex.offset_s) for ex in DialogShards(shards, keys=keys, seed=1)]
    b = [(ex.key, ex.offset_s) for ex in DialogShards(shards, keys=keys, seed=1)]
    c = [(ex.key, ex.offset_s) for ex in DialogShards(shards, keys=keys, seed=1, epoch=1)]
    assert {k for k, _ in a} == keys and a == b and a != c


@pytest.mark.unit
@pytest.mark.parametrize("n_workers", [2, 5])  # fewer and more consumers than the 3 shards
def test_worker_sharding_disjoint_and_covering(shards: Path, monkeypatch: pytest.MonkeyPatch, n_workers: int) -> None:
    ds = DialogShards(shards, crop_s=8.0, seed=0)
    as_worker(monkeypatch, None)
    everything = sorted((ex.key, ex.offset_s) for ex in ds)
    parts = []
    for w in range(n_workers):
        as_worker(monkeypatch, w, n_workers)
        parts.append([(ex.key, ex.offset_s) for ex in ds])
    flat = [x for p in parts for x in p]
    assert len(flat) == len(set(flat)) and sorted(flat) == everything
    assert all(parts)


@pytest.mark.unit
def test_resume_skips_consumed_examples(shards: Path) -> None:
    ds = DialogShards(shards, crop_s=8.0, seed=0, shuffle_size=0)  # no buffer: exact resume
    full = [(ex.key, ex.offset_s) for ex in ds]
    resumed = DialogShards(shards, crop_s=8.0, seed=0, shuffle_size=0)
    resumed.load_state_dict({"epoch": 0, "yielded": 10})
    rest = [(ex.key, ex.offset_s) for ex in resumed]
    assert rest == full[10:] and resumed.state_dict()["yielded"] == len(full)
    assert [(ex.key, ex.offset_s) for ex in resumed] == full  # resume applies once
    resumed.set_epoch(1)
    assert resumed.state_dict() == {"epoch": 1, "yielded": 0}
    buffered = DialogShards(shards, crop_s=8.0, seed=0)  # with a shuffle buffer the resume is approximate
    buffered.load_state_dict({"epoch": 0, "yielded": 10})
    assert len(list(buffered)) == len(full) - 10


@pytest.mark.unit
def test_smart_turn_clips(tmp_path: Path) -> None:
    write_clips(tmp_path / "st" / "train-0.parquet")
    ds = SmartTurnClips(tmp_path / "st", seed=0, clip_va="energy", agent_dropout_p=0.5, augment=Augmenter(seed=0))
    exs = list(ds)
    assert len(exs) == 11  # the "deu" row is filtered
    for ex in exs:
        ch = ex.clip_channel
        assert ex.kind == "clip" and ex.endpoint in (0, 1) and ex.events == []
        assert ex.wav.shape[1] % FRAME == 0 and ex.va.shape[1] == ex.wav.shape[1] // FRAME
        assert ex.va[ch].any() and not ex.va[1 - ch].any() and not ex.va_hint_mask[ch]
        if ex.va_hint_mask[1 - ch]:
            assert not ex.wav[1 - ch].any()
    assert {ex.clip_channel for ex in exs} == {0, 1}
    assert {ex.key: ex.endpoint for ex in exs}["c1"] == 1 and {ex.key: ex.endpoint for ex in exs}["c3"] == 0


@pytest.mark.unit
def test_mixed_ratio_and_counting_loader(shards: Path, tmp_path: Path) -> None:
    write_clips(tmp_path / "st" / "train-0.parquet", n=40)
    dialog = DialogShards(shards, crop_s=4.0, seed=0)
    clips = SmartTurnClips(tmp_path / "st", seed=0, clip_va="energy")
    kinds = [ex.kind for ex in MixedTurnDataset(dialog, clips, 0.3)]
    assert 0.2 < kinds.count("clip") / len(kinds) < 0.4
    loader = mixed_loader(DialogShards(shards, crop_s=4.0, seed=0), clips, 0.3, batch_size=8, num_workers=0)
    n = sum(len(b["key"]) for b in loader)
    assert n == len(kinds)


# ---------------------------------------------------------------- real samples end to end
@pytest.mark.integration
def test_real_samples_through_dataloader_with_two_workers() -> None:
    dirs = [SCRATCH / "out280", SCRATCH / "outtask"]
    st = SCRATCH / "st_out"
    if not all((d / "shard-000000.tar").exists() for d in dirs) or not st.exists():
        pytest.skip("local sample shards not available")
    aug = Augmenter(seed=0)
    single = DialogShards(dirs, seed=0, augment=aug)
    t0, n_single = time.time(), 0
    for ex in single:
        n_single += 1
        assert ex.wav.shape == (2, 20 * SR) and all(0 <= e["t"] <= 17.5 for e in ex.events)
        if n_single == 40:
            break
    rate_dialog = n_single / (time.time() - t0)
    clips = SmartTurnClips(st, seed=0, augment=aug)
    t0, n_clip = time.time(), 0
    for _ in zip(range(40), clips, strict=False):
        n_clip += 1
    rate_clip = n_clip / (time.time() - t0)

    dialog = DialogShards(dirs, seed=0, augment=aug)
    loader = mixed_loader(dialog, SmartTurnClips(st, seed=0, augment=aug), 0.25, batch_size=8, num_workers=2)
    t0, n, kinds, batches = time.time(), 0, set(), 0
    for batch in loader:
        if batches == 0:
            t_first, t0 = time.time() - t0, time.time()  # exclude worker start-up / first session decode
        else:
            n += batch["wav"].shape[0]
        batches += 1
        kinds |= set(batch["kind"].tolist())
        assert torch.equal(batch["va_len"], batch["wav_len"] // FRAME)
        assert batch["va"].shape[2] == int(batch["va_len"].max()) and batch["events"].shape[2] == 3
        is_clip = batch["kind"] == 1
        assert torch.all(batch["clip_channel"][is_clip] >= 0) and torch.all(batch["clip_channel"][~is_clip] == -1)
        assert torch.all(batch["endpoint"][~is_clip] == -1)
        valid = batch["events"][..., 1] >= 0
        assert torch.all(batch["events"][..., 0][valid] <= 17.5)
        if batches == 25:
            break
    rate_loader = n / (time.time() - t0)
    assert kinds == {0, 1} and dialog.state_dict()["yielded"] > 0
    msg = (f"throughput: dialog {rate_dialog:.1f} ex/s/worker, clips {rate_clip:.1f} ex/s/worker, "
           f"2-worker mixed loader {rate_loader:.1f} ex/s steady state ({n} examples, first batch {t_first:.1f} s)")
    log.info(msg)


@pytest.mark.integration
def test_counting_loader_with_workers_tracks_state(shards: Path) -> None:
    ds = DialogShards(shards, crop_s=8.0, seed=0)
    total = len(list(DialogShards(shards, crop_s=8.0, seed=0)))
    loader = mixed_loader(ds, None, 0.0, batch_size=4, num_workers=2)
    keys = [k for batch in loader for k in batch["key"]]
    assert len(keys) == total and ds.state_dict() == {"epoch": 0, "yielded": total}
    ds.load_state_dict({"epoch": 0, "yielded": 10})
    assert sum(len(b["key"]) for b in loader) == total - 10  # 5 skipped per worker
    assert sum(len(b["key"]) for b in loader) == total  # resume offset cleared after use
