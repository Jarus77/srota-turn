"""Open Yap conversion + split: tiny synthetic conversations, an energy VAD stands in for Silero (CPU, fast)."""
import io
import json
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from turnmodel import data
from turnprep import openyap_va as ova
from turnprep import prep_openyap as po
from turnprep import split_openyap as so
from turnprep.labels import detect_events

SR = 16_000
CFG = po.PrepConfig(chunk_max_s=20.0, shard_target_s=30.0)
# speaker a talks in A_SPANS, b in B_SPANS (seconds); a 40 s conversation with holds, shifts and a backchannel
A_SPANS = [(0.5, 4.0), (4.6, 8.0), (14.0, 22.0), (30.0, 36.0)]
B_SPANS = [(8.5, 13.5), (17.0, 17.5), (22.6, 29.4)]
DUR = 40.0


def energy_vad(x: np.ndarray, duration_s: float) -> np.ndarray:
    n = int(round(duration_s * 50))
    frames = x[: n * 320].reshape(-1, 320)
    return np.pad(np.sqrt((frames ** 2).mean(axis=1)) > 0.02, (0, max(0, n - len(frames))))


@pytest.fixture(autouse=True)
def _energy_vad(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ova, "voice_activity", energy_vad)


def tone(spans: list[tuple[float, float]], amp: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.zeros(int(DUR * SR), dtype=np.float32)
    for s, e in spans:
        x[int(s * SR):int(e * SR)] = amp * rng.standard_normal(int(e * SR) - int(s * SR))
    return np.clip(x, -0.99, 0.99)


def words(spans: list[tuple[float, float]], prefix: str) -> list[dict]:
    out = []
    for i, (s, e) in enumerate(spans):
        t = s
        while t < e - 0.05:
            out.append({"word": f"{prefix}{i}", "start": round(t, 3), "end": round(min(e, t + 0.4), 3), "type": "word"})
            t += 0.45
    return out


def write_conv(root: Path, conv_id: str, bleed_into_a: float = 0.0, meta: dict | None = None,
               skip: tuple[str, ...] = ()) -> Path:
    d = root / conv_id
    d.mkdir(parents=True)
    a = tone(A_SPANS, 0.3, 1) + tone(B_SPANS, 0.3 * bleed_into_a, 2)
    files = {"speaker_a.flac": a, "speaker_b.flac": tone(B_SPANS, 0.3, 2)}
    for name, x in files.items():
        if name not in skip:
            sf.write(d / name, x, SR, subtype="PCM_16")
    m = {"conversation_id": conv_id, "speaker_a_id": f"spk_{conv_id[-4:]}a", "speaker_b_id": f"spk_{conv_id[-4:]}b",
         "duration_seconds": DUR, "is_segment": False, "source_conversation_id": None, **(meta or {})}
    jsons = {"meta.json": m}
    for t, spans in (("a", A_SPANS), ("b", B_SPANS)):
        w = words(spans, t)
        jsons[f"speaker_{t}_transcript.json"] = {"words": w}
        jsons[f"speaker_{t}_alignment.json"] = {"words": [{**x, "aligned": True} for x in w]}
        jsons[f"speaker_{t}_events.json"] = {"events": []}
        jsons[f"speaker_{t}_meta.json"] = {"speaker_id": m[f"speaker_{t}_id"], "age_range": "35-44", "gender": "x",
                                          "country": "ZZ"}
    for name, obj in jsons.items():
        if name not in skip:
            (d / name).write_text(json.dumps(obj))
    return d


def delivery(ids: list[str], bleed: dict | None = None, clipping: dict | None = None) -> po.Delivery:
    bl = {c: {"bleed": "no", "tracks": {"speaker_a": {"bleed": "no"}, "speaker_b": {"bleed": "no"}}} for c in ids}
    bl.update(bleed or {})
    ver = {c: {"clipping_pct": (clipping or {}).get(c, {"a": 0, "b": 0}), "anchored": True} for c in ids}
    return po.Delivery(frozenset(ids), bl, ver, {}, {c: DUR for c in ids})


def bleed_a(conv_id: str) -> dict:
    return {conv_id: {"bleed": "yes", "tracks": {"speaker_a": {"bleed": "yes", "level_db": 10.0},
                                                 "speaker_b": {"bleed": "no", "level_db": None}}}}


def read_tar(path: Path) -> dict[str, bytes]:
    with tarfile.open(path) as tar:
        return {m.name: tar.extractfile(m).read() for m in tar.getmembers()}


@pytest.mark.unit
@pytest.mark.parametrize("n_frames,max_frames", [(1, 10), (10, 10), (11, 10), (1000, 300), (2001, 1000)])
def test_chunk_bounds_cover_without_gaps(n_frames: int, max_frames: int) -> None:
    b = po.chunk_bounds(n_frames, max_frames)
    assert b[0][0] == 0 and b[-1][1] == n_frames
    assert all(e0 == s1 for (_, e0), (s1, _) in zip(b, b[1:]))
    assert all(0 < e - s <= max_frames for s, e in b)


@pytest.mark.unit
def test_gated_tracks_follow_bleed_flags() -> None:
    d = delivery(["c1", "c2"], {"c2": {"tracks": {"speaker_a": {"bleed": "unknown"}, "speaker_b": {"bleed": "no"}}},
                                **bleed_a("c1")})
    assert po.gated_tracks("c1", d, "bleed") == (True, False)
    assert po.gated_tracks("c2", d, "bleed") == (True, False)
    assert po.gated_tracks("missing", d, "bleed") == (True, True)
    assert po.gated_tracks("c1", d, "none") == (False, False) and po.gated_tracks("c1", d, "all") == (True, True)
    with pytest.raises(ValueError):
        po.gated_tracks("c1", d, "sometimes")


@pytest.mark.unit
def test_screen_reasons() -> None:
    d = delivery(["conv_full", "conv_seg", "conv_clip"], clipping={"conv_clip": {"a": 2.5, "b": 0}})
    ok = {"speaker_a_id": "spk_1", "speaker_b_id": "spk_2"}
    assert po.screen("conv_other", ok, d, CFG) == "not_in_manifest"
    assert po.screen("conv_seg", {**ok, "is_segment": True, "source_conversation_id": "conv_full"}, d, CFG) \
        == "segment_of_delivered_conversation"
    assert po.screen("conv_seg", {**ok, "is_segment": True, "source_conversation_id": "conv_gone"}, d, CFG) is None
    assert po.screen("conv_clip", ok, d, CFG) == "clipping"
    assert po.screen("conv_full", {"speaker_a_id": "spk_1"}, d, CFG) == "missing_speaker_id"
    assert po.screen("conv_full", ok, d, CFG) is None


@pytest.mark.unit
def test_echo_fraction_detects_duplicated_transcripts() -> None:
    own = [(1.0, 1.3, "hello"), (2.0, 2.2, "there"), (5.0, 5.2, "yeah")]
    assert ova.echo_fraction(own, own) == 1.0
    assert ova.echo_fraction(own, [(1.1, 1.4, "hello")]) == pytest.approx(1 / 3, abs=1e-3)
    assert ova.echo_fraction(own, [(3.0, 3.3, "hello"), (5.0, 5.2, "no")]) == 0.0
    assert ova.echo_fraction([], own) == 0.0


@pytest.mark.unit
def test_gate_removes_partner_bleed_only_on_flagged_tracks(tmp_path: Path) -> None:
    conv = write_conv(tmp_path, "conv_0000bled", bleed_into_a=0.5)
    raw = ova.label_conversation(conv, (False, False), 0.2)
    gated = ova.label_conversation(conv, (True, False), 0.2)
    b_only = ova.gate_row([(s + 0.3, e - 0.3) for s, e in B_SPANS], raw.n_frames, 0.0) & ~ova.gate_row(
        A_SPANS, raw.n_frames, 0.3)
    assert raw.va[0][b_only].mean() > 0.9  # ungated: the bleed reads as speaker a talking over b
    assert gated.va[0][b_only].sum() == 0
    assert gated.va_removed[0] > 0.2 and np.array_equal(gated.va[1], raw.va[1])
    own = ova.gate_row(A_SPANS, raw.n_frames, 0.0)
    assert gated.va[0][own].mean() > 0.95  # own speech kept


@pytest.mark.unit
def test_process_conversation_writes_oto_format_chunks(tmp_path: Path) -> None:
    conv = write_conv(tmp_path / "in", "conv_00000001")
    rec = po.process_conversation(conv, delivery(["conv_00000001"]), CFG, tmp_path / "stage")
    assert rec["status"] == "ok" and rec["duration_s"] == pytest.approx(DUR)
    assert [c["key"] for c in rec["chunks"]] == ["conv_00000001-c00", "conv_00000001-c01"]
    total = Counter()
    for c in rec["chunks"]:
        key = c["key"]
        meta = json.loads((tmp_path / "stage" / f"{key}.json").read_text())
        va = np.load(tmp_path / "stage" / f"{key}.va.npy")
        assert va.dtype == np.uint8 and va.shape == (2, int(c["duration_s"] * 50))
        for ch in (0, 1):
            x, sr = sf.read(tmp_path / "stage" / f"{key}.ch{ch}.flac", dtype="int16")
            assert sr == SR and x.ndim == 1 and len(x) == va.shape[1] * 320
        assert {"key", "source", "duration_s", "frame_hz", "speech_ratio", "redacted", "events", "session_type",
                "speakers"} <= set(meta)
        assert meta["source"] == "openyap" and meta["frame_hz"] == 50 and meta["redacted"] == []
        assert [s["speaker_id"] for s in meta["speakers"]] == ["spk_0001a", "spk_0001b"]
        blob = json.dumps(meta)
        assert not any(f in blob for f in ("age_range", "gender", "country", "ZZ"))  # no demographics copied
        assert meta["events"] == detect_events(va.astype(bool), 50, ova.CFG, [])  # what preflight recomputes
        total.update(e["type"] for e in meta["events"])
    assert total["hold"] >= 1 and total["shift"] >= 2 and rec["events"] == dict(total)


@pytest.mark.unit
@pytest.mark.parametrize("skip,reason", [(("speaker_b.flac",), "missing_files"),
                                         (("speaker_a_alignment.json",), "missing_files")])
def test_process_conversation_excludes_incomplete(tmp_path: Path, skip: tuple[str, ...], reason: str) -> None:
    conv = write_conv(tmp_path, "conv_00000002", skip=skip)
    rec = po.process_conversation(conv, delivery(["conv_00000002"]), CFG, tmp_path / "stage")
    assert rec["status"] == "excluded" and rec["reason"] == reason and not (tmp_path / "stage").exists()


@pytest.mark.unit
def test_transcript_echo_excludes_conversation(tmp_path: Path) -> None:
    conv = write_conv(tmp_path, "conv_00000003")
    (conv / "speaker_b_transcript.json").write_text((conv / "speaker_a_transcript.json").read_text())
    rec = po.process_conversation(conv, delivery(["conv_00000003"]), CFG, tmp_path / "stage")
    assert rec["reason"] == "transcript_bleed"


def make_part(path: Path, convs_root: Path, extra: dict[str, bytes] | None = None) -> None:
    with tarfile.open(path, "w") as tar:
        for f in sorted(convs_root.rglob("*")) if convs_root.exists() else []:
            if f.is_file():
                tar.add(f, arcname=f"conversations/{f.relative_to(convs_root)}")
        for name, blob in (extra or {}).items():
            info = tarfile.TarInfo(name)
            info.size = len(blob)
            tar.addfile(info, io.BytesIO(blob))


@pytest.mark.unit
def test_extract_part_skips_unsafe_members(tmp_path: Path) -> None:
    make_part(tmp_path / "part-0001.tar", tmp_path / "none", {"conversations/conv_x/meta.json": b"{}",
                                                              "../evil.txt": b"x", "conversations/../../evil2": b"x",
                                                              "other/conv_y/meta.json": b"{}"})
    root = po.extract_part(tmp_path / "part-0001.tar", tmp_path / "out")
    assert (root / "conv_x" / "meta.json").is_file()
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "evil2").exists()
    assert not (tmp_path / "out" / "other").exists()


@pytest.mark.unit
def test_convert_parts_end_to_end_and_load(tmp_path: Path) -> None:
    ids = ["conv_000000a1", "conv_000000a2", "conv_000000a3", "conv_000000a4"]
    staging = tmp_path / "staging"
    write_conv(staging / "p1", ids[0])
    write_conv(staging / "p1", ids[1], bleed_into_a=0.5)
    write_conv(staging / "p2", ids[2], meta={"is_segment": True, "source_conversation_id": ids[0]})
    write_conv(staging / "p2", ids[3], skip=("speaker_b.flac",))
    raw = tmp_path / "raw"
    raw.mkdir()
    make_part(raw / "part-0001.tar", staging / "p1")
    make_part(raw / "part-0002.tar", staging / "p2")
    bleed = {c: {"bleed": "no", "tracks": {"speaker_a": {"bleed": "no"}, "speaker_b": {"bleed": "no"}}} for c in ids}
    bleed.update(bleed_a(ids[1]))
    meta = {"manifest.json": {"conversation_ids": ids}, "bleed.json": bleed, "pair_sessions.json": {},
            "verification.json": {"conversations": {c: {"clipping_pct": {"a": 0, "b": 0}} for c in ids}, "files": {}}}
    make_part(raw / "part-0003.tar", tmp_path / "none",
              {f"conversations/{k}": json.dumps(v).encode() for k, v in meta.items()})
    out = tmp_path / "prepared" / "openyap"
    stats = po.convert(raw, out, tmp_path / "work", workers=0, limit=0, cfg=CFG)

    assert stats["conversations_ok"] == 2 and stats["chunks"] == 4
    assert stats["excluded"] == {"segment_of_delivered_conversation": 1, "missing_files": 1}
    assert stats["gated_tracks"] == 1 and stats["speakers"] == 4 and stats["hours"] == pytest.approx(2 * DUR / 3600, abs=0.005)
    assert not list((tmp_path / "work").glob("part-*")) and not any((tmp_path / "work" / "_stage").glob("*"))
    shards = sorted(out.glob("*.tar"))
    assert shards and all(len(read_tar(s)) % 4 == 0 for s in shards)

    ds = data.DialogShards([out], crop_s=10.0, seed=0, augment=None, agent_dropout_p=0.0, swap_p=0.0)
    exs = list(ds)
    assert len(exs) == 8 and {e.source for e in exs} == {"openyap"}
    assert all(e.wav.shape == (2, 500 * 320) and e.va.shape == (2, 500) for e in exs)
    batch = data.collate(exs)
    assert int((batch["events"][..., 1] >= 0).sum()) > 0

    # a re-run skips finished parts and keeps the stats
    again = po.convert(raw, out, tmp_path / "work", workers=0, limit=0, cfg=CFG)
    assert again["conversations_ok"] == 2 and sorted(out.glob("*.tar")) == shards


# ---------------------------------------------------------------- split

def rec(cid: str, spk: tuple[str, str], hours: float, n_chunks: int = 2, seg: dict | None = None) -> dict:
    d = hours * 3600
    return {"conversation_id": cid, "status": "ok", "duration_s": d, "speakers": list(spk), "segment": seg or {},
            "chunks": [{"key": f"{cid}-c{i:02d}", "duration_s": d / n_chunks} for i in range(n_chunks)]}


BASE = {"train": ["oto1", "oto2"], "val": ["oto3"], "test": ["oto4"],
        "held_out_speakers": {"test": ["s_t"], "val": ["s_v"]}, "stats": {"hours_in": 1.0}}


def pair_records(n_pairs: int = 60, per_pair: int = 3) -> list[dict]:
    return [rec(f"conv_p{p:03d}_{k}", (f"spk_{p:03d}a", f"spk_{p:03d}b"), 0.5 + 0.1 * k)
            for p in range(n_pairs) for k in range(per_pair)]


@pytest.mark.unit
def test_split_components_speaker_disjoint_and_base_unchanged() -> None:
    records = pair_records()
    m = so.build_manifest(records, BASE, so.OpenYapSplitConfig())
    st = m["stats"]["openyap"]
    assert st["method"] == "components" and st["dropped"]["mixed_val_train"] == 0
    assert m["train"][:2] == BASE["train"] and m["val"][:1] == BASE["val"] and m["test"] == BASE["test"]
    assert m["stats"]["hours_in"] == 1.0 and m["held_out_speakers"]["test"] == ["s_t"]
    val_hours, total = st["splits"]["val"]["hours"], st["hours"]
    assert 0.75 * 0.03 * total <= val_hours <= 1.25 * 0.03 * total
    by_key = {c["key"]: r for r in records for c in r["chunks"]}
    spk = {name: {s for k in m[name] if k in by_key for s in by_key[k]["speakers"]} for name in ("train", "val")}
    assert spk["val"] and not spk["val"] & spk["train"]
    assert set(m["held_out_speakers"]["openyap_val"]) == spk["val"]
    for r in records:  # all chunks of a conversation in the same split
        assert len({name for name in ("train", "val") for c in r["chunks"] if c["key"] in m[name]}) == 1


@pytest.mark.unit
def test_split_falls_back_to_greedy_cut_for_one_component() -> None:
    spk = [f"spk_{i:03d}" for i in range(100)]
    rng = np.random.default_rng(0)
    records = [rec(f"conv_{i:04d}", tuple(rng.choice(spk, 2, replace=False)), 0.5) for i in range(400)]
    records += [rec(f"conv_ring{i:03d}", (spk[i], spk[(i + 1) % 100]), 0.5) for i in range(100)]
    m = so.build_manifest(records, BASE, so.OpenYapSplitConfig())
    st = m["stats"]["openyap"]
    assert st["method"] == "greedy_cut" and st["speaker_components"] == 1
    assert st["splits"]["val"]["conversations"] > 0
    keys = {name: {k.rsplit("-c", 1)[0] for k in m[name] if k.startswith("conv_")} for name in ("train", "val")}
    held = set(m["held_out_speakers"]["openyap_val"])
    by_id = {r["conversation_id"]: set(r["speakers"]) for r in records}
    assert all(by_id[c] <= held for c in keys["val"]) and not any(by_id[c] & held for c in keys["train"])


@pytest.mark.unit
def test_split_drops_overlapping_segments_and_checks_ids() -> None:
    seg = lambda s, e: {"is_segment": True, "source_conversation_id": "conv_src", "segment_start_seconds": s,  # noqa: E731
                        "segment_end_seconds": e}
    records = pair_records() + [rec("conv_s1", ("spk_x", "spk_y"), 0.1, seg=seg(0, 600)),
                                rec("conv_s2", ("spk_x", "spk_y"), 0.1, seg=seg(300, 900)),
                                rec("conv_s3", ("spk_x", "spk_y"), 0.1, seg=seg(600, 1200))]
    m = so.build_manifest(records, BASE, so.OpenYapSplitConfig())
    assert m["stats"]["openyap"]["dropped"]["overlapping_segment"] == 1
    keys = set(m["train"]) | set(m["val"])
    assert "conv_s1-c00" in keys and "conv_s3-c00" in keys and "conv_s2-c00" not in keys
    with pytest.raises(ValueError):
        so.build_manifest(pair_records() + [rec("conv_bad", ("s_t", "spk_z"), 0.1)], BASE, so.OpenYapSplitConfig())


@pytest.mark.unit
def test_pair_session_check_counts_mismatches() -> None:
    records = pair_records(n_pairs=2, per_pair=2)
    ps = {r["conversation_id"]: {"pair_session_count": 2} for r in records}
    assert so.pair_session_check(records, ps) == {"speaker_pairs": 2, "conversations_with_count_mismatch": 0}
    ps[records[0]["conversation_id"]]["pair_session_count"] = 3
    assert so.pair_session_check(records, ps)["conversations_with_count_mismatch"] == 1


@pytest.mark.unit
def test_limit_run_leaves_part_unfinished(tmp_path: Path) -> None:
    ids = ["conv_000000b1", "conv_000000b2"]
    for c in ids:
        write_conv(tmp_path / "staging", c)
    raw = tmp_path / "raw"
    raw.mkdir()
    make_part(raw / "part-0001.tar", tmp_path / "staging")
    meta = {"manifest.json": {"conversation_ids": ids}, "bleed.json": {}, "pair_sessions.json": {},
            "verification.json": {"conversations": {}}}
    make_part(raw / "part-0002.tar", tmp_path / "none",
              {f"conversations/{k}": json.dumps(v).encode() for k, v in meta.items()})
    out = tmp_path / "out"
    smoke = po.convert(raw, out, tmp_path / "work", workers=0, limit=1, cfg=CFG)
    assert smoke["conversations_seen"] == 1 and not (out / "_done").exists()
    full = po.convert(raw, out, tmp_path / "work", workers=0, limit=0, cfg=CFG)
    assert full["conversations_ok"] == 2 and full["gated_tracks"] == 4  # no bleed info: both tracks gated
    assert (out / "_done" / "0001").is_file()
