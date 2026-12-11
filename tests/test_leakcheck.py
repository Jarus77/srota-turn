import io
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import soxr

from turnprep import leakcheck as lc

SR = 16_000
SCRATCH = Path(os.environ.get("TURNPREP_SAMPLE_DIR", "sample-shards"))
SAMPLE_SHARDS = [SCRATCH / "out280" / "shard-000000.tar", SCRATCH / "outtask" / "shard-000000.tar"]
MC = lc.MatchConfig()


def babble(seconds: float, seed: int) -> np.ndarray:
    """Speech-like synthetic audio: gliding harmonic 'syllables' with random formants and pauses."""
    rng = np.random.default_rng(seed)
    out = np.zeros(int(seconds * SR), np.float32)
    pos = 0
    while pos < len(out):
        n = int(rng.uniform(0.12, 0.45) * SR)
        f0 = np.linspace(rng.uniform(90, 250), rng.uniform(90, 250), n)
        phase = 2 * np.pi * np.cumsum(f0) / SR
        formants = rng.uniform([300, 900, 2000], [900, 2000, 3300])
        syl = np.zeros(n)
        for k in range(1, int(3600 / f0.max())):
            gain = sum(np.exp(-((k * f0.mean() - fm) / 180) ** 2) for fm in formants) + 0.05
            syl += gain * np.sin(k * phase) / k**0.5
        seg = (syl * np.hanning(n))[: len(out) - pos]
        out[pos:pos + len(seg)] += 0.1 * seg.astype(np.float32)
        pos += n + int(rng.uniform(0.0, 0.35) * SR)
    return out


def best_match(query: np.ndarray, ref: np.ndarray) -> dict | None:
    """Index `ref` as a one-channel 'benchmark' and look up `query` against it."""
    fps = [lc.fingerprint(ref, phase=p) for p in (0, lc.HOP // 2)]
    index = lc.HashIndex.build([(0, np.concatenate([h for h, _ in fps]), np.concatenate([t for _, t in fps]))],
                               MC.max_bucket)
    matches = lc.score_matches(*index.lookup(*lc.fingerprint(query)), MC)
    return max(matches, key=lambda m: m["matched_s"], default=None)


@pytest.fixture(scope="module")
def clip() -> np.ndarray:
    return babble(40.0, seed=1)


def resample_8k_roundtrip(x: np.ndarray) -> np.ndarray:
    return soxr.resample(soxr.resample(x, SR, 8_000), 8_000, SR).astype(np.float32)


def add_noise(x: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    power = np.mean(x**2)
    noise = np.random.default_rng(seed).normal(0, np.sqrt(power / 10 ** (snr_db / 10)), len(x))
    return (x + noise).astype(np.float32)


@pytest.mark.unit
@pytest.mark.parametrize("name,transform,offset_s", [
    ("identity", lambda x: x, 0.0),
    ("resample 16k->8k->16k", resample_8k_roundtrip, 0.0),
    ("gain -12 dB", lambda x: x * 0.25, 0.0),
    ("gain +6 dB", lambda x: np.clip(x * 2.0, -1, 1), 0.0),
    ("light noise 20 dB SNR", lambda x: add_noise(x, 20.0), 0.0),
    ("3 s trim", lambda x: x[3 * SR:], 3.0),
    ("3 s + odd-sample trim, resampled, noisy", lambda x: add_noise(resample_8k_roundtrip(x[3 * SR + 37:]), 25), 3.0),
])
def test_fingerprint_survives_transform(clip: np.ndarray, name: str, transform, offset_s: float) -> None:
    query = transform(clip)
    m = best_match(query, clip)
    assert m is not None, name
    assert lc.is_leak(m, MC), (name, m)
    assert m["matched_s"] >= 0.6 * len(query) / SR, (name, m)
    assert m["offset_s"] == pytest.approx(offset_s, abs=0.05), (name, m)


@pytest.mark.unit
def test_unrelated_audio_does_not_match(clip: np.ndarray) -> None:
    for seed in (2, 3, 4):
        m = best_match(babble(40.0, seed=seed), clip)
        assert m is None or not lc.is_leak(m, MC), (seed, m)


@pytest.mark.unit
def test_silence_and_tone_produce_no_spurious_match() -> None:
    t = np.arange(30 * SR) / SR
    tone = (0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    assert len(lc.fingerprint(np.zeros(30 * SR, np.float32))[0]) == 0
    assert len(lc.fingerprint(np.zeros(10, np.float32))[0]) == 0  # shorter than one FFT frame
    m = best_match(tone[: 20 * SR], tone[SR // 3:])  # stationary: no temporal contrast, no peaks
    assert m is None or not lc.is_leak(m, MC)


@pytest.mark.unit
def test_best_run_bridges_short_gaps() -> None:
    secs = np.array([0, 1, 2, 5, 6, 20, 21])  # gap of 2 s bridged, gap of 13 s not
    start, end, hits = lc.best_run((secs * lc.FPS).astype(np.int32), max_gap_s=3)
    assert (start, end, hits) == (0, 7, 5)


@pytest.mark.unit
def test_index_lookup_returns_offsets() -> None:
    index = lc.HashIndex.build([(0, np.array([5, 7], np.uint32), np.array([100, 200], np.int32)),
                                (1, np.array([5], np.uint32), np.array([300], np.int32))], max_bucket=10)
    ref, ref_t, off = index.lookup(np.array([5, 9], np.uint32), np.array([90, 1], np.int32))
    assert sorted(zip(ref.tolist(), ref_t.tolist(), off.tolist())) == [(0, 100, 10), (1, 300, 210)]


def _flac48k(x16k: np.ndarray) -> dict:
    buf = io.BytesIO()
    sf.write(buf, soxr.resample(x16k, SR, 48_000), 48_000, format="FLAC", subtype="PCM_24")
    return {"bytes": buf.getvalue(), "path": "x.flac"}


def _write_benchmark(path: Path, convs: dict[str, list[np.ndarray]]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = {"conversation_id": list(convs),
            "speaker_1_audio": [_flac48k(c[0]) for c in convs.values()],
            "speaker_2_audio": [_flac48k(c[1]) for c in convs.values()]}
    pq.write_table(pa.table(rows), path)


@pytest.mark.integration
@pytest.mark.skipif(not all(p.exists() for p in SAMPLE_SHARDS), reason="local sample shards not available")
def test_cli_finds_excerpt_and_ignores_unrelated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chans = {}
    for key, ch, flac in lc.iter_shard_channels(SAMPLE_SHARDS[0]):
        chans.setdefault(key, {})[ch] = lc.decode_16k(flac)
    key = sorted(chans)[0]
    start = int(400.3 * SR)  # deliberately not on a fingerprint frame boundary
    leaked = [chans[key][c][start:start + 20 * SR] for c in (0, 1)]
    # Unrelated real speech: a different conversation, time-reversed, so it is in no training shard.
    other = sorted(chans)[1]
    unrelated = [chans[other][c][100 * SR:160 * SR][::-1].copy() for c in (0, 1)]
    parquet = tmp_path / "bench.parquet"
    _write_benchmark(parquet, {"leaked-conv": leaked, "clean-conv": unrelated})

    out = tmp_path / "report.json"
    argv = ["leakcheck", "--train", str(SAMPLE_SHARDS[0].parent), "--train", str(SAMPLE_SHARDS[1].parent),
            "--turnbench-split", "dev", "--turnbench-parquet", str(parquet), "--out", str(out), "--workers", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    lc.main()

    import json
    report = json.loads(out.read_text())
    by_id = {c["conversation_id"]: c for c in report["conversations"]}
    assert report["summary"]["flagged"] == ["leaked-conv"]
    m = by_id["leaked-conv"]["best_match"]
    assert m["train_key"] == key
    assert m["offset_s"] == pytest.approx(-400.3, abs=0.05)
    assert m["matched_s"] >= 12
    assert not by_id["clean-conv"]["leak"]
    assert report["summary"]["train_channels"] == 26
