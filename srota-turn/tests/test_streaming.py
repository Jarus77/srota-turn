"""Streaming inference must equal ``SrotaTurn.predict`` exactly (CPU, tiny random models).

``predict`` is the procedure behind the published scores: overlapping windows, each frame read from the
window that has seen enough of it. ``SrotaTurnStream`` runs the same windows incrementally, computing only
new audio, so it has to reproduce ``predict`` however the audio is chunked and however long the stream
runs (many windows, past the encoder's and the fusion transformer's left context).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from srota_turn import SrotaTurn, SrotaTurnStream, TurnPrediction
from srota_turn.inference import build_model

SR = 16_000
HOP = 1280
TINY_CONFIG = {
    "format_version": 1,
    "architecture": "srota-turn",
    "encoder_config": {
        "num_mel_bins": 128, "d_model": 32, "encoder_layers": 2, "encoder_attention_heads": 4,
        "encoder_ffn_dim": 64, "downsample_hidden_size": 8, "output_dim": 16, "n_window": 50,
        "n_window_infer": 800,
    },
    "encoder_left_context_frames": 8,
    # 4 s fusion context = 50 frames, shorter than the 52-frame test windows.
    "fusion": {"d_model": 32, "n_layers": 2, "n_heads": 4, "ffn_mult": 4, "dropout": 0.1, "left_context_s": 4.0},
    "fps": 12.5,
    "sample_rate": SR,
}
ATOL = 2e-5
WIN_S, CTX_S = 4.0, 2.0  # small windows (52 frames, 26 warm-up) so a 12 s test stream spans many


def _tiny(seed: int = 0) -> SrotaTurn:
    torch.manual_seed(seed)
    model = build_model(TINY_CONFIG)
    with torch.no_grad():  # zero-initialised params would hide mix-ups: randomise everything
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return SrotaTurn(model, TINY_CONFIG, torch.device("cpu"), amp=False)


def _audio(seconds: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    wav = 0.1 * rng.standard_normal((2, int(seconds * SR)))
    wav[:, int(2 * SR) : int(3 * SR)] *= 1e-4  # a near-silent stretch exercises the running mel floor
    wav[1, int(5 * SR) : int(6 * SR)] *= 20.0  # a loud burst raises it mid-stream
    return wav.astype(np.float32)


def _predict(srota: SrotaTurn, wav: np.ndarray, agent: bool = True, **kw) -> dict[str, np.ndarray]:
    kw = {"window_s": WIN_S, "context_s": CTX_S, **kw}
    out = srota.predict(wav[0], wav[1] if agent else None, **kw)
    return {"eot": out.eot, "int": out.int}


def _stream(srota: SrotaTurn, **kw):
    return srota.stream(**{"window_s": WIN_S, "context_s": CTX_S, **kw})


def _concat(preds: list[TurnPrediction]) -> dict[str, np.ndarray]:
    return {
        "eot": np.concatenate([p.eot for p in preds], axis=1),
        "int": np.concatenate([p.int for p in preds], axis=1),
        "times": np.concatenate([p.times for p in preds]),
    }


def _push_in_chunks(stream: SrotaTurnStream, wav: np.ndarray, sizes: list[int]) -> dict[str, np.ndarray]:
    preds, pos, i = [], 0, 0
    while pos < wav.shape[1]:
        n = sizes[i % len(sizes)]
        preds.append(stream.push(wav[0, pos : pos + n], wav[1, pos : pos + n]))
        pos, i = pos + n, i + 1
    return _concat(preds)


@pytest.fixture(scope="module")
def srota() -> SrotaTurn:
    return _tiny()


@pytest.fixture(scope="module")
def wav() -> np.ndarray:
    return _audio(12.0)


@pytest.fixture(scope="module")
def reference(srota: SrotaTurn, wav: np.ndarray) -> dict[str, np.ndarray]:
    return _predict(srota, wav)


@pytest.mark.parametrize("sizes", [
    [HOP],                      # exactly one frame per push
    [12_345],                   # not frame aligned
    [1, 999, 7_777, 31],        # tiny and irregular
    [13 * HOP],                 # one encoder chunk (1.04 s) per push
    [5 * 13 * HOP + 640],       # several chunks at once, straddling chunk boundaries
])
def test_stream_equals_predict(srota, wav, reference, sizes) -> None:
    got = _push_in_chunks(_stream(srota), wav, sizes)
    n = wav.shape[1] // HOP
    for key in ("eot", "int"):
        assert got[key].shape == (2, n)
        assert got[key].dtype == np.float32
        np.testing.assert_allclose(got[key], reference[key], atol=ATOL, rtol=0)
    np.testing.assert_allclose(got["times"], np.arange(1, n + 1) / 12.5, rtol=0, atol=1e-6)


def test_reference_spans_many_windows_and_both_contexts(srota, wav) -> None:
    n = wav.shape[1] // HOP
    stream = _stream(srota)
    assert n > 2 * stream.window_frames  # 150 frames: windows open every 26 frames, 5 of them
    assert n > srota.model.encoder.left_context_frames + 13
    assert stream.window_frames > round(srota.model.cfg.left_context_s * srota.fps)  # fusion cache evicts


def test_default_windows_equal_predict_defaults(srota) -> None:
    wav = _audio(45.0, seed=7)
    want = srota.predict(wav[0], wav[1])
    got = _push_in_chunks(srota.stream(), wav, [4 * HOP + 99])
    np.testing.assert_allclose(got["eot"], want.eot, atol=ATOL, rtol=0)
    np.testing.assert_allclose(got["int"], want.int, atol=ATOL, rtol=0)


def test_whole_stream_in_one_push(srota, wav, reference) -> None:
    got = _stream(srota).push(wav[0], wav[1])
    np.testing.assert_allclose(got.eot, reference["eot"], atol=ATOL, rtol=0)
    np.testing.assert_allclose(got.int, reference["int"], atol=ATOL, rtol=0)


def test_channels_may_arrive_unevenly(srota, wav, reference) -> None:
    stream = _stream(srota)
    half = wav.shape[1] // 2
    first = stream.push(wav[0, :half], wav[1, : HOP // 2])  # agent lags: only what both have is scored
    assert first.eot.shape[1] == 0
    second = stream.push(None, wav[1, HOP // 2 :])
    third = stream.push(wav[0, half:], None)
    got = _concat([first, second, third])
    np.testing.assert_allclose(got["eot"], reference["eot"], atol=ATOL, rtol=0)


def test_missing_agent_channel_is_silence(srota, wav) -> None:
    want = _predict(srota, wav, agent=False)
    stream = _stream(srota)
    got = _concat([stream.push(wav[0, i : i + 4000], silence_agent=True) for i in range(0, wav.shape[1], 4000)])
    np.testing.assert_allclose(got["eot"], want["eot"], atol=ATOL, rtol=0)
    np.testing.assert_allclose(got["int"], want["int"], atol=ATOL, rtol=0)


def test_reset_starts_a_new_stream(srota, wav, reference) -> None:
    stream = _stream(srota)
    stream.push(_audio(9.3, seed=9)[0], _audio(9.3, seed=9)[1])
    stream.reset()
    assert stream.frames == 0
    got = stream.push(wav[0], wav[1])
    np.testing.assert_allclose(got.eot, reference["eot"], atol=ATOL, rtol=0)
    assert got.times[0] == pytest.approx(HOP / SR)


def test_resampled_input_is_scored(srota) -> None:
    rng = np.random.default_rng(4)
    wav8k = (0.1 * rng.standard_normal((2, 8000 * 6))).astype(np.float32)
    stream = _stream(srota, sample_rate=8000)
    got = _concat([stream.push(wav8k[0, i : i + 800], wav8k[1, i : i + 800]) for i in range(0, wav8k.shape[1], 800)])
    # The default low-latency resampler holds back ~8 ms, so at most one frame is still pending.
    assert 6 * 12.5 - 1 <= got["eot"].shape[1] <= 6 * 12.5
    assert np.isfinite(got["eot"]).all() and np.isfinite(got["int"]).all()


def test_rejects_bad_input(srota) -> None:
    stream = _stream(srota)
    with pytest.raises(ValueError, match="1-D"):
        stream.push(np.zeros((2, 100), dtype=np.float32), np.zeros(100, dtype=np.float32))
    with pytest.raises(ValueError, match="silence_agent"):
        stream.push(np.zeros(100, dtype=np.float32), np.zeros(100, dtype=np.float32), silence_agent=True)
    with pytest.raises(ValueError, match="sample_rate"):
        srota.stream(sample_rate=0)


REAL_WEIGHTS = Path(os.environ.get("SROTA_TURN_WEIGHTS", PKG_ROOT.parent / "hf"))


@pytest.mark.skipif(not (REAL_WEIGHTS / "model.safetensors").is_file(), reason="real weights not available")
def test_real_weights_stream_equals_predict() -> None:
    srota = SrotaTurn.from_pretrained(REAL_WEIGHTS, device="cpu")
    wav = _audio(45.0, seed=5)  # four default windows
    out = srota.predict(wav[0], wav[1])
    want = {"eot": out.eot, "int": out.int}
    got = _push_in_chunks(srota.stream(), wav, [HOP * 3 + 17])
    np.testing.assert_allclose(got["eot"], want["eot"], atol=1e-4, rtol=0)
    np.testing.assert_allclose(got["int"], want["int"], atol=1e-4, rtol=0)


def test_peek_scores_without_committing(srota, wav, reference) -> None:
    stream = _stream(srota)
    cut = 70 * HOP + 300
    stream.push(wav[0, :cut], wav[1, :cut])
    ahead = slice(cut, cut + 3 * HOP)
    peeked = stream.peek(wav[0, ahead], wav[1, ahead])
    assert stream.frames == 70
    np.testing.assert_allclose(peeked.eot, reference["eot"][:, 70:73], atol=ATOL, rtol=0)
    np.testing.assert_allclose(peeked.times, np.arange(71, 74) / 12.5, rtol=0, atol=1e-6)
    # Peek with different audio, then commit the real audio: the peeks left no trace.
    stream.peek(np.ones(5 * HOP, np.float32), None, silence_agent=True)
    rest = stream.push(wav[0, cut:], wav[1, cut:])
    np.testing.assert_allclose(rest.eot, reference["eot"][:, 70:], atol=ATOL, rtol=0)
    np.testing.assert_allclose(rest.int, reference["int"][:, 70:], atol=ATOL, rtol=0)


def test_peek_needs_16k_input(srota) -> None:
    with pytest.raises(ValueError, match="16 kHz"):
        srota.stream(sample_rate=8000).peek(np.zeros(1280, np.float32), None, silence_agent=True)
