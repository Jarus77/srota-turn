"""Tests for turnmodel.infer: checkpoint loading and causal windowed long-form prediction (CPU, tiny models)."""
import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

from turnmodel.encoder import CausalAudioEncoder, EncoderConfig
from turnmodel.infer import (
    ALIGN_FRAMES,
    TurnModelPredictor,
    export_weights,
    load_bundle,
    load_model,
    predict_long,
    window_plan,
)
from turnmodel.model import FusionConfig, StubEncoder, TurnModel
from turnmodel.train import TrainConfig

SR = 16_000
HOP = 1280
# Fusion sees 1 s (12 frames) per layer, 2 layers + stub conv: receptive field ~25 frames, well inside
# the 52-frame (4.16 s) warm-up context used below, so windowed output must equal one full pass.
TINY_FUSION = FusionConfig(d_model=32, n_layers=2, n_heads=4, dropout=0.0, left_context_s=1.0)
WIN_S, CTX_S = 104 / 12.5, 52 / 12.5
TINY_ENC = EncoderConfig(d_model=32, encoder_layers=2, encoder_attention_heads=4, encoder_ffn_dim=64,
                         downsample_hidden_size=8, output_dim=16)


def _stub_model(seed: int = 0) -> TurnModel:
    torch.manual_seed(seed)
    return TurnModel(StubEncoder(12.5, 16), TINY_FUSION).eval()


def _qwen_like_model() -> TurnModel:
    """Tiny random CausalAudioEncoder: per-chunk positions, so window alignment matters."""
    torch.manual_seed(0)
    return TurnModel(CausalAudioEncoder(TINY_ENC, causal=True, left_context_frames=8), TINY_FUSION).eval()


def _audio(seconds: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (0.1 * rng.standard_normal((2, int(seconds * SR)))).astype(np.float32)


def _full_pass(model: TurnModel, wav: np.ndarray) -> dict[str, np.ndarray]:
    with torch.no_grad():
        out = model(torch.from_numpy(wav)[None])
    return {k: torch.sigmoid(out[k][0]).numpy() for k in ("eot", "int")}


@pytest.mark.unit
@pytest.mark.parametrize("n_frames", [1, 50, 104, 105, 400, 1000])
def test_window_plan_tiles_frames_and_respects_context(n_frames: int) -> None:
    plan = window_plan(n_frames, 104, 52)
    covered = np.concatenate([np.arange(w.keep, w.end) for w in plan])
    assert np.array_equal(covered, np.arange(n_frames))  # every frame exactly once, in order
    for w in plan:
        assert w.start % ALIGN_FRAMES == 0 and w.end - w.start <= 104
        assert w.start == 0 or w.keep - w.start >= 52


@pytest.mark.unit
def test_window_plan_rejects_bad_sizes() -> None:
    with pytest.raises(ValueError):
        window_plan(100, 52, 52)
    with pytest.raises(ValueError):
        window_plan(100, 100, 13)


@pytest.mark.unit
@pytest.mark.parametrize("factory", [_stub_model, _qwen_like_model])
def test_predict_long_equals_full_pass(factory) -> None:
    model = factory()
    wav = _audio(41.3)
    full = _full_pass(model, wav)
    long = predict_long(model, wav[0], wav[1], SR, window_s=WIN_S, context_s=CTX_S)
    assert long["eot"].shape == full["eot"].shape == (2, wav.shape[1] // HOP)
    for k in ("eot", "int"):
        np.testing.assert_allclose(long[k], full[k], atol=2e-5)


@pytest.mark.unit
def test_misaligned_window_would_break_equivalence() -> None:
    """Control: the real encoder's chunk-local positions make a non-1.04 s-aligned start differ."""
    model = _qwen_like_model()
    wav = _audio(20.0)
    full = _full_pass(model, wav)
    for start, should_match in ((26, True), (27, False)):
        part = _full_pass(model, wav[:, start * HOP :])
        tail = slice(start + 60, full["eot"].shape[1])
        close = np.allclose(part["eot"][:, 60:], full["eot"][:, tail], atol=2e-5)
        assert close == should_match


@pytest.mark.unit
def test_predict_long_is_causal() -> None:
    model = _stub_model()
    wav = _audio(30.0)
    cut = int(17.37 * SR)  # not on a frame or chunk boundary
    alt = wav.copy()
    alt[:, cut:] = _audio(30.0, seed=5)[:, cut:] * 3.0
    a = predict_long(model, wav[0], wav[1], SR, WIN_S, CTX_S)
    b = predict_long(model, alt[0], alt[1], SR, WIN_S, CTX_S)
    prefix = predict_long(model, wav[0, :cut], wav[1, :cut], SR, WIN_S, CTX_S)
    n = cut // HOP  # frames that end at or before the cut
    for k in ("eot", "int"):
        np.testing.assert_allclose(a[k][:, :n], b[k][:, :n], atol=1e-6)
        np.testing.assert_allclose(prefix[k], a[k][:, :n], atol=1e-5)
        assert not np.allclose(a[k][:, n + 1 :], b[k][:, n + 1 :], atol=1e-4)


@pytest.mark.unit
def test_batched_windows_match_unbatched() -> None:
    model = _stub_model()
    wav = _audio(37.0)
    one = predict_long(model, wav[0], wav[1], SR, WIN_S, CTX_S, batch_windows=1)
    many = predict_long(model, wav[0], wav[1], SR, WIN_S, CTX_S, batch_windows=4)
    for k in ("eot", "int"):
        np.testing.assert_allclose(one[k], many[k], atol=1e-5)


@pytest.mark.unit
def test_predict_long_handles_short_and_unequal_channels() -> None:
    model = _stub_model()
    out = predict_long(model, np.zeros(1000, np.float32), np.zeros(500, np.float32), SR)
    assert out["eot"].shape == (2, 0)
    out = predict_long(model, _audio(3.0)[0], _audio(2.0)[1], SR)
    assert out["int"].shape == (2, 3 * SR // HOP)
    assert np.all((out["int"] >= 0) & (out["int"] <= 1))


@pytest.mark.unit
def test_predictor_maps_speakers_to_channels() -> None:
    model = _stub_model()
    wav = _audio(12.0)
    pred = TurnModelPredictor(model, window_s=WIN_S, context_s=CTX_S)(wav[0], wav[1], SR)
    direct = predict_long(model, wav[0], wav[1], SR, WIN_S, CTX_S)
    assert pred["fps"] == 12.5
    for task in ("eot", "int"):
        np.testing.assert_allclose(pred[task][1], direct[task][0])
        np.testing.assert_allclose(pred[task][2], direct[task][1])
    assert not np.allclose(pred["eot"][1], pred["eot"][2])


def _stub_config() -> TrainConfig:
    return TrainConfig(encoder="stub", fusion=TINY_FUSION, seed=7)


def _save_stub_checkpoint(path: Path, extra: dict | None = None) -> TurnModel:
    cfg = _stub_config()
    torch.manual_seed(3)
    model = TurnModel(StubEncoder(), cfg.fusion).eval()
    state = {"model": model.state_dict(), "config": {**dataclasses.asdict(cfg), **(extra or {})}, "step": 1500,
             "optimizer": {"state": {}}, "rng": {"numpy": np.random.get_state()}}
    torch.save(state, path)
    return model


@pytest.mark.unit
def test_load_model_rebuilds_from_checkpoint_config(tmp_path: Path) -> None:
    ref = _save_stub_checkpoint(tmp_path / "latest.pt", extra={"future_option": 1})  # unknown keys tolerated
    bundle = load_bundle(str(tmp_path / "latest.pt"))
    assert bundle.step == 1500 and bundle.config.fusion == TINY_FUSION and not bundle.model.training
    wav = _audio(5.0)
    for k in ("eot", "int"):
        np.testing.assert_allclose(_full_pass(bundle.model, wav)[k], _full_pass(ref, wav)[k])


@pytest.mark.unit
def test_weights_only_export_roundtrip(tmp_path: Path) -> None:
    ref = _save_stub_checkpoint(tmp_path / "latest.pt")
    out = export_weights(str(tmp_path / "latest.pt"), tmp_path / "w.pt")
    state = torch.load(out, weights_only=False)
    assert set(state) == {"model", "config", "step", "source"}
    wav = _audio(4.0)
    np.testing.assert_allclose(_full_pass(load_model(str(out)), wav)["eot"], _full_pass(ref, wav)["eot"])


@pytest.mark.unit
def test_bare_state_dict_needs_config(tmp_path: Path) -> None:
    ref = _save_stub_checkpoint(tmp_path / "latest.pt")
    torch.save(ref.state_dict(), tmp_path / "bare.pt")
    with pytest.raises(ValueError):
        load_model(str(tmp_path / "bare.pt"))
    model = load_model(str(tmp_path / "bare.pt"), config=_stub_config())
    wav = _audio(3.0)
    np.testing.assert_allclose(_full_pass(model, wav)["int"], _full_pass(ref, wav)["int"])


@pytest.mark.unit
def test_missing_checkpoint_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model(str(tmp_path / "nope.pt"))


@pytest.mark.unit
def test_fetch_s3_verifies_object_and_pins_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """latest.pt is overwritten during training: a copy that straddles a replacement is retried, and a
    pinned identity is served from the verified local copy even after S3 has moved on."""
    from turnmodel import infer

    stats = iter([(10, "t1"), (10, "t2"), (10, "t2"), (10, "t2"), (10, "t3")])  # replaced during 1st copy
    monkeypatch.setattr(infer, "_s3_stat", lambda uri: next(stats))

    codes = iter([1, 0])  # first copy fails as aws does when the object is replaced (PreconditionFailed)

    def fake_run(cmd: list[str], **kwargs: object) -> object:
        Path(cmd[4]).write_bytes(b"x" * 10)
        return type("R", (), {"returncode": next(codes), "stderr": "PreconditionFailed"})()

    monkeypatch.setattr(infer.subprocess, "run", fake_run)
    uri = "s3://bucket/runs/r/ckpt/latest.pt"
    path = infer.fetch(uri, tmp_path)
    ident = infer._identity(f"s3|{uri}|10|t2")
    assert path.name == f"{ident}-latest.pt" and path.read_bytes() == b"x" * 10
    assert not list(tmp_path.glob("*.part"))
    assert infer.fetch(uri, tmp_path, expect_identity=ident) == path  # S3 now at t3: local pinned copy wins
    with pytest.raises(RuntimeError, match="changed"):
        infer.fetch(uri, tmp_path, expect_identity="000000000000")


@pytest.mark.unit
def test_fetch_s3_real_failure_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from turnmodel import infer

    monkeypatch.setattr(infer, "_s3_stat", lambda uri: (10, "t1"))
    monkeypatch.setattr(infer.subprocess, "run",
                        lambda cmd, **kw: type("R", (), {"returncode": 1, "stderr": "AccessDenied"})())
    with pytest.raises(RuntimeError, match="AccessDenied"):
        infer.fetch("s3://bucket/x.pt", tmp_path)
