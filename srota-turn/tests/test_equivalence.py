"""Srota-Turn must reproduce turnmodel exactly (CPU, tiny random models, no network, no real weights)."""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = PKG_ROOT.parent / "src"
for p in (PKG_ROOT, REPO_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from srota_turn import SrotaTurn, TurnPrediction, __version__
from turnmodel.encoder import CausalAudioEncoder, EncoderConfig
from turnmodel.infer import predict_long
from turnmodel.model import FusionConfig, TurnModel

SR = 16_000
HOP = 1280
WIN_S, CTX_S = 20.0, 10.0  # evaluation settings (= package defaults)
# Real Qwen3-ASR audio_config keys that EncoderConfig ignores are kept to mimic the exported file.
TINY_AUDIO_CONFIG = {
    "num_mel_bins": 128, "d_model": 32, "encoder_layers": 2, "encoder_attention_heads": 4,
    "encoder_ffn_dim": 64, "downsample_hidden_size": 8, "output_dim": 16, "n_window": 50,
    "n_window_infer": 800, "model_type": "qwen3_asr_audio_encoder", "activation_function": "gelu",
}
ENC_LEFT_CONTEXT = 8
TINY_FUSION = FusionConfig(d_model=32, n_layers=2, n_heads=4, dropout=0.1, left_context_s=20.0)


def _reference_model(seed: int = 0) -> TurnModel:
    torch.manual_seed(seed)
    enc = CausalAudioEncoder(EncoderConfig.from_dict(TINY_AUDIO_CONFIG), causal=True,
                             left_context_frames=ENC_LEFT_CONTEXT)
    model = TurnModel(enc, TINY_FUSION)
    with torch.no_grad():  # zero-initialised params would hide key mix-ups: randomise everything
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return model.eval()


def _export(model: TurnModel, out: Path) -> Path:
    """Write model.safetensors + config.json in turnmodel.release_export's format."""
    tensors = {k: v.detach().to(torch.float32).contiguous().clone() for k, v in model.state_dict().items()}
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    config = {
        "format_version": 1, "architecture": "srota-turn", "base_encoder": "Qwen/Qwen3-ASR-0.6B",
        "encoder_config": TINY_AUDIO_CONFIG, "encoder_left_context_frames": ENC_LEFT_CONTEXT,
        "fusion": dataclasses.asdict(TINY_FUSION), "fps": 12.5, "sample_rate": SR, "training_step": 123,
        "n_parameters": int(sum(t.numel() for t in tensors.values())),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return out


def _audio(seconds: float, seed: int = 0, sr: int = SR) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (0.1 * rng.standard_normal((2, int(seconds * sr)))).astype(np.float32)


@pytest.fixture(scope="module")
def pair(tmp_path_factory: pytest.TempPathFactory) -> tuple[TurnModel, SrotaTurn]:
    ref = _reference_model()
    srota = SrotaTurn.from_pretrained(_export(ref, tmp_path_factory.mktemp("export")), device="cpu")
    return ref, srota


def test_version() -> None:
    assert __version__ == "0.2.0"


def test_strict_load_matches_state_dict(pair: tuple[TurnModel, SrotaTurn]) -> None:
    ref, srota = pair
    a, b = ref.state_dict(), srota.model.state_dict()
    assert list(a) == list(b)
    for k in a:
        assert torch.equal(a[k], b[k]), k
    assert not srota.model.training
    assert srota.fps == 12.5


def test_strict_load_rejects_missing_keys(tmp_path: Path) -> None:
    ref = _reference_model()
    _export(ref, tmp_path)
    tensors = {k: v.contiguous() for k, v in ref.state_dict().items() if k != "hint_token"}
    save_file(tensors, str(tmp_path / "model.safetensors"))
    with pytest.raises(RuntimeError, match="hint_token"):
        SrotaTurn.from_pretrained(tmp_path, device="cpu")


def test_defaults_match_evaluation(pair: tuple[TurnModel, SrotaTurn]) -> None:
    import inspect

    sig = inspect.signature(SrotaTurn.predict).parameters
    assert sig["window_s"].default == 20.0 and sig["context_s"].default == 10.0
    assert sig["sample_rate"].default == SR
    load = inspect.signature(SrotaTurn.from_pretrained).parameters
    assert load["batch_windows"].default == 8 and load["amp"].default is True


def test_predict_equals_turnmodel_predict_long(pair: tuple[TurnModel, SrotaTurn]) -> None:
    ref, srota = pair
    wav = _audio(45.0)
    want = predict_long(ref, wav[0], wav[1], SR, window_s=WIN_S, context_s=CTX_S, batch_windows=8, amp=False)
    got = srota.predict(wav[0], wav[1])
    assert isinstance(got, TurnPrediction)
    for key in ("eot", "int"):
        arr = getattr(got, key)
        assert arr.shape == want[key].shape == (2, int(45.0 * 12.5))
        assert arr.dtype == np.float32
        np.testing.assert_allclose(arr, want[key], atol=1e-5, rtol=0)
    assert not np.allclose(got.eot[0], got.eot[0].mean())  # outputs actually vary


def test_resampling_and_missing_channel_match_reference(pair: tuple[TurnModel, SrotaTurn]) -> None:
    ref, srota = pair
    wav = _audio(23.0, seed=1, sr=8000)
    want = predict_long(ref, wav[0], np.zeros_like(wav[0]), 8000, WIN_S, CTX_S, batch_windows=8, amp=False)
    got = srota.predict(wav[0], sample_rate=8000)
    np.testing.assert_allclose(got.eot, want["eot"], atol=1e-5, rtol=0)
    np.testing.assert_allclose(got.int, want["int"], atol=1e-5, rtol=0)


def test_causal(pair: tuple[TurnModel, SrotaTurn]) -> None:
    _, srota = pair
    wav = _audio(45.0, seed=2)
    cut_frame = 300  # 24.0 s, inside the second window's kept span
    alt = wav.copy()
    alt[:, cut_frame * HOP :] = _audio(45.0, seed=3)[:, cut_frame * HOP :]
    a, b = srota.predict(wav[0], wav[1]), srota.predict(alt[0], alt[1])
    np.testing.assert_allclose(a.eot[:, :cut_frame], b.eot[:, :cut_frame], atol=1e-6, rtol=0)
    np.testing.assert_allclose(a.int[:, :cut_frame], b.int[:, :cut_frame], atol=1e-6, rtol=0)
    assert not np.allclose(a.eot[:, cut_frame:], b.eot[:, cut_frame:])
    assert a.times[cut_frame - 1] == pytest.approx(cut_frame * HOP / SR)


@pytest.mark.parametrize("seconds", [0.05, 0.08, 1.0, 3.33, 21.7, 45.0])
def test_output_lengths(pair: tuple[TurnModel, SrotaTurn], seconds: float) -> None:
    _, srota = pair
    wav = _audio(seconds, seed=4)
    out = srota.predict(wav[0], wav[1])
    n = int(np.floor(wav.shape[1] / HOP))
    assert out.eot.shape == out.int.shape == (2, n) and out.times.shape == (n,) and len(out) == n
    np.testing.assert_allclose(out.times, (np.arange(n) + 1) / 12.5, rtol=1e-6)


def test_rejects_bad_input(pair: tuple[TurnModel, SrotaTurn]) -> None:
    _, srota = pair
    with pytest.raises(ValueError, match="1-D"):
        srota.predict(_audio(1.0))
    with pytest.raises(ValueError, match="sample_rate"):
        srota.predict(_audio(1.0)[0], sample_rate=0)


def test_rejects_unknown_format(tmp_path: Path) -> None:
    _export(_reference_model(), tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**cfg, "format_version": 99}))
    with pytest.raises(ValueError, match="format_version"):
        SrotaTurn.from_pretrained(tmp_path, device="cpu")


def test_missing_files_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        SrotaTurn.from_pretrained(tmp_path, device="cpu")
