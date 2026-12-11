"""Optional int8 weights (CPU): Linear layers quantized dynamically; streaming stays close to predict."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from srota_turn import SrotaTurn
from srota_turn.inference import build_model

HOP = 1280
CONFIG = {
    "format_version": 1, "architecture": "srota-turn",
    "encoder_config": {"num_mel_bins": 128, "d_model": 32, "encoder_layers": 2, "encoder_attention_heads": 4,
                       "encoder_ffn_dim": 64, "downsample_hidden_size": 8, "output_dim": 16, "n_window": 50,
                       "n_window_infer": 800},
    "encoder_left_context_frames": 8,
    "fusion": {"d_model": 32, "n_layers": 2, "n_heads": 4, "ffn_mult": 4, "dropout": 0.1, "left_context_s": 4.0},
    "fps": 12.5, "sample_rate": 16000,
}


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory) -> Path:
    torch.manual_seed(0)
    model = build_model(CONFIG)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    out = tmp_path_factory.mktemp("tiny_q")
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out / "model.safetensors"))
    (out / "config.json").write_text(json.dumps(CONFIG))
    return out


def _audio(seconds: float) -> np.ndarray:
    return (0.1 * np.random.default_rng(1).standard_normal((2, int(seconds * 16000)))).astype(np.float32)


def test_int8_replaces_every_linear(model_dir) -> None:
    q = SrotaTurn.from_pretrained(model_dir, device="cpu", quantize="int8")
    float_linears = [n for n, m in q.model.named_modules() if type(m) is torch.nn.Linear]
    assert float_linears == []
    assert q.quantize == "int8"


def test_int8_stream_matches_int8_predict_closely(model_dir) -> None:
    # Dynamic int8 scales each matmul's activations by the batch it sees, so streaming (few frames, windows
    # batched together) and predict (whole windows) round slightly differently: close, not bit-exact.
    q = SrotaTurn.from_pretrained(model_dir, device="cpu", quantize="int8")
    wav = _audio(12.0)
    want = q.predict(wav[0], wav[1], window_s=4.0, context_s=2.0)
    stream = q.stream(window_s=4.0, context_s=2.0)
    parts = [stream.push(wav[0, i : i + 3 * HOP + 7], wav[1, i : i + 3 * HOP + 7])
             for i in range(0, wav.shape[1], 3 * HOP + 7)]
    got = np.concatenate([p.eot for p in parts], axis=1)
    assert np.abs(got - want.eot).max() < 0.02


def test_int8_stays_close_to_float(model_dir) -> None:
    f = SrotaTurn.from_pretrained(model_dir, device="cpu")
    q = SrotaTurn.from_pretrained(model_dir, device="cpu", quantize="int8")
    wav = _audio(6.0)
    d = np.abs(f.predict(wav[0], wav[1]).eot - q.predict(wav[0], wav[1]).eot)
    assert d.mean() < 0.02


def test_quantize_rejects_bad_values(model_dir) -> None:
    with pytest.raises(ValueError, match="quantize"):
        SrotaTurn.from_pretrained(model_dir, device="cpu", quantize="int4")
    with pytest.raises(ValueError, match="CPU"):
        SrotaTurn.from_pretrained(model_dir, device="meta", quantize="int8")
