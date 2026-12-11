"""Tests for the causal Qwen3-ASR audio encoder wrapper (src/turnmodel/encoder.py)."""

import logging
import time

import pytest
import torch

from turnmodel.encoder import (
    HOP,
    CausalAudioEncoder,
    EncoderConfig,
    LogMel,
    attention_mask,
    frame_end_samples,
    num_output_frames,
)

logger = logging.getLogger(__name__)

SR = 16_000
TINY = EncoderConfig(d_model=32, encoder_layers=2, encoder_attention_heads=4, encoder_ffn_dim=64,
                     downsample_hidden_size=8, output_dim=16)
ATOL = 1e-4


def _tiny(causal: bool, left_context_frames: int | None = None) -> CausalAudioEncoder:
    torch.manual_seed(0)
    return CausalAudioEncoder(TINY, causal=causal, left_context_frames=left_context_frames).eval()


def _prefix_max_diff(enc: CausalAudioEncoder, x: torch.Tensor, n: int, seed: int = 1) -> float:
    """Max |diff| over the first frames of x[:n] vs x[:n] + different (louder) noise remainder."""
    gen = torch.Generator().manual_seed(seed)
    alt = x.clone()
    alt[:, n:] = torch.randn(x.shape[0], x.shape[1] - n, generator=gen)
    with torch.no_grad():
        short = enc(x[:, :n])
        full = enc(alt)
    k = short.shape[1]
    assert k > 0
    return (short - full[:, :k]).abs().max().item()


def _noise(seconds: float, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return 0.1 * torch.randn(1, int(seconds * SR), generator=gen)


# ----------------------------------------------------------------------------- unit


@pytest.mark.unit
def test_causal_attention_mask_is_lower_triangular() -> None:
    mask = attention_mask(6, causal=True, left_context_frames=None, window=104)
    assert torch.equal(mask, torch.tril(torch.ones(6, 6, dtype=torch.bool)))


@pytest.mark.unit
def test_causal_attention_mask_left_context() -> None:
    mask = attention_mask(6, causal=True, left_context_frames=2, window=104)
    for i in range(6):
        assert mask[i].nonzero().flatten().tolist() == list(range(max(0, i - 2), i + 1))


@pytest.mark.unit
def test_noncausal_mask_is_block_diagonal() -> None:
    mask = attention_mask(10, causal=False, left_context_frames=None, window=4)
    assert mask[0, 3] and mask[3, 0] and not mask[3, 4] and mask[9, 8]


@pytest.mark.unit
def test_frame_counts_and_rates() -> None:
    assert num_output_frames(SR * 8, causal=True) == 100  # 12.5 Hz
    assert num_output_frames(SR * 8, causal=False) == 104  # 13 per second
    assert num_output_frames(SR * 3 + 700, causal=False) == 3 * 13 + 1  # partial tail frame
    assert num_output_frames(1279, causal=True) == 0
    assert _tiny(True).frame_rate_hz == 12.5 and _tiny(False).frame_rate_hz == 13.0
    assert frame_end_samples(3).tolist() == [1280, 2560, 3840]
    assert frame_end_samples(14, causal=False)[11:].tolist() == [96 * HOP, 100 * HOP, 108 * HOP]


@pytest.mark.unit
def test_output_shape_matches_frame_count() -> None:
    for causal in (True, False):
        enc = _tiny(causal)
        wav = _noise(2.37).repeat(2, 1)
        out = enc(wav)
        assert out.shape == (2, enc.num_frames(wav.shape[1]), TINY.output_dim)


@pytest.mark.unit
def test_causal_mel_ignores_future_samples() -> None:
    mel, x = LogMel(128), _noise(1.0)
    n = 5 * HOP + 37
    alt = x.clone()
    alt[:, n:] = 3.0 * torch.randn(1, x.shape[1] - n)
    short, full = mel(x[:, :n], causal=True), mel(alt, causal=True)
    assert short.shape[-1] == n // HOP
    torch.testing.assert_close(short, full[..., : short.shape[-1]], atol=1e-5, rtol=0)
    # the stock (centred STFT + global max) features do look ahead
    assert (mel(x[:, :n], causal=False) - mel(alt, causal=False)[..., : n // HOP]).abs().max() > 1e-3


@pytest.mark.unit
def test_conv_stack_reads_only_up_to_frame_end() -> None:
    """Perturbing mel frames >= 8(k+1) must not change conv outputs 0..k (causal chunks)."""
    enc = _tiny(True)
    mel = torch.randn(1, 128, 3 * 104)
    for k in (0, 5, 12, 13, 25, 37):
        alt = mel.clone()
        alt[..., 8 * (k + 1):] = torch.randn_like(alt[..., 8 * (k + 1):])
        with torch.no_grad():
            a, b = enc.downsample(mel)[:, : k + 1], enc.downsample(alt)[:, : k + 1]
        torch.testing.assert_close(a, b, atol=1e-6, rtol=0)


@pytest.mark.unit
@pytest.mark.parametrize("n_seconds", [0.5, 1.03, 2.0, 2.71])
def test_tiny_prefix_causality(n_seconds: float) -> None:
    x = _noise(4.0)
    assert _prefix_max_diff(_tiny(True), x, int(n_seconds * SR)) < ATOL
    assert _prefix_max_diff(_tiny(True, left_context_frames=5), x, int(n_seconds * SR)) < ATOL


@pytest.mark.unit
def test_tiny_noncausal_leaks_future() -> None:
    assert _prefix_max_diff(_tiny(False), _noise(4.0), int(2.0 * SR)) > 1e-3


@pytest.mark.unit
def test_gradient_checkpointing_and_bf16_autocast() -> None:
    enc = _tiny(True)
    enc.train()
    enc.set_gradient_checkpointing(True)
    wav = _noise(1.5)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = enc(wav)
    assert out.dtype == torch.bfloat16
    out.float().pow(2).mean().backward()
    assert enc.conv2d1.weight.grad is not None and torch.isfinite(enc.conv2d1.weight.grad).all()


@pytest.mark.unit
def test_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        _tiny(True)(torch.zeros(SR))
    with pytest.raises(ValueError):
        CausalAudioEncoder(TINY, left_context_frames=-1)


# ----------------------------------------------------------------------------- integration


@pytest.fixture(scope="module")
def pretrained() -> CausalAudioEncoder:
    return CausalAudioEncoder.from_pretrained("Qwen/Qwen3-ASR-0.6B", causal=True).eval()


@pytest.mark.integration
@pytest.mark.parametrize("n_seconds", [1.0, 3.33, 5.5])
def test_pretrained_prefix_causality(pretrained: CausalAudioEncoder, n_seconds: float) -> None:
    x = _noise(8.0, seed=3)
    n = int(n_seconds * SR)
    pretrained.causal = True
    diff = _prefix_max_diff(pretrained, x, n)
    logger.info("causal prefix diff (n=%.2fs): %.2e", n_seconds, diff)
    assert diff < ATOL


@pytest.mark.integration
def test_pretrained_noncausal_fails_prefix_test(pretrained: CausalAudioEncoder) -> None:
    x = _noise(8.0, seed=3)
    pretrained.causal = False
    try:
        diff = _prefix_max_diff(pretrained, x, int(3.33 * SR))
    finally:
        pretrained.causal = True
    logger.info("non-causal prefix diff: %.2e", diff)
    assert diff > 1e-2


@pytest.mark.integration
def test_pretrained_report(pretrained: CausalAudioEncoder) -> None:
    n_params = sum(p.numel() for p in pretrained.parameters())
    wav = _noise(10.0, seed=5)
    with torch.no_grad():
        pretrained(wav[:, :SR])  # warm-up
        t0 = time.perf_counter()
        out = pretrained(wav)
        elapsed = time.perf_counter() - t0
    logger.info("frame_rate_hz=%.2f output_dim=%d params=%.1fM cpu_s_per_10s=%.3f",
                pretrained.frame_rate_hz, pretrained.output_dim, n_params / 1e6, elapsed)
    assert pretrained.frame_rate_hz == 12.5 and pretrained.output_dim == 1024
    assert out.shape == (1, 125, 1024)
    assert torch.isfinite(out).all()
    assert 150e6 < n_params < 250e6
