from dataclasses import replace

import numpy as np
import pytest

from turnmodel.augment import (
    FRAME,
    SR,
    AugmentConfig,
    Augmenter,
    BabblePool,
    active_power,
    add_noise,
    babble_noise,
    codec_emulation,
    coloured_noise,
    energy_vad,
    g711_roundtrip,
    gilbert_elliott_mask,
    packet_loss,
    pad_clip,
    reverb,
    telephone,
)

OFF = AugmentConfig(p_reverb=0, p_noise=0, p_telephone=0, p_codec=0, p_packet_loss=0, p_gain=0)
ONLY = {
    "reverb": replace(OFF, p_reverb=1.0),
    "noise": replace(OFF, p_noise=1.0, snr_db=(5.0, 5.0)),
    "babble": replace(OFF, p_noise=1.0, p_babble=1.0, snr_db=(5.0, 5.0)),
    "telephone": replace(OFF, p_telephone=1.0),
    "codec": replace(OFF, p_codec=1.0),
    "loss": replace(OFF, p_packet_loss=1.0, loss_rate=(0.1, 0.1)),
    "gain": replace(OFF, p_gain=1.0),
    "all": AugmentConfig(p_reverb=1, p_noise=1, p_telephone=0.5, p_codec=1, p_packet_loss=1, p_gain=1),
}


def click_train(n: int, period: int = 4000, first: int = 1000) -> np.ndarray:
    x = np.zeros(n, dtype=np.float32)
    x[first::period] = 0.5
    return x


def speech_like(n: int, seed: int = 0) -> np.ndarray:
    """Amplitude-modulated harmonic bursts with pauses: a stand-in for speech."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    tone = sum(np.sin(2 * np.pi * f * t) for f in (150, 300, 450, 900, 1800)) / 5
    env = (np.sin(2 * np.pi * 1.5 * t) > 0).astype(np.float32)
    return (0.2 * tone * env + 0.001 * rng.standard_normal(n)).astype(np.float32)


def babble_clips(k: int = 5) -> list[np.ndarray]:
    return [speech_like(SR * 3, seed=i + 10) for i in range(k)]


def xcorr_peak_lag(a: np.ndarray, b: np.ndarray, max_lag: int = 160) -> int:
    n = 1 << int(np.ceil(np.log2(2 * len(a))))
    c = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)
    lags = np.concatenate([np.arange(0, max_lag + 1), np.arange(-max_lag, 0)])
    vals = np.concatenate([c[: max_lag + 1], c[-max_lag:]])
    return int(lags[np.argmax(vals)])


@pytest.mark.unit
@pytest.mark.parametrize("name", sorted(ONLY))
@pytest.mark.parametrize("n", [777, 3200, 16001, 5 * SR])
def test_every_transform_preserves_length(name: str, n: int) -> None:
    aug = Augmenter(ONLY[name], seed=1)
    for seed in range(3):
        y = aug(speech_like(n), babble=babble_clips(), rng=np.random.default_rng(seed))
        assert y.shape == (n,) and y.dtype == np.float32 and np.isfinite(y).all()


@pytest.mark.unit
@pytest.mark.parametrize("name", sorted(ONLY))
def test_every_transform_keeps_alignment(name: str) -> None:
    x = click_train(4 * SR)
    aug = Augmenter(ONLY[name], seed=0)
    for seed in range(5):
        y = aug(x, babble=babble_clips(), rng=np.random.default_rng(seed))
        assert xcorr_peak_lag(y, x) == 0, f"{name} seed {seed} shifted timing"


@pytest.mark.unit
def test_resamplers_and_filters_are_delay_free() -> None:
    x = click_train(2 * SR)
    rng = np.random.default_rng(0)
    for fn in (telephone, codec_emulation):
        y = fn(x, rng)
        assert len(y) == len(x) and xcorr_peak_lag(y, x) == 0
        assert abs(int(np.argmax(np.abs(y[:2000]))) - 1000) <= 2  # first click stays at sample 1000


@pytest.mark.unit
@pytest.mark.parametrize("snr", [5.0, 15.0, 30.0])
@pytest.mark.parametrize("alpha", [0.0, 1.0, 2.0])
def test_coloured_noise_snr(snr: float, alpha: float) -> None:
    x = speech_like(4 * SR)
    noise = coloured_noise(len(x), alpha, np.random.default_rng(0))
    y = add_noise(x, noise, snr, ref_power=1e-3)
    measured = 10 * np.log10(active_power(x) / np.mean((y - x).astype(np.float64) ** 2))
    assert measured == pytest.approx(snr, abs=0.5)


@pytest.mark.unit
def test_augmenter_babble_snr_and_silent_channel_level() -> None:
    x = speech_like(4 * SR)
    cfg = replace(ONLY["babble"], snr_db=(12.0, 12.0))
    y = Augmenter(cfg)(x, babble=babble_clips(), rng=np.random.default_rng(3))
    noise = (y - x) - np.mean(y - x)
    assert 10 * np.log10(active_power(x) / np.mean(noise**2)) == pytest.approx(12.0, abs=1.0)
    silent = Augmenter(cfg)(np.zeros(SR, dtype=np.float32), rng=np.random.default_rng(0))
    level = 10 * np.log10(np.mean(silent.astype(np.float64) ** 2))
    assert level == pytest.approx(cfg.ref_level_dbfs - 12.0, abs=1.0)


@pytest.mark.unit
def test_babble_noise_is_unit_rms_and_full_length() -> None:
    b = babble_noise(SR * 5, babble_clips(), 4, np.random.default_rng(0))
    assert len(b) == SR * 5 and np.sqrt(np.mean(b**2)) == pytest.approx(1.0, rel=1e-3)


@pytest.mark.unit
@pytest.mark.parametrize("law", ["mu", "a"])
def test_g711_roundtrip_is_close_and_quantised(law: str) -> None:
    x = speech_like(SR)
    y = g711_roundtrip(x, law)
    err = 10 * np.log10(np.mean((y - x) ** 2) / np.mean(x**2))
    assert -45 < err < -20  # 8-bit companding: audible-but-small quantisation noise
    assert len(np.unique(np.round(y, 7))) <= 256


@pytest.mark.unit
def test_gilbert_elliott_rate_and_bursts() -> None:
    lost = gilbert_elliott_mask(200_000, 0.08, 3.0, np.random.default_rng(0))
    assert lost.mean() == pytest.approx(0.08, abs=0.01)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], lost.astype(np.int8), [0]])))
    assert np.mean(edges[1::2] - edges[::2]) == pytest.approx(3.0, rel=0.1)
    assert not gilbert_elliott_mask(100, 0.0, 2.0, np.random.default_rng(0)).any()


@pytest.mark.unit
def test_packet_loss_zero_fill_and_repeat() -> None:
    x = np.arange(5 * FRAME, dtype=np.float32)
    lost = np.array([False, True, True, False, True])
    zero = packet_loss(x, lost, repeat=False)
    rep = packet_loss(x, lost, repeat=True)
    assert np.all(zero[FRAME:3 * FRAME] == 0) and np.array_equal(zero[:FRAME], x[:FRAME])
    assert np.array_equal(rep[FRAME:2 * FRAME], x[:FRAME]) and np.array_equal(rep[2 * FRAME:3 * FRAME], x[:FRAME])
    assert np.array_equal(rep[4 * FRAME:], x[3 * FRAME:4 * FRAME])  # repeats the last received packet
    assert np.array_equal(rep[3 * FRAME:4 * FRAME], x[3 * FRAME:4 * FRAME])


@pytest.mark.unit
def test_reverb_keeps_direct_path_at_lag_zero() -> None:
    x = click_train(SR)
    y = reverb(x, 0.5, 3.0, np.random.default_rng(0))
    assert len(y) == len(x) and y[1000] == pytest.approx(0.5, abs=0.05) and np.max(np.abs(y[:1000])) < 1e-6  # causal


@pytest.mark.unit
def test_gain_and_guard_bound_output() -> None:
    x = np.clip(speech_like(SR) * 8, -1, 1)
    y = Augmenter(replace(OFF, p_gain=1.0, gain_db=(6.0, 6.0)))(x, rng=np.random.default_rng(0))
    assert np.max(np.abs(y)) <= 0.99 + 1e-6 and abs(float(np.mean(y))) < 1e-4


@pytest.mark.unit
def test_augmenter_is_deterministic_given_rng() -> None:
    x = speech_like(2 * SR)
    aug = Augmenter(ONLY["all"])
    a = aug(x, babble=babble_clips(), rng=np.random.default_rng(7))
    b = aug(x, babble=babble_clips(), rng=np.random.default_rng(7))
    assert np.array_equal(a, b)


@pytest.mark.unit
def test_energy_vad_finds_bursts() -> None:
    x = np.zeros(2 * SR, dtype=np.float32)
    x[SR // 2:SR] = 0.3 * np.sin(np.arange(SR // 2) * 0.1)
    va = energy_vad(x)
    assert len(va) == 2 * SR // FRAME
    assert va[26:49].all() and not va[:24].any() and not va[51:].any()


@pytest.mark.unit
def test_pad_clip_only_pads_when_not_already_silent() -> None:
    rng = np.random.default_rng(0)
    speech_to_end = 0.3 * np.ones(SR + 100, dtype=np.float32)
    padded, va = pad_clip(speech_to_end, np.ones(len(speech_to_end) // FRAME, np.uint8), rng, 0.3)
    assert len(padded) % FRAME == 0 and len(va) == len(padded) // FRAME
    assert len(speech_to_end) - FRAME < len(padded) <= len(speech_to_end) + 0.3 * SR
    ends_silent = np.concatenate([speech_to_end[:SR // 2], np.zeros(SR // 2, np.float32)])
    va_silent = energy_vad(ends_silent)
    for _ in range(10):
        out, _ = pad_clip(ends_silent, va_silent, rng, 0.3)
        assert len(out) == len(ends_silent) // FRAME * FRAME


@pytest.mark.unit
def test_babble_pool_excludes_own_session() -> None:
    pool = BabblePool(capacity=3)
    for i in range(5):
        pool.add(f"k{i}", np.ones(SR, dtype=np.float32) * i)
    pool.add("short", np.ones(10, dtype=np.float32))
    assert len(pool) == 3
    picked = pool.sample(np.random.default_rng(0), 5, exclude="k4")
    assert sorted(float(p[0]) for p in picked) == [2.0, 3.0]
