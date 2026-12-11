"""Unit tests for targets, model causality, losses and metrics (CPU, no downloads)."""
import numpy as np
import pytest
import torch

from turnmodel.losses import LossWeights, auc, build_targets, compute_losses, decision_points
from turnmodel.model import FusionConfig, StubEncoder, TurnModel, hint_from_va
from turnmodel.targets import EVENT_IDS, IGNORE, decode_vap, event_targets, vap_targets

FPS = 12.5
SR = 16000


def _va(t50: int, spans: dict[int, list[tuple[float, float]]]) -> torch.Tensor:
    va = torch.zeros(1, 2, t50, dtype=torch.uint8)
    for ch, segs in spans.items():
        for a, b in segs:
            va[0, ch, int(a * 50) : int(b * 50)] = 1
    return va


def _tiny_model() -> TurnModel:
    torch.manual_seed(0)
    return TurnModel(StubEncoder(FPS, 32), FusionConfig(d_model=32, n_layers=2, n_heads=4, dropout=0.0)).eval()


@pytest.mark.unit
def test_vap_bits_follow_future_activity() -> None:
    va = _va(500, {0: [(0.0, 1.0)], 1: [(1.2, 3.0)]})  # spk0 talks until 1.0 s; spk1 from 1.2 s
    cls = vap_targets(va, torch.tensor([500]), 100, FPS)
    bits = decode_vap(cls.clamp(min=0))
    k = int(1.0 * FPS) - 1  # frame ending exactly at 1.0 s
    assert bits[0, k, 0].tolist() == [0, 0, 0, 0]
    assert bits[0, k, 1].tolist() == [0, 1, 1, 1]  # bin 0 (1.0-1.2) silent, later bins active
    k0 = int(0.4 * FPS) - 1  # frame ending at 0.4 s: spk0 active for the next 0.6 s, then silent
    assert bits[0, k0, 0].tolist() == [1, 1, 0, 0]


@pytest.mark.unit
def test_vap_ignores_frames_without_two_seconds_lookahead() -> None:
    va = _va(500, {0: [(0, 10)]})
    cls = vap_targets(va, torch.tensor([500]), 125, FPS)
    last_valid = int((10.0 - 2.0) * FPS) - 1
    assert cls[0, last_valid] != IGNORE
    assert (cls[0, last_valid + 1 :] == IGNORE).all()


@pytest.mark.unit
def test_pause_event_labels_frames_during_mutual_silence() -> None:
    va = _va(500, {0: [(0, 2.0), (2.6, 4.0)]})  # hold: spk0 resumes after 0.6 s
    events = torch.tensor([[[2.0, EVENT_IDS["hold"], 0]]], dtype=torch.float32)
    eot, itr = event_targets(va, torch.tensor([500]), events, 125, FPS)
    labelled = torch.nonzero(eot[0, 0] != IGNORE).flatten().tolist()
    assert labelled[0] == int(2.0 * FPS) - 1  # +0 ms frame ends at the offset
    assert (labelled[-1] + 1) / FPS <= 2.6 + 1e-6  # never past the resume
    assert (eot[0, 0, labelled] == 0).all() and (eot[0, 1] == IGNORE).all() and (itr == IGNORE).all()


@pytest.mark.unit
def test_overlap_event_labels_interjector_while_both_vocal() -> None:
    va = _va(500, {0: [(0, 3.0)], 1: [(2.0, 5.0)]})
    events = torch.tensor([[[2.0, EVENT_IDS["interruption"], 1]]], dtype=torch.float32)
    _, itr = event_targets(va, torch.tensor([500]), events, 125, FPS)
    labelled = torch.nonzero(itr[0, 1] != IGNORE).flatten().tolist()
    assert labelled and (itr[0, 1, labelled] == 1).all() and (itr[0, 0] == IGNORE).all()
    assert (labelled[-1] + 1) / FPS <= 3.0 + 1e-6  # both vocal until 3.0 s; int_max_s = 1.0
    assert labelled[0] == int(2.0 * FPS) - 1  # last frame ending by the onset (no extra lead)


@pytest.mark.unit
def test_noncontent_event_labels_burst_channel_zero_while_other_talks() -> None:
    va = _va(500, {0: [(0, 6.0)]})  # channel 1 stays silent in VA: the burst is not speech
    events = torch.tensor([[[2.0, EVENT_IDS["noncontent"], 1]]], dtype=torch.float32)
    eot, itr = event_targets(va, torch.tensor([500]), events, 125, FPS)
    labelled = torch.nonzero(itr[0, 1] != IGNORE).flatten().tolist()
    assert labelled[0] == int(2.0 * FPS) - 1 and (labelled[-1] + 1) / FPS <= 3.0 + 1e-6
    assert (itr[0, 1, labelled] == 0).all() and (itr[0, 0] == IGNORE).all() and (eot == IGNORE).all()


@pytest.mark.unit
def test_model_is_causal_in_audio_and_hint() -> None:
    model = _tiny_model()
    torch.manual_seed(1)
    wav = torch.randn(1, 2, 8 * SR) * 0.1
    va = (torch.rand(1, 2, 400) > 0.5).to(torch.uint8)
    hint = torch.tensor([[False, True]])
    cut_frame = 50  # 4.0 s
    wav2, va2 = wav.clone(), va.clone()
    wav2[..., cut_frame * SR * 2 // 25 :] = torch.randn_like(wav2[..., cut_frame * SR * 2 // 25 :])
    va2[..., cut_frame * 4 :] = 1 - va2[..., cut_frame * 4 :]
    with torch.no_grad():
        a, b = model(wav, va, hint), model(wav2, va2, hint)
    for key in ("eot", "int"):
        assert torch.allclose(a[key][..., :cut_frame], b[key][..., :cut_frame], atol=1e-5)
        assert not torch.allclose(a[key][..., cut_frame:], b[key][..., cut_frame:], atol=1e-5)
    assert torch.allclose(a["vap"][:, :cut_frame], b["vap"][:, :cut_frame], atol=1e-5)


@pytest.mark.unit
def test_hint_uses_only_frames_own_span() -> None:
    va = torch.zeros(1, 2, 100)
    va[0, 0, 4:8] = 1  # second model frame (80 ms .. 160 ms) fully active
    h = hint_from_va(va, 25, FPS)
    assert h[0, 0, 0] == 0 and h[0, 0, 1] == 1 and h[0, 0, 2] == 0


@pytest.mark.unit
def test_auc_matches_bruteforce() -> None:
    rng = np.random.default_rng(0)
    s, y = rng.integers(0, 5, 200).astype(float), rng.integers(0, 2, 200)
    pos, neg = s[y == 1], s[y == 0]
    brute = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
    assert abs(auc(s, y) - brute) < 1e-12


@pytest.mark.unit
def test_decision_points_one_per_span() -> None:
    lab = torch.full((1, 2, 20), IGNORE)
    lab[0, 0, 3:9] = 1
    lab[0, 1, 12:14] = 0
    sel = decision_points(lab, 2)
    assert torch.nonzero(sel[0, 0]).flatten().tolist() == [5]
    assert torch.nonzero(sel[0, 1]).flatten().tolist() == [13]  # span shorter than offset: last frame


def _synthetic_batch() -> dict:
    va = _va(1000, {0: [(0, 6.0), (6.6, 12.0)], 1: [(4.0, 4.5), (12.4, 20.0)]})
    wav = torch.zeros(1, 2, 20 * SR)
    for ch in range(2):
        mask = va[0, ch].repeat_interleave(SR // 50).float()
        wav[0, ch] = mask * torch.sin(torch.arange(20 * SR) * (0.05 + 0.03 * ch))
    events = torch.tensor([[[6.0, 0, 0], [4.0, 2, 1], [12.0, 1, 0], [-1, -1, -1]]], dtype=torch.float32)
    return {"wav": wav, "va": va, "va_len": torch.tensor([1000]), "events": events,
            "endpoint": torch.tensor([-1]), "clip_channel": torch.tensor([-1]),
            "va_hint_mask": torch.tensor([[False, False]])}


@pytest.mark.unit
def test_tiny_model_overfits_one_batch() -> None:
    model = _tiny_model().train()
    batch = _synthetic_batch()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(60):
        out = model(batch["wav"], batch["va"], batch["va_hint_mask"])
        loss, logs = compute_losses(out, build_targets(batch, out["vap"].shape[1], model.fps), LossWeights())
        assert logs["n_eot"] > 0 and logs["n_int"] > 0
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.3 * first


@pytest.mark.unit
def test_turnbench_items_exact_frames_and_conditions() -> None:
    from turnmodel.losses import turnbench_items

    batch = _synthetic_batch()  # hold at 6.0 (silence 0.6 s), bc at 4.0 (0.5 s overlap), shift at 12.0 (0.4 s)
    n = 250
    eot200 = turnbench_items(batch, FPS, "eot", 0.2, n)
    assert sorted(eot200) == [(0, 0, int(6.2 * FPS) - 1, 0), (0, 0, int(12.2 * FPS) - 1, 1)]
    eot500 = turnbench_items(batch, FPS, "eot", 0.5, n)
    assert eot500 == [(0, 0, int(6.5 * FPS) - 1, 0)]  # the shift has only 0.4 s of silence: dropped
    int200 = turnbench_items(batch, FPS, "int", 0.2, n)
    assert int200 == [(0, 1, int(4.2 * FPS) - 1, 0)]
    assert turnbench_items(batch, FPS, "int", 0.6, n) == []  # overlap ends at 4.5 s: not vocal through 4.6


@pytest.mark.unit
def test_backchannel_in_pause_then_speaker_continues_is_not_interruption() -> None:
    from turnprep.labels import LabelConfig, detect_events

    va = np.zeros((2, 600), dtype=np.uint8)
    va[1, 0:200] = 1  # B talks 0-4 s
    va[0, 210:228] = 1  # A: short "mm" in B's pause (4.2-4.56 s)
    va[1, 220:500] = 1  # B carries on from 4.4 s, overlapping A's "mm"
    events = detect_events(va, 50, LabelConfig())
    assert not [e for e in events if e["type"] == "interruption" and e["speaker"] == 1]
