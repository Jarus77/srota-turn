"""Tests for checkpoint evaluation: metrics, bootstrap/paired verdicts, data helpers and an end-to-end run."""
import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from turnmodel import eval_data as ed
from turnmodel import eval_metrics as em
from turnmodel import evaluate
from turnmodel.losses import auc
from turnmodel.model import FusionConfig, StubEncoder, TurnModel
from turnmodel.train import TrainConfig

FPS = 12.5
SAMPLE_SHARDS = Path(os.environ.get("TURNPREP_SAMPLE_DIR", "sample-shards")) / "pf" / "oto-280h"


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------- metrics


@pytest.mark.unit
def test_fast_auc_matches_reference_with_ties() -> None:
    rng = _rng()
    for _ in range(20):
        n = int(rng.integers(2, 200))
        scores = np.round(rng.random(n), 1)  # many ties
        labels = rng.integers(0, 2, n)
        ref, got = auc(scores, labels), em.fast_auc(scores, labels)
        assert (np.isnan(ref) and np.isnan(got)) or got == pytest.approx(ref, abs=1e-12)


@pytest.mark.unit
def test_best_threshold_is_optimal_balanced_accuracy() -> None:
    rng = _rng(1)
    labels = rng.integers(0, 2, 300)
    scores = np.round(labels * 0.3 + rng.random(300), 2)
    thr = em.best_threshold(scores, labels)
    brute = max(em.balanced_accuracy(scores, labels, t) for t in np.unique(scores))
    assert em.balanced_accuracy(scores, labels, thr) == pytest.approx(brute)
    assert em.best_threshold(scores, np.ones(300)) == 0.5


@pytest.mark.unit
def test_balanced_accuracy_simple() -> None:
    assert em.balanced_accuracy(np.array([0.9, 0.8, 0.1, 0.6]), np.array([1, 1, 0, 0]), 0.5) == pytest.approx(0.75)
    assert np.isnan(em.balanced_accuracy(np.array([0.1]), np.array([1]), 0.5))


@pytest.mark.unit
def test_bootstrap_indices_are_seeded() -> None:
    a, b = em.bootstrap_indices(15, 100, 3), em.bootstrap_indices(15, 100, 3)
    assert a.shape == (100, 15) and np.array_equal(a, b) and a.max() < 15
    assert not np.array_equal(a, em.bootstrap_indices(15, 100, 4))


@pytest.mark.unit
@pytest.mark.parametrize(("ci", "expected"), [
    ([0.01, 0.05], "improved"), ([-0.05, -0.001], "worse"), ([-0.01, 0.02], "no significant change"),
    ([0.0, 0.0], "no significant change"), (None, "no CI"),
])
def test_verdict(ci: list | None, expected: str) -> None:
    assert em.verdict(ci) == expected


@pytest.mark.unit
def test_combine_verdicts() -> None:
    assert em.combine(["improved", "no significant change"]) == "partly improved"
    assert em.combine(["improved", "improved"]) == "improved"
    assert em.combine(["worse", "no significant change"]) == "worse"
    assert em.combine(["improved", "worse"]) == "mixed"
    assert em.combine(["no significant change", "no CI"]) == "no significant change"
    assert em.combine(["no CI", "no CI"]) == "no CI"


def _synthetic_conversations(n_conv: int, signal: float, seed: int, noise_seed: int | None = None) -> list:
    """Per-conversation item scores whose separation grows with `signal` (same labels for every seed)."""
    rng_lab, rng_noise = _rng(seed), _rng(seed if noise_seed is None else noise_seed)
    convs = []
    for _ in range(n_conv):
        conv = {}
        for key in em.ITEM_KEYS:
            labels = rng_lab.integers(0, 2, 40)
            conv[key] = (labels * signal + rng_noise.random(40), labels)
        convs.append(conv)
    return convs


@pytest.mark.unit
def test_summarize_ci_brackets_point_estimate() -> None:
    convs = _synthetic_conversations(12, 0.5, 0)
    metrics, _, reps = em.summarize(convs, em.pick_thresholds(convs), em.bootstrap_indices(12, 300, 0))
    assert reps.shape == (300, len(em.METRICS))
    for name in em.METRICS:
        lo, hi = metrics[name]["ci"]
        assert lo <= metrics[name]["value"] <= hi
    perfect = _synthetic_conversations(5, 2.0, 0)
    assert em.summarize(perfect, em.pick_thresholds(perfect), np.zeros((0, 5), int))[0]["eot_auc@200"]["value"] == 1.0


@pytest.mark.unit
def test_paired_difference_detects_real_improvement_and_not_noise() -> None:
    boot = em.bootstrap_indices(15, 500, 0)
    weak, strong = _synthetic_conversations(15, 0.2, 0), _synthetic_conversations(15, 1.0, 0)
    noisy_twin = _synthetic_conversations(15, 0.2, 0, noise_seed=99)  # same labels/signal, other noise
    stats = {}
    for name, convs in (("weak", weak), ("strong", strong), ("twin", noisy_twin)):
        _, point, reps = em.summarize(convs, em.pick_thresholds(convs), boot)
        stats[name] = (point, reps)
    up = em.paired(*stats["weak"], *stats["strong"])
    assert up["verdict"] == "improved" and up["metrics"]["eot_auc@200"]["diff"] > 0
    assert em.paired(*stats["strong"], *stats["weak"])["verdict"] == "worse"
    same = em.paired(*stats["weak"], *stats["weak"])
    assert same["verdict"] == "no significant change" and same["metrics"]["int_auc@200"]["diff"] == 0.0
    assert em.paired(*stats["weak"], *stats["twin"])["verdict"] == "no significant change"


@pytest.mark.unit
def test_decision_items_follow_turnbench_rules() -> None:
    va = np.zeros((2, 500), np.uint8)
    va[0, 0:100] = 1  # speaker 0 talks until 2.0 s, then silence; speaker 1 starts at 3.0 s
    va[1, 150:400] = 1
    va[0, 300:330] = 1  # speaker 0 backchannels during speaker 1's turn (6.0-6.6 s)
    events = [{"type": "shift", "speaker": 0, "t": 2.0}, {"type": "backchannel", "speaker": 0, "t": 6.0},
              {"type": "unknown", "speaker": 1, "t": 1.0}]
    items = em.decision_items(va, events, FPS, 125)
    for ms in em.OFFSETS_MS:
        frame = int(np.floor((2.0 + ms / 1000) * FPS + 1e-9)) - 1
        assert items[f"eot@{ms}"].tolist() == [[0, frame, 1]]
        frame = int(np.floor((6.0 + ms / 1000) * FPS + 1e-9)) - 1
        assert items[f"int@{ms}"].tolist() == [[0, frame, 0]]
    probs = {"eot": np.zeros((2, 125)), "int": np.zeros((2, 125))}
    probs["eot"][0, items["eot@200"][0, 1]] = 0.7
    assert em.score_items(probs, items)["eot@200"][0].tolist() == [0.7]


@pytest.mark.unit
def test_diagnostic_int_subsets() -> None:
    va = np.zeros((2, 1000), np.uint8)
    va[0, 0:450] = 1  # A talks 0-9 s
    va[1, 100:250] = 1  # interruption at 2 s that A talks through (A keeps talking 7 s)
    va[1, 300:330] = 1  # short backchannel at 6 s (0.6 s)
    va[1, 360:420] = 1  # long backchannel at 7.2 s (1.2 s)
    va[0, 600:900] = 1  # interruption at 12.5 s where A stops after 0.5 s
    va[1, 625:800] = 1
    va[0, 900:1000] = 0
    events = [{"type": "interruption", "speaker": 1, "t": 2.0}, {"type": "backchannel", "speaker": 1, "t": 6.0},
              {"type": "backchannel", "speaker": 1, "t": 7.2}, {"type": "interruption", "speaker": 1, "t": 12.5}]
    va[0, 650:900] = 0  # A yields at 13.0 s
    items = em.decision_items(va, events, FPS, 250)
    frames = lambda ts: [int(np.floor((t + 0.2) * FPS + 1e-9)) - 1 for t in ts]  # noqa: E731
    assert sorted(items["int@200"][:, 1]) == frames([2.0, 6.0, 7.2, 12.5])
    assert sorted(items["int-akeeps@200"][:, 1]) == frames([2.0, 6.0, 7.2])  # 12.5 s: A stopped at once
    assert sorted(items["int-longbc@200"][:, 1]) == frames([2.0, 7.2, 12.5])  # 0.6 s backchannel dropped
    probs = {"eot": np.zeros((2, 250)), "int": np.full((2, 250), 0.5)}
    assert set(em.score_items(probs, items)) == set(em.ITEM_KEYS)


@pytest.mark.unit
def test_markdown_and_official_metric_mapping() -> None:
    dev = evaluate._official_to_metrics({"eot_threshold": 0.4, "int_threshold": 0.3, "eot_auc_200ms": 0.71,
                                         "eot_bacc_200ms": 0.66, "eot_n_200ms": [10, 20], "int_auc_0ms": 0.6})
    assert dev["metrics"]["eot_auc@200"] == {"value": 0.71, "ci": None} and dev["n"]["eot@200"] == [10, 20]
    report = {"results": {"turnbench_dev": {"vad": dev}}, "comparisons": [
        {"set": "val", "a": "init", "b": "x", "kind": "consecutive", "verdict": "improved",
         "metrics": {m: {"diff": 0.05, "ci": [0.01, 0.09], "verdict": "improved"} for m in em.METRICS}}]}
    md = em.markdown(report)
    assert "| turnbench_dev | vad | - | 0.710 |" in md and "+0.050 (+0.010..+0.090)" in md


@pytest.mark.unit
def test_checkpoint_labels() -> None:
    assert evaluate._ckpt_label("s3://b/runs/pilot/ckpt/step-0002000.pt", 2000) == "pilot/step-0002000"
    assert evaluate._ckpt_label("s3://b/runs/pilot/ckpt/latest.pt", 3500) == "pilot/latest@3500"
    assert evaluate._ckpt_label("/tmp/x/model.pt", None) == "x/model"


# ---------------------------------------------------------------------------- data helpers


@pytest.mark.unit
def test_phone_sim_is_deterministic_and_degrades() -> None:
    rng = _rng(0)
    t = np.arange(3 * 16_000) / 16_000
    wav = np.stack([0.3 * np.sin(2 * np.pi * 220 * t) * (rng.random(t.size) > 0.0),
                    0.2 * rng.standard_normal(t.size)]).astype(np.float32)
    a, b = ed.phone_sim(wav, "k1", seed=0), ed.phone_sim(wav, "k1", seed=0)
    assert a.shape == wav.shape and a.dtype == np.float32 and np.array_equal(a, b)
    assert not np.array_equal(a, ed.phone_sim(wav, "k2", seed=0))
    assert not np.allclose(a, wav, atol=1e-2) and np.abs(a).max() <= 1.0
    spec = np.abs(np.fft.rfft(ed.phone_sim(np.stack([0.2 * rng.standard_normal(t.size)] * 2).astype(np.float32),
                                           "k3")[0]))
    freqs = np.fft.rfftfreq(t.size, 1 / 16_000)
    assert spec[freqs > 5000].mean() < 0.1 * spec[(freqs > 500) & (freqs < 3000)].mean()  # narrowband


@pytest.mark.unit
def test_scorable_events_skip_redacted_audio() -> None:
    events = ({"type": "shift", "speaker": 0, "t": 4.5}, {"type": "hold", "speaker": 1, "t": 9.0},
              {"type": "shift", "speaker": 1, "t": 20.0})
    session = ed.Session("k", "src", np.zeros((2, 10), np.uint8), events, ((5.0, 8.5),))
    assert [e["t"] for e in ed.scorable_events(session)] == [20.0]


# ---------------------------------------------------------------------------- end to end


def _stub_checkpoint(path: Path, seed: int, step: int) -> None:
    cfg = TrainConfig(encoder="stub", fusion=FusionConfig(d_model=32, n_layers=2, n_heads=4, dropout=0.0), seed=11)
    torch.manual_seed(seed)
    model = TurnModel(StubEncoder(), cfg.fusion)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": dataclasses.asdict(cfg), "step": step}, path)


@pytest.mark.integration
@pytest.mark.skipif(not SAMPLE_SHARDS.is_dir(), reason="sample shard dir not available")
def test_evaluate_end_to_end_on_sample_shard(tmp_path: Path) -> None:
    keys = sorted(ed.build_index([SAMPLE_SHARDS]))
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": [], "val": keys[:2], "test": keys[2:4]}))
    ckpts = [tmp_path / "runs" / "stub" / "ckpt" / f"step-{s:07d}.pt" for s in (500, 1000)]
    for i, path in enumerate(ckpts):
        _stub_checkpoint(path, seed=i, step=500 * (i + 1))
    out = tmp_path / "report.json"
    argv = ["--checkpoints", *map(str, ckpts), "--baseline", "vad", "init", "--sets", "val", "test", "test_phone",
            "--split", str(split), "--shard-dirs", str(SAMPLE_SHARDS), "--out", str(out),
            "--cache-dir", str(tmp_path / "cache"), "--max-seconds", "90", "--bootstrap", "200",
            "--window-s", "20", "--context-s", "10", "--min-conversations", "2"]
    report = evaluate.main(argv)
    labels = ["vad", "init", "stub/step-0000500", "stub/step-0001000"]
    assert [s["label"] for s in report["systems"]] == labels
    for set_name in ("val", "test", "test_phone"):
        assert list(report["results"][set_name]) == labels
        for res in report["results"][set_name].values():
            assert res["conversations"] == 2 and res["threshold_source"] == "val"
            assert set(res["metrics"]) == set(em.METRICS) and sum(res["n"]["eot@200"]) > 0
            auc200 = res["metrics"]["eot_auc@200"]
            assert 0.0 <= auc200["value"] <= 1.0 and auc200["ci"][0] <= auc200["value"] <= auc200["ci"][1]
    kinds = {(c["kind"], c["a"], c["b"]) for c in report["comparisons"] if c["set"] == "val"}
    assert kinds == {("consecutive", "init", labels[2]), ("consecutive", labels[2], labels[3]),
                     ("vs_vad", "vad", labels[2]), ("vs_vad", "vad", labels[3])}
    assert all(c["verdict"] in ("improved", "partly improved", "worse", "mixed", "no significant change")
               for c in report["comparisons"])
    assert "## Diagnostic INT subsets" in out.with_suffix(".md").read_text()
    md = out.with_suffix(".md").read_text()
    assert all(f"| test_phone | {label} |" in md for label in labels) and "| test_phone | init | stub/" in md
    clean, phone = report["results"]["test"]["vad"], report["results"]["test_phone"]["vad"]
    assert clean["metrics"]["eot_auc@200"]["value"] != phone["metrics"]["eot_auc@200"]["value"]
    assert set(report["speed"]) == set(labels)
    again = evaluate.main(argv)  # everything cached: nothing recomputed, identical numbers
    assert again["speed"] == {} and again["results"] == report["results"]
    strict = evaluate.main([*argv[:-2], "--min-conversations", "5"])  # too few conversations: no verdicts
    assert strict["results"]["val"]["vad"]["metrics"]["eot_auc@200"]["ci"] is None
    assert {c["verdict"] for c in strict["comparisons"]} == {"no CI"}


def _fake_dev_dir(path: Path, n_conv: int = 2, seconds: float = 6.0) -> Path:
    """Parquet shard with the TurnBench column layout (48 kHz FLAC per speaker), synthetic noise only."""
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf

    rows = []
    for cid in range(n_conv):
        audio = {}
        for spk in (1, 2):
            buf = io.BytesIO()
            sf.write(buf, 0.05 * _rng(cid * 2 + spk).standard_normal(int(seconds * 48_000)), 48_000, format="FLAC")
            audio[f"speaker_{spk}_audio"] = {"bytes": buf.getvalue(), "path": None}
        rows.append({"conversation_id": str(cid + 1), **audio})
    path.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path / "dev-00000-of-00001.parquet")
    return path


@pytest.mark.unit
def test_turnbench_dev_scores_and_survives_scorer_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from turnmodel import turnbench_eval as tb

    ckpt = tmp_path / "runs" / "stub" / "ckpt" / "step-0000500.pt"
    _stub_checkpoint(ckpt, seed=0, step=500)
    argv = ["--checkpoints", str(ckpt), "--sets", "turnbench_dev", "--turnbench-dev-dir",
            str(_fake_dev_dir(tmp_path / "dev")), "--out", str(tmp_path / "r.json"),
            "--cache-dir", str(tmp_path / "cache"), "--window-s", "4.16", "--context-s", "2.08"]
    calls = []

    def broken(out_dir: Path) -> dict:
        calls.append(out_dir)
        raise RuntimeError("uv not found")

    monkeypatch.setattr(tb, "score_dev", broken)
    report = evaluate.main(argv)
    res = report["results"]["turnbench_dev"]["stub/step-0000500"]
    assert "uv not found" in res["error"] and res["metrics"] == {}
    payload = json.loads((calls[0] / "probs-eot.json").read_text())
    assert payload["frame_rate_hz"] == 12.5 and len(payload["probs"][0]["speaker_1"]["prob"]) == int(6.0 * 12.5)
    official = {"eot_threshold": 0.5, "int_threshold": 0.5, "eot_auc_200ms": 0.61, "eot_bacc_200ms": 0.58,
                "eot_n_200ms": [3, 4], "int_auc_200ms": 0.55, "int_bacc_200ms": 0.52, "int_n_200ms": [1, 2]}
    monkeypatch.setattr(tb, "score_dev", lambda out_dir: official)
    monkeypatch.setattr(evaluate, "_predict_turnbench_dev", lambda *a: pytest.fail("submission should be reused"))
    again = evaluate.main(argv)["results"]["turnbench_dev"]["stub/step-0000500"]
    assert again["metrics"]["eot_auc@200"]["value"] == 0.61 and again["n"]["int@200"] == [1, 2]


@pytest.mark.unit
def test_vad_baseline_does_not_pin_torch_to_one_thread() -> None:
    """silero_vad sets torch.set_num_threads(1) on import; models evaluated afterwards must keep their threads."""
    before = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        args = evaluate.parse_args(["--baseline", "vad", "--sets", "turnbench_dev", "--out", "x.json"])
        evaluate.Runner(args)._get(evaluate.System("vad", "vad", "vad-v1"))
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)


@pytest.mark.unit
def test_decision_items_exact_frames_late_in_long_conversation() -> None:
    """Event times far into a conversation must hit the same frame as float64 arithmetic."""
    t = 2000.44  # (t + 0.2) * 12.5 = 25008.0 exactly: float32 would land one frame early
    va = np.zeros((2, int((t + 3) * 50)), dtype=np.uint8)
    va[0, : int(round(t * 50))] = 1
    va[1, int(round((t + 0.6) * 50)) :] = 1
    items = em.decision_items(va, [{"t": t, "type": "shift", "speaker": 0}], 12.5, int((t + 3) * 12.5))
    assert items["eot@200"].tolist() == [[0, int(np.floor((t + 0.2) * 12.5 + 1e-9)) - 1, 1]]


@pytest.mark.unit
def test_read_session_relabel_uses_current_labeller(tmp_path: Path) -> None:
    import io
    import tarfile

    from turnprep.labels import LabelConfig, detect_events, va_from_segments

    va = va_from_segments([[(0.0, 8.0)], [(2.0, 2.4), (5.0, 7.5)]], 10.0, 50).astype(np.uint8)
    stale = [{"type": "shift", "speaker": 0, "t": 1.0}]
    buf = io.BytesIO()
    np.save(buf, va)
    members = {"k.ch0.flac": b"", "k.ch1.flac": b"", "k.va.npy": buf.getvalue(),
               "k.json": json.dumps({"source": "x", "events": stale, "redacted": []}).encode()}
    with tarfile.open(tmp_path / "a.tar", "w") as tar:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    index = ed.build_index([tmp_path])
    assert list(ed.read_session(index, "k", audio=False).events) == stale
    fresh = ed.read_session(index, "k", audio=False, relabel=True, max_seconds=9.0).events
    assert list(fresh) == detect_events(va.astype(bool), 50, LabelConfig(), None)
    assert [e["type"] for e in fresh] == ["backchannel", "interruption"]
