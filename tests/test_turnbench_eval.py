import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from turnmodel.turnbench_eval import (
    DEFAULT_TURNBENCH_DIR,
    ConversationPrediction,
    Conversation,
    Prediction,
    check_submission,
    fit_to_grid,
    official_durations,
    parse_scores,
    predict_split,
    write_submission,
)
from turnmodel.turnbench_vad_baseline import eot_scores, int_scores, time_since_voiced, to_frame_grid

FPS = 50.0
DURATIONS = {"7": 3.333, "12": 2.019}  # floor(d * 50) = 166, 100


def constant_prediction(duration_s: float, fps: float, n_frames: int | None = None, value: float = 0.25) -> Prediction:
    n = n_frames if n_frames is not None else math.floor(duration_s * fps)
    return Prediction(
        fps=fps,
        eot={1: np.full(n, value), 2: np.full(n, 1 - value)},
        int={1: np.full(n, value / 2), 2: np.full(n, value * 2)},
    )


def fake_predictions(fps: float = FPS, extra_frames: int = 0) -> list[ConversationPrediction]:
    return [
        ConversationPrediction(cid, d, constant_prediction(d, fps, math.floor(d * fps) + extra_frames))
        for cid, d in DURATIONS.items()
    ]


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.unit
@pytest.mark.parametrize("extra_frames", [0, 3, -4])
def test_write_submission_schema_and_frame_counts(tmp_path: Path, extra_frames: int) -> None:
    paths = write_submission(fake_predictions(extra_frames=extra_frames), tmp_path, "dev")
    assert {p.name for p in paths.values()} == {"probs-eot.json", "probs-int.json"}
    for task, path in paths.items():
        payload = read(path)
        assert set(payload) == {"schema_version", "task", "frame_rate_hz", "probs"}
        assert payload["schema_version"] == 1 and payload["task"] == task and payload["frame_rate_hz"] == FPS
        assert [entry["conversation_id"] for entry in payload["probs"]] == ["7", "12"]  # numeric order
        for entry in payload["probs"]:
            assert set(entry) == {"conversation_id", "speaker_1", "speaker_2"}
            for speaker in ("speaker_1", "speaker_2"):
                assert set(entry[speaker]) == {"prob"}
                assert len(entry[speaker]["prob"]) == math.floor(DURATIONS[entry["conversation_id"]] * FPS)


@pytest.mark.unit
def test_write_submission_speaker_order_and_values(tmp_path: Path) -> None:
    payload = read(write_submission(fake_predictions(), tmp_path, "dev")["eot"])
    entry = payload["probs"][0]
    assert set(entry["speaker_1"]["prob"]) == {0.25}
    assert set(entry["speaker_2"]["prob"]) == {0.75}


@pytest.mark.unit
def test_write_submission_test_split_names(tmp_path: Path) -> None:
    paths = write_submission(fake_predictions(), tmp_path, "test")
    assert {p.name for p in paths.values()} == {"probs-test-eot.json", "probs-test-int.json"}


@pytest.mark.unit
def test_write_submission_rejects_mixed_fps_and_duplicates(tmp_path: Path) -> None:
    mixed = fake_predictions()[:1] + fake_predictions(fps=25.0)[1:]
    with pytest.raises(ValueError, match="fps"):
        write_submission(mixed, tmp_path, "dev")
    with pytest.raises(ValueError, match="duplicate"):
        write_submission(fake_predictions() + fake_predictions()[:1], tmp_path, "dev")
    with pytest.raises(ValueError, match="split"):
        write_submission(fake_predictions(), tmp_path, "train")


@pytest.mark.unit
def test_fit_to_grid_clips_rounds_and_pads_causally() -> None:
    fitted = fit_to_grid(np.array([-0.5, 0.123456, np.nan, 1.7]), 6, "t")
    assert fitted.tolist() == [0.0, 0.1235, 0.0, 1.0, 1.0, 1.0]
    assert fit_to_grid(np.arange(10) / 10, 3, "t").tolist() == [0.0, 0.1, 0.2]


@pytest.mark.unit
def test_predict_split_passes_both_channels_in_speaker_order() -> None:
    seen: list[tuple[float, float, int]] = []

    def predictor(ch1: np.ndarray, ch2: np.ndarray, sr: int) -> Prediction:
        seen.append((float(ch1[0]), float(ch2[0]), sr))
        return constant_prediction(len(ch1) / sr, FPS)

    conv = Conversation("5", np.ones(16_000, np.float32), np.zeros(16_000, np.float32), 1.0)
    (result,) = predict_split(predictor, [conv])
    assert seen == [(1.0, 0.0, 16_000)]
    assert result.conversation_id == "5" and result.duration_s == 1.0


@pytest.mark.unit
def test_parse_scores_flattens_official_results() -> None:
    payload = {
        "thresholds": {"eot": 0.3, "int": 0.4},
        "results": [{"task": "eot", "offset_s": 0.2, "n_positive": 3, "n_negative": 4, "auc": 0.7, "balanced_accuracy": 0.6}],
    }
    metrics = parse_scores(payload)
    assert metrics["eot_auc_200ms"] == 0.7 and metrics["eot_bacc_200ms"] == 0.6
    assert metrics["eot_n_200ms"] == (3, 4) and metrics["int_threshold"] == 0.4


@pytest.mark.unit
def test_to_frame_grid_is_causal() -> None:
    # VAD windows are 32 ms; 50 Hz frame i ends at (i + 1) * 20 ms.
    windows = np.arange(10, dtype=np.float64)
    grid = to_frame_grid(windows, 8)
    ends_s = (np.arange(8) + 1) * 0.02
    for value, end in zip(grid, ends_s):
        if end < 0.032:
            assert value == 0.0
        else:
            assert (value + 1) * 0.032 <= end + 1e-9  # the window used ended by the frame end


@pytest.mark.unit
def test_time_since_voiced() -> None:
    voiced = np.array([False, True, True, False, False])
    assert np.allclose(time_since_voiced(voiced, fps=10), [10.0, 0.0, 0.0, 0.1, 0.2])


@pytest.mark.unit
def test_eot_rises_with_own_silence_and_int_with_overlap() -> None:
    own = np.r_[np.full(50, 0.9), np.full(50, 0.02)]
    other = np.full(100, 0.02)
    eot = eot_scores(own, other)
    assert eot[:50].max() < 0.2 and eot[60] < eot[80] < eot[99]
    listener = np.r_[np.zeros(20), np.full(80, 0.9)]
    talker = np.full(100, 0.9)
    intr = int_scores(listener, talker)
    assert intr[:20].max() == 0.0 and intr[25] < intr[40] < intr[99]
    assert int_scores(listener, np.zeros(100)).max() == 0.0  # no overlap, no interruption


def turnbench_dir() -> Path | None:
    path = Path(os.environ.get("TURNBENCH_DIR") or DEFAULT_TURNBENCH_DIR)
    ok = (path / "turnbench" / "v2" / "check.py").exists() and shutil.which("uv") is not None
    return path if ok else None


def constant_submission(split: str, out_dir: Path, root: Path, fps: float = 2.0) -> None:
    predictions = [ConversationPrediction(cid, d, constant_prediction(d, fps)) for cid, d in official_durations(split, root).items()]
    write_submission(predictions, out_dir, split)


@pytest.mark.integration
@pytest.mark.skipif(turnbench_dir() is None, reason="needs a turnbench checkout ($TURNBENCH_DIR) and uv")
def test_official_check_accepts_written_submission(tmp_path: Path) -> None:
    root = turnbench_dir()
    assert root is not None
    constant_submission("dev", tmp_path, root)
    ok, output = check_submission(tmp_path, root)
    assert not ok and "probs-test-eot.json" in output  # the checker requires test files too
    constant_submission("test", tmp_path, root)
    ok, output = check_submission(tmp_path, root)
    assert ok, output
