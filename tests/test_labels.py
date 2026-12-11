import numpy as np
import pytest

from turnprep.labels import (
    LabelConfig,
    detect_events,
    overlap_details,
    segments,
    va_from_segments,
)

HZ = 50
CFG = LabelConfig()


def va(duration_s: float, ch0: list[tuple[float, float]], ch1: list[tuple[float, float]]) -> np.ndarray:
    return va_from_segments([ch0, ch1], duration_s, HZ)


def kinds(events: list[dict]) -> list[tuple[str, int]]:
    return [(e["type"], e["speaker"]) for e in events]


@pytest.mark.unit
def test_segments_roundtrip() -> None:
    row = va(3.0, [(0.5, 1.0), (2.0, 2.5)], [])[0]
    assert segments(row) == [(25, 50), (100, 125)]


@pytest.mark.unit
def test_hold_when_same_speaker_resumes() -> None:
    events = detect_events(va(6.0, [(0.0, 2.0), (2.6, 4.0)], []), HZ, CFG)
    assert kinds(events) == [("hold", 0)]
    assert events[0]["t"] == pytest.approx(2.0)


@pytest.mark.unit
def test_shift_when_other_speaker_takes_floor() -> None:
    events = detect_events(va(6.0, [(0.0, 2.0)], [(2.4, 4.5)]), HZ, CFG)
    assert kinds(events) == [("shift", 0)]


@pytest.mark.unit
def test_short_reply_in_pause_then_resume_is_hold() -> None:
    # A pauses, B says "mm" (0.3 s), A carries on: a hold, not a shift.
    events = detect_events(va(6.0, [(0.0, 2.0), (3.0, 5.0)], [(2.3, 2.6)]), HZ, CFG)
    assert kinds(events) == [("hold", 0)]


@pytest.mark.unit
def test_pause_shorter_than_min_is_ignored() -> None:
    assert detect_events(va(4.0, [(0.0, 1.0), (1.1, 3.0)], []), HZ, CFG) == []


@pytest.mark.unit
def test_backchannel_overlap() -> None:
    events = detect_events(va(6.0, [(0.0, 5.0)], [(2.0, 2.4)]), HZ, CFG)
    assert kinds(events) == [("backchannel", 1)]


@pytest.mark.unit
def test_interruption_overlap() -> None:
    # B starts while A talks, A stops 0.6 s later, B keeps going.
    events = detect_events(va(6.0, [(0.0, 2.6)], [(2.0, 5.0)]), HZ, CFG)
    assert ("interruption", 1) in kinds(events)


@pytest.mark.unit
def test_onset_without_established_floor_is_not_an_overlap_event() -> None:
    # A has only spoken 0.1 s when B starts: a simultaneous start, no floor to interrupt.
    events = detect_events(va(6.0, [(1.0, 1.3)], [(1.1, 4.0)]), HZ, CFG)
    assert all(e["type"] not in ("backchannel", "interruption") for e in events)


@pytest.mark.unit
def test_events_inside_redacted_span_are_dropped() -> None:
    v = va(6.0, [(0.0, 2.0), (2.6, 4.0)], [])
    assert detect_events(v, HZ, CFG, redacted=[(1.5, 3.0)]) == []


@pytest.mark.unit
def test_shift_made_of_short_bursts() -> None:
    # B answers in short bursts ("yes... I think... so"): still a shift.
    events = detect_events(va(8.0, [(0.0, 2.0)], [(2.4, 2.9), (3.0, 3.5), (3.6, 4.2)]), HZ, CFG)
    assert kinds(events) == [("shift", 0)]


@pytest.mark.unit
def test_interruption_when_interrupted_speaker_keeps_talking() -> None:
    # B barges in for 3 s; A talks over B for another 2.5 s before stopping. Still an interruption.
    events = detect_events(va(9.0, [(0.0, 4.5)], [(2.0, 5.0)]), HZ, CFG)
    assert ("interruption", 1) in kinds(events)


@pytest.mark.unit
def test_interruption_early_in_turn() -> None:
    # A has spoken only 0.3 s when B takes over: an interruption (no 0.5 s floor needed any more).
    events = detect_events(va(6.0, [(1.0, 1.6)], [(1.3, 4.0)]), HZ, CFG)
    assert ("interruption", 1) in kinds(events)


@pytest.mark.unit
def test_long_backchannel_up_to_two_seconds() -> None:
    # B: 1.6 s of "yeah, right, exactly" over A, A keeps talking and B does not take the turn.
    events = detect_events(va(8.0, [(0.0, 7.0)], [(2.0, 2.7), (2.85, 3.6)]), HZ, CFG)
    assert kinds(events) == [("backchannel", 1)]


@pytest.mark.unit
def test_short_burst_then_turn_is_not_an_interruption() -> None:
    # B: short "but" over A, A finishes, B then takes the turn after a pause. Ambiguous: unlabelled overlap.
    events = detect_events(va(9.0, [(0.0, 3.0)], [(2.0, 2.3), (3.4, 7.0)]), HZ, CFG)
    assert all(e["type"] not in ("backchannel", "interruption") for e in events)


@pytest.mark.unit
def test_backchannel_followed_by_b_taking_floor_is_not_a_backchannel() -> None:
    # B "mm" over A, then B speaks 1.5 s while A is still talking: B is taking the floor, not backchannelling.
    events = detect_events(va(9.0, [(0.0, 6.0)], [(2.0, 2.4), (3.0, 4.5)]), HZ, CFG)
    assert not [e for e in events if e["t"] == pytest.approx(2.0)]


@pytest.mark.unit
def test_long_overlap_that_a_talks_through_is_interruption() -> None:
    # B speaks 2.5 s over A, A never stops: a (failed) interruption, too long for a backchannel.
    events = detect_events(va(9.0, [(0.0, 8.0)], [(2.0, 4.5)]), HZ, CFG)
    assert kinds(events) == [("interruption", 1)]


@pytest.mark.unit
def test_bridged_gap_is_not_a_new_onset() -> None:
    # B's speech has a 0.1 s VAD gap inside A's turn: one burst, one event.
    events = detect_events(va(9.0, [(0.0, 8.0)], [(2.0, 3.0), (3.1, 4.5)]), HZ, CFG)
    assert [e for e in events if e["type"] in ("backchannel", "interruption")] == \
        [{"type": "interruption", "speaker": 1, "t": 2.0}]


@pytest.mark.unit
def test_overlap_details() -> None:
    v = va(9.0, [(0.0, 4.5)], [(2.0, 3.0), (3.1, 5.0)])
    d = overlap_details(v, HZ, 100, 1, CFG)
    assert d["burst_s"] == pytest.approx(3.0)
    assert d["burst_speech_s"] == pytest.approx(1.9)
    assert d["a_keeps_s"] == pytest.approx(2.5)
