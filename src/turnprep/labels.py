"""Derive turn-taking events from two-channel voice activity (VA).

Input is a boolean VA matrix of shape (2, T) at `hz` frames per second, one row per speaker.
Events follow the TurnBench definitions so training targets match the benchmark:

  At a pause (mutual silence after speaker A stops, at least `min_pause_s`):
    hold  -> A keeps the floor (A resumes, or B only makes a short sound before A resumes)
    shift -> B takes the floor
  At an overlap onset (B starts a burst while A is mid-turn: A vocal, for at least `min_floor_s`):
    B's burst = B's speech from the onset, bridging B gaps shorter than `burst_gap_s`.
    interruption -> B's speech is sustained: at least `int_min_s` of B speech in the first `int_window_s`
                    of the burst, and either the burst outlasts A (A silent for `bc_resume_s` after it) or
                    it is longer than any backchannel (`bc_overlap_max_s`). A need NOT yield: barge-ins
                    that A talks through are interruptions too (as in TurnBench).
    backchannel  -> burst of at most `bc_overlap_max_s`, A keeps talking past its end (vocal within
                    `bc_resume_s`), and B does not take the floor right after it (less than `take_min_s`
                    of B speech in the following `take_window_s`).
    Everything else (e.g. a short burst followed by B taking the turn, or a short burst that A stops at)
    is ambiguous and left unlabelled.
Anything that fits neither rule is left unlabelled (the model still sees it through VA targets).
"""
from dataclasses import dataclass

import numpy as np

Segment = tuple[int, int]  # [start, end) in frames


@dataclass(frozen=True)
class LabelConfig:
    min_pause_s: float = 0.2  # TurnBench reads end-of-turn 200 ms into silence
    bc_max_s: float = 1.0  # pauses: longest sound in a pause that still counts as a response ("mm")
    resume_s: float = 1.0  # pauses: A must resume within this after a short B sound to stay a hold
    take_window_s: float = 2.0  # window used to decide who holds the floor (pauses and after a backchannel)
    take_min_s: float = 0.6  # B must speak this much in the window (and more than A) to count as a shift
    # overlaps
    min_floor_s: float = 0.2  # A must have been vocal this long at B's onset (not a simultaneous start)
    burst_gap_s: float = 0.3  # B gaps shorter than this stay inside one burst (Silero splits words)
    int_window_s: float = 2.0  # window from B's onset in which sustained speech is measured
    int_min_s: float = 1.0  # B speech in the window that makes a burst sustained (an interruption)
    bc_overlap_max_s: float = 2.0  # longest overlapping burst that can still be a backchannel
    bc_resume_s: float = 0.5  # A counts as talking past B's burst if vocal within this after its end


def va_from_segments(chans: list[list[tuple[float, float]]], duration_s: float, hz: int) -> np.ndarray:
    n = int(round(duration_s * hz))
    out = np.zeros((len(chans), n), dtype=bool)
    for c, segs in enumerate(chans):
        for s, e in segs:
            out[c, int(round(s * hz)):int(round(e * hz))] = True
    return out


def segments(row: np.ndarray) -> list[Segment]:
    padded = np.concatenate([[False], row.astype(bool), [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return [(int(s), int(e)) for s, e in zip(edges[::2], edges[1::2])]


def _seg_at(segs: list[Segment], t: int) -> Segment | None:
    for s, e in segs:
        if s <= t < e:
            return (s, e)
    return None


def _next_onset(segs: list[Segment], t: int) -> Segment | None:
    return next(((s, e) for s, e in segs if s >= t), None)


def _pause_events(va: np.ndarray, segs: list[list[Segment]], hz: int, cfg: LabelConfig) -> list[dict]:
    events = []
    for a in (0, 1):
        b = 1 - a
        for start, end in segs[a]:
            if end >= va.shape[1] or va[b, end - 1]:
                continue  # speech overlapped at A's offset: not a clean pause
            if _is_response_sound(segs[b], start, end, hz, cfg):
                continue  # A's short "mm" in B's pause is not a turn of its own
            na, nb = _next_onset(segs[a], end), _next_onset(segs[b], end)
            first = min((x[0] for x in (na, nb) if x), default=None)
            if first is None or first - end < cfg.min_pause_s * hz:
                continue
            label = _classify_pause(va, a, na, nb, hz, cfg)
            if label:
                events.append({"type": label, "speaker": a, "t": end / hz, "gap_s": (first - end) / hz})
    return events


def _is_response_sound(other: list[Segment], start: int, end: int, hz: int, cfg: LabelConfig) -> bool:
    if end - start >= cfg.bc_max_s * hz:
        return False
    prev_end = max((e for _, e in other if e <= start), default=None)
    return prev_end is not None and start - prev_end <= cfg.resume_s * hz


def _classify_pause(
    va: np.ndarray, a: int, na: Segment | None, nb: Segment | None, hz: int, cfg: LabelConfig
) -> str | None:
    if na and (not nb or na[0] <= nb[0]):
        return "hold"
    if not nb:
        return None
    window = slice(nb[0], nb[0] + int(cfg.take_window_s * hz))
    b_speech, a_speech = int(va[1 - a, window].sum()), int(va[a, window].sum())
    if b_speech >= cfg.take_min_s * hz and b_speech > a_speech:
        return "shift"  # B's turn may be several short bursts; what counts is who holds the floor
    if nb[1] - nb[0] < cfg.bc_max_s * hz and na and na[0] - nb[1] <= cfg.resume_s * hz:
        return "hold"  # B made a short sound in the pause, A carried on
    return None


def _burst_end(segs: list[Segment], i: int, gap: int) -> int:
    """End frame of the burst starting at segment i: following segments closer than `gap` are bridged."""
    end = segs[i][1]
    for s, e in segs[i + 1:]:
        if s - end >= gap:
            break
        end = max(end, e)
    return end


def overlap_details(va: np.ndarray, hz: int, onset: int, b: int, cfg: LabelConfig,
                    segs: list[list[Segment]] | None = None) -> dict:
    """Burst length (s), B speech in the first int_window_s (s), and how long A stays vocal after B's
    onset (s, A gaps shorter than burst_gap_s bridged) for a B onset at frame `onset`.
    `segs`: precomputed [segments(va[0]), segments(va[1])] when calling this for many onsets."""
    gap = int(round(cfg.burst_gap_s * hz))
    segs = segs or [segments(va[0]), segments(va[1])]
    segs_b, segs_a = segs[b], segs[1 - b]
    i = next((k for k, (s, e) in enumerate(segs_b) if s <= onset < e), None)
    end = _burst_end(segs_b, i, gap) if i is not None else onset
    win = min(end, onset + int(round(cfg.int_window_s * hz)))
    k = next((k for k, (s, e) in enumerate(segs_a) if s <= onset < e), None)
    a_end = _burst_end(segs_a, k, gap) if k is not None else onset
    return {"burst_s": (end - onset) / hz, "burst_speech_s": float(va[b, onset:win].sum()) / hz,
            "a_keeps_s": (a_end - onset) / hz}


def _classify_overlap(va: np.ndarray, b: int, onset: int, end: int, hz: int, cfg: LabelConfig) -> str | None:
    a, n = 1 - b, va.shape[1]
    speech = int(va[b, onset:min(end, onset + int(round(cfg.int_window_s * hz)))].sum())
    a_continues = bool(va[a, end:min(end + int(round(cfg.bc_resume_s * hz)), n)].any())
    short = end - onset <= cfg.bc_overlap_max_s * hz
    if speech >= cfg.int_min_s * hz and (not a_continues or not short):
        return "interruption"
    if short and a_continues and end < n:
        window = slice(end, end + int(cfg.take_window_s * hz))
        if va[b, window].sum() < cfg.take_min_s * hz:
            return "backchannel"
    return None


def _overlap_events(va: np.ndarray, segs: list[list[Segment]], hz: int, cfg: LabelConfig) -> list[dict]:
    events = []
    gap = int(round(cfg.burst_gap_s * hz))
    for b in (0, 1):
        a = 1 - b
        prev_end = None
        for i, (onset, _) in enumerate(segs[b]):
            continues = prev_end is not None and onset - prev_end < gap
            prev_end = segs[b][i][1]
            if continues:
                continue  # inside B's own burst: not a new onset
            floor = _seg_at(segs[a], onset)
            if floor is None or onset - floor[0] < cfg.min_floor_s * hz:
                continue
            if _is_response_sound(segs[b], floor[0], floor[1], hz, cfg):
                continue  # A's "mm" in B's pause, B carrying on: B holds the floor, not an interruption
            label = _classify_overlap(va, b, onset, _burst_end(segs[b], i, gap), hz, cfg)
            if label:
                events.append({"type": label, "speaker": b, "t": onset / hz})
    return events


def detect_events(
    va: np.ndarray, hz: int, cfg: LabelConfig, redacted: list[tuple[float, float]] | None = None
) -> list[dict]:
    segs = [segments(va[0]), segments(va[1])]
    events = _pause_events(va, segs, hz, cfg) + _overlap_events(va, segs, hz, cfg)
    spans = redacted or []
    margin = 2.0  # seconds of context around a muted span that we don't trust
    kept = [e for e in events if not any(s - margin <= e["t"] <= en + margin for s, en in spans)]
    return sorted(kept, key=lambda e: e["t"])
