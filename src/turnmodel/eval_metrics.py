"""Scoring for checkpoint evaluation: TurnBench-v2-style decision items on whole conversations, AUC and
balanced accuracy, conversation-level bootstrap CIs, paired differences and verdicts, markdown tables.

Items come from `losses.turnbench_items` (same definitions as training validation) run on full-length
arrays. Bootstrap resamples conversations (items within a conversation are correlated), with the same
resample indices for every system on a set, so differences between systems are paired.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch

from turnmodel.data import EVENT_TYPE_IDS
from turnmodel.losses import turnbench_items
from turnprep.labels import LabelConfig, overlap_details, segments

TASKS = ("eot", "int")
OFFSETS_MS = (0, 200, 500)
BASE_ITEM_KEYS = tuple(f"{t}@{ms}" for t in TASKS for ms in OFFSETS_MS)
# Diagnostic INT subsets at +200 ms (TurnBench failure modes of the old labels; "<task>-<subset>@<ms>"):
#   int-akeeps: positives only where the interrupted speaker keeps talking > A_KEEPS_S after the onset
#               (all backchannel negatives kept); int-longbc: negatives only backchannels longer than LONG_BC_S
#               (all interruption positives kept). Scored with the int threshold.
A_KEEPS_S, LONG_BC_S = 1.5, 1.0
DIAG_ITEM_KEYS = ("int-akeeps@200", "int-longbc@200")
ITEM_KEYS = BASE_ITEM_KEYS + DIAG_ITEM_KEYS
METRICS = tuple(f"{k.split('@')[0]}_{m}@{k.split('@')[1]}" for k in ITEM_KEYS for m in ("auc", "bacc"))
PRIMARY = ("eot_auc@200", "int_auc@200")
THRESHOLD_OFFSET_MS = 200
ConvScores = dict[str, tuple[np.ndarray, np.ndarray]]  # item key -> (scores, labels)


# ---------------------------------------------------------------------------- items


def decision_items(va: np.ndarray, events: Sequence[dict], fps: float, n_frames: int) -> dict[str, np.ndarray]:
    """{item key: int64 [n, 3] (speaker, frame, label)} for one whole conversation."""
    rows = [(e["t"], EVENT_TYPE_IDS[e["type"]], int(e["speaker"])) for e in events if e["type"] in EVENT_TYPE_IDS]
    # float64: whole-conversation times reach thousands of seconds, where float32 moves (t + d) * fps across
    # a frame boundary for ~3% of items (the official scorer works in float64).
    ev = np.array(rows, dtype=np.float64).reshape(1, -1, 3) if rows else np.full((1, 1, 3), -1.0, np.float64)
    batch = {"va": torch.from_numpy(np.ascontiguousarray(va[None])), "va_len": torch.tensor([va.shape[1]]),
             "events": torch.from_numpy(ev)}
    out = {}
    for key in BASE_ITEM_KEYS:
        task, ms = key.split("@")
        items = turnbench_items(batch, fps, task, int(ms) / 1000, n_frames)
        out[key] = np.array([(s, f, lab) for _, s, f, lab in items], dtype=np.int64).reshape(-1, 3)
    keep = _diagnostic_keep(va, ev[0])
    for key in DIAG_ITEM_KEYS:
        subset, ms = key.split("@")
        sub = {**batch, "events": torch.from_numpy(ev[:, keep[subset.split("-")[1]]])}
        items = turnbench_items(sub, fps, "int", int(ms) / 1000, n_frames)
        out[key] = np.array([(s, f, lab) for _, s, f, lab in items], dtype=np.int64).reshape(-1, 3)
    return out


def _diagnostic_keep(va: np.ndarray, ev: np.ndarray) -> dict[str, np.ndarray]:
    """Row masks over events [E, 3] for the diagnostic INT subsets (see DIAG_ITEM_KEYS)."""
    va_b, cfg = np.asarray(va).astype(bool), LabelConfig()
    segs = [segments(va_b[0]), segments(va_b[1])]
    keep = {"akeeps": np.zeros(len(ev), dtype=bool), "longbc": np.zeros(len(ev), dtype=bool)}
    for i, (t, type_id, spk) in enumerate(ev):
        if int(type_id) not in (EVENT_TYPE_IDS["backchannel"], EVENT_TYPE_IDS["interruption"]):
            continue
        d = overlap_details(va_b, 50, int(round(t * 50)), int(spk), cfg, segs)
        if int(type_id) == EVENT_TYPE_IDS["interruption"]:
            keep["akeeps"][i], keep["longbc"][i] = d["a_keeps_s"] > A_KEEPS_S, True
        else:
            keep["akeeps"][i], keep["longbc"][i] = True, d["burst_s"] > LONG_BC_S
    return keep


def score_items(probs: dict[str, np.ndarray], items: dict[str, np.ndarray]) -> ConvScores:
    """Read each item's probability from {"eot": [2, T], "int": [2, T]}."""
    out = {}
    for key, arr in items.items():
        p = probs[key.split("@")[0].split("-")[0]]
        out[key] = (p[arr[:, 0], arr[:, 1]].astype(np.float64), arr[:, 2].astype(np.int64))
    return out


# ---------------------------------------------------------------------------- metrics


def fast_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC AUC (Mann-Whitney, ties get half credit), vectorised; NaN if a class is missing."""
    labels = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    _, inv, counts = np.unique(np.asarray(scores)[order], return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    ranks = ((ends - counts + 1 + ends) / 2.0)[inv]  # mean 1-based rank of each tie group
    return float((ranks[labels[order]].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def balanced_accuracy(scores: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    labels = np.asarray(labels).astype(bool)
    if labels.all() or not labels.any():
        return float("nan")
    pred = np.asarray(scores) >= threshold
    return float(0.5 * (pred[labels].mean() + (~pred[~labels]).mean()))


def best_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Threshold (predict positive when score >= it) with the best balanced accuracy; 0.5 if undefined."""
    labels = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    s, lab = np.asarray(scores)[order], labels[order]
    last = np.r_[s[1:] != s[:-1], True]  # last index of each tie group (descending)
    tp, fp = np.cumsum(lab)[last], np.cumsum(~lab)[last]
    bacc = 0.5 * (tp / n_pos + (n_neg - fp) / n_neg)
    return float(s[last][int(np.argmax(bacc))])


def pooled(per_conv: Sequence[ConvScores], idx: np.ndarray, key: str) -> tuple[np.ndarray, np.ndarray]:
    parts = [per_conv[i][key] for i in idx]
    if not parts:
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def metric_vector(per_conv: Sequence[ConvScores], idx: np.ndarray, thresholds: dict[str, float]) -> np.ndarray:
    """Values of METRICS on the conversations `idx` (with repeats), pooled over items."""
    values = {}
    for key in ITEM_KEYS:
        name, ms = key.split("@")
        s, lab = pooled(per_conv, idx, key)
        values[f"{name}_auc@{ms}"] = fast_auc(s, lab)
        values[f"{name}_bacc@{ms}"] = balanced_accuracy(s, lab, thresholds[name.split("-")[0]])
    return np.array([values[m] for m in METRICS])


def bootstrap_indices(n_conv: int, reps: int, seed: int) -> np.ndarray:
    """[reps, n_conv] conversation indices drawn with replacement (seeded, shared across systems)."""
    return np.random.default_rng(seed).integers(0, n_conv, size=(reps, n_conv))


def pick_thresholds(per_conv: Sequence[ConvScores]) -> dict[str, float]:
    idx = np.arange(len(per_conv))
    return {t: best_threshold(*pooled(per_conv, idx, f"{t}@{THRESHOLD_OFFSET_MS}")) for t in TASKS}


def _ci(values: np.ndarray) -> list[float] | None:
    finite = values[np.isfinite(values)]
    if finite.size < 2:
        return None
    return [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))]


def summarize(per_conv: Sequence[ConvScores], thresholds: dict[str, float],
              boot_idx: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    """(metrics {name: {"value", "ci"}}, point vector, bootstrap matrix [reps, len(METRICS)])."""
    point = metric_vector(per_conv, np.arange(len(per_conv)), thresholds)
    reps = np.stack([metric_vector(per_conv, row, thresholds) for row in boot_idx]) if len(boot_idx) else \
        np.zeros((0, len(METRICS)))
    metrics = {m: {"value": _num(point[i]), "ci": _ci(reps[:, i]) if len(reps) else None}
               for i, m in enumerate(METRICS)}
    return metrics, point, reps


def item_counts(per_conv: Sequence[ConvScores]) -> dict[str, list[int]]:
    """{item key: [n_positive, n_negative]}."""
    out = {}
    for key in ITEM_KEYS:
        _, lab = pooled(per_conv, np.arange(len(per_conv)), key)
        out[key] = [int(lab.sum()), int((lab == 0).sum())]
    return out


def _num(x: float) -> float | None:
    return None if x is None or not math.isfinite(x) else float(x)


# ---------------------------------------------------------------------------- comparisons


def verdict(ci: Sequence[float] | None) -> str:
    """Significant when the paired bootstrap CI of (b - a) excludes 0."""
    if ci is None:
        return "no CI"
    if ci[0] > 0:
        return "improved"
    if ci[1] < 0:
        return "worse"
    return "no significant change"


def combine(verdicts: Sequence[str]) -> str:
    """Overall verdict on the primary metrics. "improved" needs every primary to improve (two 95% tests with
    an either-one rule would call a no-change stage "improved" ~10% of the time); one up and the rest flat
    is "partly improved", which does not pass the stage gate on its own."""
    if all(v == "no CI" for v in verdicts):
        return "no CI"
    up, down = "improved" in verdicts, "worse" in verdicts
    if up and down:
        return "mixed"
    if down:
        return "worse"
    if up:
        return "improved" if all(v == "improved" for v in verdicts) else "partly improved"
    return "no significant change"


def paired(point_a: np.ndarray, reps_a: np.ndarray, point_b: np.ndarray, reps_b: np.ndarray) -> dict:
    """Per metric {"diff": b - a, "ci", "verdict"} and an overall verdict on the PRIMARY metrics."""
    per_metric = {}
    for i, m in enumerate(METRICS):
        ci = _ci(reps_b[:, i] - reps_a[:, i]) if len(reps_a) and len(reps_b) else None
        per_metric[m] = {"diff": _num(point_b[i] - point_a[i]), "ci": ci, "verdict": verdict(ci)}
    return {"metrics": per_metric, "verdict": combine([per_metric[m]["verdict"] for m in PRIMARY])}


# ---------------------------------------------------------------------------- markdown

_TABLE_METRICS = ("eot_auc@0", "eot_auc@200", "eot_auc@500", "eot_bacc@200",
                  "int_auc@0", "int_auc@200", "int_auc@500", "int_bacc@200")


def _cell(entry: dict | None) -> str:
    if not entry or entry.get("value") is None:
        return "-"
    ci = entry.get("ci")
    return f"{entry['value']:.3f}" + (f" ({ci[0]:.3f}-{ci[1]:.3f})" if ci else "")


def markdown(report: dict) -> str:
    note = ("Values: point estimate (95% conversation-bootstrap CI). bAcc threshold: best balanced accuracy at "
            "+200 ms on val per system (`threshold_source`); turnbench_dev uses the official scorer (no CI).")
    lines = ["# Checkpoint evaluation", "", note, "",
             "| set | system | " + " | ".join(_TABLE_METRICS) + " | n eot@200 (+/-) | n int@200 (+/-) |",
             "|" + "---|" * (len(_TABLE_METRICS) + 4)]
    for set_name, by_system in report["results"].items():
        for label, res in by_system.items():
            n = res.get("n") or {}
            counts = [("/".join(map(str, n[k])) if k in n else "-") for k in ("eot@200", "int@200")]
            cells = [_cell(res["metrics"].get(m)) for m in _TABLE_METRICS]
            lines.append(f"| {set_name} | {label} | " + " | ".join(cells + counts) + " |")
    diag = [f"{k.split('@')[0]}_auc@{k.split('@')[1]}" for k in DIAG_ITEM_KEYS]
    lines += ["", f"## Diagnostic INT subsets (held-out; akeeps: interrupted speaker talks > {A_KEEPS_S} s on, "
              f"all backchannels; longbc: backchannels > {LONG_BC_S} s, all interruptions)", "",
              "| set | system | " + " | ".join(diag) + " | " + " | ".join(f"n {k} (+/-)" for k in DIAG_ITEM_KEYS) + " |",
              "|" + "---|" * (2 * len(diag) + 2)]
    for set_name, by_system in report["results"].items():
        for label, res in by_system.items():
            n = res.get("n") or {}
            if not any(k in n for k in DIAG_ITEM_KEYS):
                continue
            counts = [("/".join(map(str, n[k])) if k in n else "-") for k in DIAG_ITEM_KEYS]
            cells = [_cell(res["metrics"].get(m)) for m in diag]
            lines.append(f"| {set_name} | {label} | " + " | ".join(cells + counts) + " |")
    lines += ["", "## Verdicts (primary: " + ", ".join(PRIMARY) + "; paired bootstrap CI of b - a)", "",
              "| set | a | b | kind | " + " | ".join(f"d {m}" for m in PRIMARY) + " | verdict |",
              "|" + "---|" * (len(PRIMARY) + 5)]
    for c in report["comparisons"]:
        diffs = []
        for m in PRIMARY:
            e = c["metrics"][m]
            d = "-" if e["diff"] is None else f"{e['diff']:+.3f}"
            diffs.append(d + (f" ({e['ci'][0]:+.3f}..{e['ci'][1]:+.3f})" if e["ci"] else ""))
        lines.append(f"| {c['set']} | {c['a']} | {c['b']} | {c['kind']} | " + " | ".join(diffs) + f" | {c['verdict']} |")
    return "\n".join(lines) + "\n"
