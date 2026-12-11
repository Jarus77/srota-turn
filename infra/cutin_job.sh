#!/bin/bash
# Plain-language turn-taking numbers on the held-out test set, from the saved evaluation predictions (no model run):
# at every TurnBench-style end-of-turn decision point (+200 ms after a speaker stops, nobody talking), how often
# Srota-Turn would cut in on a mid-turn pause vs silence timers, and how many real turn ends it answers at 200 ms.
# Args: bucket. Writes s3 runs/cutin/<stamp>/cutin.json.
set -euo pipefail
BUCKET=$1
DATA=/scratch/data; mkdir -p $DATA /scratch/preds
for src in oto-task-20h oto-task-v2; do
  aws s3 sync "s3://$BUCKET/prepared/$src/" "$DATA/$src/" --only-show-errors --exclude "*" --include "*.tar"
done
aws s3 cp "s3://$BUCKET/prepared/split-v2.json" "$DATA/split.json" --only-show-errors
aws s3 sync "s3://$BUCKET/runs/eval/cache/preds/c64f7c9e1937/test-634e653368/" /scratch/preds/ --only-show-errors
/opt/turn/.venv/bin/python - <<'PY'
import json, numpy as np
from pathlib import Path
import turnmodel.eval_data as ed
from turnmodel.data import EVENT_TYPE_IDS

THR = 0.306
split = json.load(open("/scratch/data/split.json"))
keys = split["test"]
index = ed.build_index(["/scratch/data/oto-task-20h", "/scratch/data/oto-task-v2"])
holds, shifts = [], []          # (p at +200 ms, gap s until anyone speaks again)
for key in keys:
    z = np.load(f"/scratch/preds/{key}.npz")
    fps, eot = float(z["fps"]), z["eot"]
    s = ed.read_session(index, key, audio=False, relabel=True)
    va = s.va.astype(bool); either = va[0] | va[1]; n = va.shape[1]
    for e in ed.scorable_events(s):
        tid = EVENT_TYPE_IDS.get(e["type"])
        if tid not in (0, 1):
            continue
        t, spk = e["t"], int(e["speaker"])
        a, b = int(round(t * 50)), int(round((t + 0.2) * 50))
        if b > n or either[a:b].any():
            continue
        frame = int(np.floor((t + 0.2) * fps + 1e-9)) - 1
        if not 0 <= frame < eot.shape[1]:
            continue
        nxt = np.flatnonzero(either[b:])
        gap = (b - a + (nxt[0] if len(nxt) else n - b)) / 50
        (shifts if tid % 2 else holds).append((float(eot[spk, frame]), gap))
H, S = np.array(holds), np.array(shifts)
out = {"n_conversations": len(keys), "n_pauses": len(H), "n_turn_ends": len(S), "threshold": THR}
out["srota_200ms"] = {"cuts_in_on_pauses": float((H[:, 0] >= THR).mean()), "answers_turn_ends_at_200ms": float((S[:, 0] >= THR).mean())}
out["timers"] = {f"{ms}ms": {"cuts_in_on_pauses": float((H[:, 1] > ms / 1000).mean()), "replies_after_ms": ms} for ms in (200, 500, 700, 1000)}
for ms in (500, 700, 1000):
    rate = (H[:, 1] > ms / 1000).mean()
    tau = float(np.quantile(H[:, 0], 1 - rate))       # Srota threshold with the same cut-in rate as the timer
    out[f"matched_{ms}ms"] = {"timer_cut_in_rate": float(rate), "srota_threshold": tau,
                              "srota_cut_in_rate": float((H[:, 0] >= tau).mean()),
                              "srota_answers_turn_ends_at_200ms": float((S[:, 0] >= tau).mean())}
out["pause_length_s_percentiles"] = {q: float(np.percentile(H[:, 1], q)) for q in (25, 50, 75, 90)}
print("CUTIN", json.dumps(out, indent=1))
json.dump(out, open("/scratch/cutin.json", "w"), indent=1)
PY
aws s3 cp /scratch/cutin.json "s3://$BUCKET/runs/cutin/$(date -u +%Y%m%dT%H%M%SZ)/cutin.json" --only-show-errors
