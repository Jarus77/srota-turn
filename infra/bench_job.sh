#!/bin/bash
# Latency benchmark of the released package (CPU or GPU, whichever the instance has). Args: bucket release_stamp
set -euo pipefail
BUCKET=$1; STAMP=$2
DEVICE=$(nvidia-smi >/dev/null 2>&1 && echo cuda || echo cpu); echo "device $DEVICE"; lscpu | grep -E "Model name|^CPU\(s\)"
python3.12 -m venv /opt/rel && /opt/rel/bin/pip install -q --upgrade pip
if [ "$DEVICE" = cuda ]; then /opt/rel/bin/pip install -q torch==2.15.0; else /opt/rel/bin/pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu; fi
/opt/rel/bin/pip install -q /opt/turn/release/srota-turn
mkdir -p /scratch/rel && aws s3 cp "s3://$BUCKET/runs/release/$STAMP/" /scratch/rel/ --recursive --only-show-errors
/opt/rel/bin/python - <<PY
import time, json, numpy as np, torch
from srota_turn import SrotaTurn
dev = "$DEVICE"
rng = np.random.default_rng(0)
res = {}
for threads in ([None] if dev == "cuda" else [1, 4, torch.get_num_threads()]):
    if threads: torch.set_num_threads(threads)
    m = SrotaTurn.from_pretrained("/scratch/rel", device=dev, batch_windows=1)
    for win in (20.0, 10.0, 5.0):
        a, b = (rng.standard_normal(int(win * 16000)).astype(np.float32) * 0.05 for _ in range(2))
        m.predict(a, b, 16000, window_s=win, context_s=win / 2)  # warm-up
        ts = []
        for _ in range(5 if dev == "cpu" else 20):
            t = time.perf_counter(); m.predict(a, b, 16000, window_s=win, context_s=win / 2); ts.append(time.perf_counter() - t)
        res[f"threads={threads} window={win}s"] = {"median_ms": round(1000 * float(np.median(ts)), 1), "p90_ms": round(1000 * float(np.percentile(ts, 90)), 1)}
        print("BENCH", dev, threads, win, res[f"threads={threads} window={win}s"], flush=True)
    # throughput on a 10-minute two-channel call
    a, b = (rng.standard_normal(600 * 16000).astype(np.float32) * 0.05 for _ in range(2))
    m2 = SrotaTurn.from_pretrained("/scratch/rel", device=dev, batch_windows=8)
    t = time.perf_counter(); m2.predict(a, b, 16000); dt = time.perf_counter() - t
    res[f"threads={threads} 10min_call"] = {"seconds": round(dt, 2), "x_realtime": round(600 / dt, 1)}
    print("BENCH", dev, threads, "10-min call", res[f"threads={threads} 10min_call"], flush=True)
print("BENCHJSON", json.dumps(res))
PY
