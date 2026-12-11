#!/bin/bash
# Verify the release package end to end on a GPU: pip-install release/srota-turn on its own, load the exported
# model.safetensors + config.json (s3 runs/release/<stamp>/), predict TurnBench v2 dev with SrotaTurn.predict and
# score it with the official scorer. Must reproduce the evaluation (EOT 0.866 / INT 0.806 at +200 ms).
# Args: bucket release_stamp
set -euo pipefail
BUCKET=$1; STAMP=$2
DEVICE=$(nvidia-smi >/dev/null 2>&1 && echo cuda || echo cpu); echo "device $DEVICE"
python3.12 -m venv /opt/rel && /opt/rel/bin/pip install -q --upgrade pip
if [ "$DEVICE" = cuda ]; then /opt/rel/bin/pip install -q torch==2.15.0; else /opt/rel/bin/pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu; fi
/opt/rel/bin/pip install -q /opt/turn/release/srota-turn pyarrow soundfile
mkdir -p /scratch/rel && aws s3 cp "s3://$BUCKET/runs/release/$STAMP/" /scratch/rel/ --recursive --only-show-errors
export HF_HOME=/scratch/hf TURNBENCH_DIR=/scratch/turnbench-src UV_CACHE_DIR=/scratch/uv-cache
export PATH="/opt/turn/.venv/bin:$PATH"   # uv for the official scorer
OUT=/scratch/verify
# The package runs in its own venv; turnbench_eval (data loading, file writing, scoring) is imported from /opt/turn/src
# without importing turnmodel's model code.
PYTHONPATH=/opt/turn/src /opt/rel/bin/python - <<PY
import json, logging, sys
from pathlib import Path
logging.basicConfig(level=logging.INFO)
from srota_turn import SrotaTurn
import turnmodel.turnbench_eval as tb
assert "turnmodel.model" not in sys.modules
m = SrotaTurn.from_pretrained("/scratch/rel", device="$DEVICE")
preds = []
for conv in tb.load_turnbench("dev", Path("/scratch/tb")):
    p = m.predict(conv.speaker_1, conv.speaker_2, tb.SAMPLE_RATE)
    preds.append(tb.ConversationPrediction(conv.conversation_id, conv.duration_s,
                 {"fps": p.fps, "eot": {1: p.eot[0], 2: p.eot[1]}, "int": {1: p.int[0], 2: p.int[1]}}))
tb.write_submission(preds, Path("$OUT"), "dev")
s = tb.score_dev(Path("$OUT"))
print("VERIFY", json.dumps({k: s[k] for k in ("eot_auc_200ms", "int_auc_200ms", "eot_bacc_200ms", "int_bacc_200ms")}))
tol = 0.002 if "$DEVICE" == "cuda" else 0.006  # CPU runs float32, the evaluation ran bf16
ok = abs(s["eot_auc_200ms"] - 0.8655) < tol and abs(s["int_auc_200ms"] - 0.8060) < tol
print("VERIFY", "MATCH" if ok else "MISMATCH"); sys.exit(0 if ok else 5)
PY
