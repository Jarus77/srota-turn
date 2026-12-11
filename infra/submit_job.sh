#!/bin/bash
# TurnBench v2 submission files on EC2, run from job_userdata.sh (JOB=submit:<ckpt>).
# Args: bucket checkpoint [instance_id] [code_hash]; checkpoint = s3:// URI or <run_name>/<file>.
# Predicts dev and test with the same settings as turnmodel.evaluate (20 s windows, 10 s warm-up), scores dev with
# the official scorer (a check that the files reproduce the evaluation), runs turnbench.v2.check on all four files,
# and uploads them to s3://bucket/runs/submission/<UTC timestamp>/. Test labels are hidden: nothing is scored on test.
# DATA LICENSE: TurnBench audio is non-commercial, evaluation only; it is deleted after use (--delete-shards).
set -euo pipefail
BUCKET=$1; CKPT=$2; IID=${3:-local}; CODE=${4:-unknown}
PY=/opt/turn/.venv/bin/python
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
DEST="s3://$BUCKET/runs/submission/$STAMP"
OUT=/scratch/submission/$STAMP
[[ "$CKPT" == s3://* ]] || CKPT="s3://$BUCKET/runs/${CKPT%%/*}/ckpt/${CKPT#*/}"
aws s3 ls "$CKPT" > /dev/null || { echo "missing checkpoint $CKPT"; exit 2; }
nvidia-smi
mkdir -p "$OUT"
export HF_HOME=/scratch/hf TURNBENCH_DIR=/scratch/turnbench-src UV_CACHE_DIR=/scratch/uv-cache
export PATH="/opt/turn/.venv/bin:$PATH"
{ echo "code $CODE"; echo "instance $IID"; echo "checkpoint $CKPT"; echo "window_s 20 context_s 10"; } > "$OUT/env.txt"
rc=0
for split in dev test; do
  $PY -m turnmodel.turnbench_eval --predictor turnmodel --checkpoint "$CKPT" --device cuda --split "$split" \
    --out "$OUT" --cache-dir /scratch/turnbench-data --delete-shards --window-s 20 --context-s 10 --batch-windows 8 \
    2>&1 | tee "$OUT/$split.log" || rc=$?
  [ "$rc" -eq 0 ] || break
done
if [ "$rc" -eq 0 ]; then
  $PY -c "from pathlib import Path; from turnmodel.turnbench_eval import check_submission as c; ok, o = c(Path('$OUT')); print(o); raise SystemExit(0 if ok else 4)" \
    2>&1 | tee "$OUT/check.log" || rc=$?
fi
aws s3 cp "$OUT/" "$DEST/" --recursive --only-show-errors || true
echo "submission files: $DEST (status $rc)"
exit $rc
