#!/bin/bash
# GPU checkpoint evaluation on EC2, run from job_userdata.sh (JOB=eval:<ckpt>[,<ckpt>...]).
# Args: bucket comma_separated_checkpoints [instance_id] [code_hash]
# A checkpoint is an s3:// URI or the shorthand <run_name>/<file> = s3://bucket/runs/<run_name>/ckpt/<file>
# (keeps the job string, which also becomes the instance Name tag, short).
# Syncs split.json + the val/test shards + TurnBench dev parquet, runs turnmodel.evaluate with the vad and
# init baselines on val/test/test_phone/turnbench_dev, and uploads report.{json,md} (+ env) to
# s3://bucket/runs/eval/<UTC timestamp>/.
# Windows of 20 s with 10 s warm-up: every scored frame sees 10-20 s of history, as in the 20 s training crops.
set -euo pipefail
BUCKET=$1; CKPTS=$2; IID=${3:-local}; CODE=${4:-unknown}
VENV=/opt/turn/.venv
PY=$VENV/bin/python
DATA=/scratch/data
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
DEST="s3://$BUCKET/runs/eval/$STAMP"
OUT=/scratch/eval/$STAMP
nvidia-smi
mkdir -p "$DATA" "$OUT"

URIS=()
IFS=, read -ra ITEMS <<< "$CKPTS"
for c in "${ITEMS[@]}"; do
  [ -z "$c" ] && continue
  if [[ "$c" == s3://* ]]; then URIS+=("$c"); else URIS+=("s3://$BUCKET/runs/${c%%/*}/ckpt/${c#*/}"); fi
done
[ "${#URIS[@]}" -gt 0 ] || { echo "no checkpoints given"; exit 2; }
printf 'checkpoint %s\n' "${URIS[@]}"
for u in "${URIS[@]}"; do aws s3 ls "$u" > /dev/null || { echo "missing checkpoint $u"; exit 2; }; done

# val = oto-280h + Open Yap held-out speakers; test = oto-task-20h + oto-task-v2 held-out speakers (see split.json).
for src in oto-280h oto-task-20h oto-task-v2 openyap; do
  aws s3 sync "s3://$BUCKET/prepared/$src/" "$DATA/$src/" --only-show-errors --exclude "*" --include "*.tar"
done
aws s3 cp "s3://$BUCKET/prepared/split-v2.json" "$DATA/split.json" --only-show-errors  # v2: val adds Open Yap held-out speakers; test unchanged
# TurnBench dev: evaluation only (non-commercial licence), never trained or tuned on beyond thresholds.
aws s3 sync "s3://$BUCKET/raw/turnbench-dev/data/" "$DATA/turnbench-dev/" --only-show-errors --exclude "*" --include "*.parquet"

# Shared prediction cache (per checkpoint identity x set x conversation): re-runs only predict what is new.
aws s3 sync "s3://$BUCKET/runs/eval/cache/" /scratch/evalcache/ --only-show-errors --exclude "ckpt/*" || true

export HF_HOME=/scratch/hf
export TURNBENCH_DIR=/scratch/turnbench-src   # official scorer, cloned on first use, run via uv
export UV_CACHE_DIR=/scratch/uv-cache
export PATH="$VENV/bin:$PATH"                 # uv was pip-installed into the venv
{ echo "code $CODE"; echo "instance $IID"; printf 'checkpoint %s\n' "${URIS[@]}"; $PY -m pip freeze; } > "$OUT/env.txt"

rc=0
$PY -m turnmodel.evaluate \
  --checkpoints "${URIS[@]}" --baseline vad --relabel-events \
  --sets val test test_phone turnbench_dev \
  --split "$DATA/split.json" --shard-dirs "$DATA/oto-280h" "$DATA/oto-task-20h" "$DATA/oto-task-v2" "$DATA/openyap" \
  --turnbench-dev-dir "$DATA/turnbench-dev" \
  --cache-dir /scratch/evalcache --out "$OUT/report.json" \
  --window-s 20 --context-s 10 \
  --device cuda --batch-windows 8 --prune-downloads || rc=$?
# A set that failed to score (e.g. the TurnBench scorer) is recorded in the report; fail the job so it is seen.
if [ "$rc" -eq 0 ] && grep -q '"error"' "$OUT/report.json" 2>/dev/null; then echo "a set failed to score"; rc=3; fi
aws s3 cp "$OUT/" "$DEST/" --recursive --only-show-errors || true
aws s3 sync /scratch/evalcache/ "s3://$BUCKET/runs/eval/cache/" --only-show-errors --exclude "ckpt/*" || true
echo "eval report: $DEST (status $rc)"
exit $rc
