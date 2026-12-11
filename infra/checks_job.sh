#!/bin/bash
# After data prep, on EC2 (CPU): speaker-disjoint split + TurnBench leak check. Run from job_userdata.sh.
# Uploads prepared/split.json and prepared/leak-{dev,test}.json; exits non-zero if any TurnBench audio is found.
set -euo pipefail
BUCKET=$1
PY=/opt/turn/.venv/bin/python
DATA=/scratch/data; TB=/scratch/turnbench
SRCS=(oto-141h oto-280h oto-task-20h oto-task-v2)
for s in "${SRCS[@]}"; do aws s3 sync "s3://$BUCKET/prepared/$s/" "$DATA/$s/" --only-show-errors --exclude "*" --include "*.tar"; done
$PY -m turnprep.split --shards "${SRCS[@]/#/$DATA/}" --out "$DATA/split.json" --test-frac 0.25 --seed 0
aws s3 cp "$DATA/split.json" "s3://$BUCKET/prepared/split.json" --only-show-errors
$PY -c "import json;print(json.dumps(json.load(open('$DATA/split.json'))['stats'], indent=1)[:3000])"
TRAIN_ARGS=(); for s in "${SRCS[@]}"; do TRAIN_ARGS+=(--train "$DATA/$s"); done
rc=0
for split in dev test; do
  aws s3 sync "s3://$BUCKET/raw/turnbench-$split/" "$TB/$split/" --only-show-errors --exclude "*" --include "*.parquet"
  PARQ=(); while IFS= read -r f; do PARQ+=(--turnbench-parquet "$f"); done < <(find "$TB/$split" -name '*.parquet' | sort)
  $PY -m turnprep.leakcheck "${TRAIN_ARGS[@]}" --turnbench-split "$split" "${PARQ[@]}" --out "$DATA/leak-$split.json" --workers "$(nproc)" || rc=$?
  aws s3 cp "$DATA/leak-$split.json" "s3://$BUCKET/prepared/leak-$split.json" --only-show-errors || true
  $PY -c "import json;print('$split', json.dumps(json.load(open('$DATA/leak-$split.json'))['summary'])[:1500])" || true
done
exit $rc
