#!/bin/bash
# GPU training on EC2, run from job_userdata.sh: sync prepared data, optional short GPU smoke run, then train.
# Args: bucket config_name smoke(0|1). Checkpoints and metrics go to s3://bucket/runs/<run_name>/ and resume from there.
set -euo pipefail
BUCKET=$1; CONFIG=$2; SMOKE=${3:-0}; IID=${4:-local}; CODE=${5:-unknown}
PY=/opt/turn/.venv/bin/python
DATA=/scratch/data
NGPU=$(nvidia-smi -L | wc -l)
nvidia-smi
mkdir -p "$DATA"
CFG=/opt/turn/configs/$CONFIG.json
# Data to sync comes from the config: prepared/<name>/ for each shard_dirs/smartturn_dirs entry (/scratch/data/<name>),
# and prepared/<manifest file name> (default split.json).
SRCS=$($PY -c "import json,os;c=json.load(open('$CFG'));print(' '.join(os.path.basename(p.rstrip('/')) for p in c.get('shard_dirs',[])+c.get('smartturn_dirs',[])))")
MANIFEST=$($PY -c "import json,os;print(os.path.basename(json.load(open('$CFG')).get('manifest') or 'split.json'))")
[ -n "$SRCS" ] || { echo "no shard_dirs in $CFG"; exit 2; }
for src in $SRCS; do
  aws s3 sync "s3://$BUCKET/prepared/$src/" "$DATA/$src/" --only-show-errors
  [ -n "$(ls -A "$DATA/$src" 2>/dev/null)" ] || { echo "no prepared data for $src"; exit 2; }
done
aws s3 cp "s3://$BUCKET/prepared/$MANIFEST" "$DATA/$MANIFEST" --only-show-errors
echo "sources: $SRCS; manifest: $MANIFEST"
export HF_HOME=/scratch/hf
RUN=$($PY -c "import json;print(json.load(open('$CFG'))['run_name'])")
COMMON=(--config "$CFG" --set "out_dir=/scratch/runs" "manifest=$DATA/$MANIFEST")
launch() {
  if [ "$NGPU" -gt 1 ]; then
    $PY -m torch.distributed.run --standalone --nproc_per_node "$NGPU" -m turnmodel.train "$@"
  else
    $PY -m turnmodel.train "$@"
  fi
}
if [ "$SMOKE" = "1" ]; then
  # First run on this machine type: 60 steps with a checkpoint at 30, then resume to prove restart works.
  S3SMOKE="s3://$BUCKET/runs/$RUN-smoke-$IID"
  launch "${COMMON[@]}" "run_name=$RUN-smoke" "s3_prefix=\"$S3SMOKE\"" max_steps=30 ckpt_every=30 val_every=30 val_batches=5 log_every=5 freeze_encoder_steps=10 warmup_steps=10
  rm -rf "/scratch/runs/$RUN-smoke"
  launch "${COMMON[@]}" "run_name=$RUN-smoke" "s3_prefix=\"$S3SMOKE\"" max_steps=60 ckpt_every=30 val_every=30 val_batches=5 log_every=5 freeze_encoder_steps=10 warmup_steps=10
  echo "SMOKE OK"
fi
{ echo "code $CODE"; $PY -m pip freeze; } | aws s3 cp - "s3://$BUCKET/runs/$RUN/env-$IID.txt" --only-show-errors
rc=0
launch "${COMMON[@]}" "s3_prefix=\"s3://$BUCKET/runs/$RUN\"" || rc=$?
aws s3 sync /scratch/runs "s3://$BUCKET/runs-local-copy/" --only-show-errors --exclude "*init-r*" || true
exit $rc
