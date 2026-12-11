#!/bin/bash
# EC2 user data for a one-shot CPU job. Placeholders __BUCKET__, __REGION__, __SECRET__, __JOB__ are filled by launch.sh.
# The instance terminates itself when the job ends (or after the safety timeout).
set -uo pipefail
BUCKET=__BUCKET__; REGION=__REGION__; SECRET=__SECRET__; JOB=__JOB__; MAX_HOURS=__MAX_HOURS__
LOG=/var/log/turnjob.log
exec > >(tee -a "$LOG") 2>&1
shutdown -h +$((MAX_HOURS * 60))  # safety net: never run longer than MAX_HOURS
export AWS_DEFAULT_REGION=$REGION
ID=$(cat /var/lib/cloud/data/instance-id)
JOBDIR=${JOB//:/-}
[[ "$JOB" == eval:* ]] && JOBDIR=eval
[[ "$JOB" == submit:* ]] && JOBDIR=submit
[[ "$JOB" == release:* ]] && JOBDIR=release  # checkpoint URIs would make an unwieldy log path
LOGDEST="s3://$BUCKET/logs/$JOBDIR/$ID.log"
( while true; do aws s3 cp "$LOG" "$LOGDEST" --only-show-errors; sleep 60; done ) &

# Local NVMe as scratch, if present; otherwise use the root volume.
DEV=$(lsblk -dpno NAME,MODEL | awk '/Instance Storage/{print $1; exit}')
mkdir -p /scratch
if [ -n "$DEV" ]; then
  MNT=$(findmnt -nro TARGET "$DEV" || true)
  if [ -n "$MNT" ]; then mount --bind "$MNT" /scratch; else mkfs.xfs -f "$DEV" && mount "$DEV" /scratch; fi
fi
df -h /scratch
aws configure set default.s3.max_concurrent_requests 64

dnf install -y -q python3.12 python3.12-pip libsndfile >/dev/null
mkdir -p /opt/turn && cd /opt/turn
aws s3 cp "s3://$BUCKET/code/__CODE__.tar.gz" - | tar xz
echo "code __CODE__"
python3.12 -m venv .venv
.venv/bin/pip install -q --upgrade pip
export PYTHONPATH=/opt/turn/src
[[ "$JOB" == train:* ]] || export HF_TOKEN=$(aws secretsmanager get-secret-value --secret-id "$SECRET" --query SecretString --output text)
export HF_HUB_DISABLE_PROGRESS_BARS=1

case "$JOB" in
  download)
    .venv/bin/pip install -q "huggingface_hub[hf_xet]>=0.34"
    .venv/bin/python -m turnprep.download --s3-prefix "s3://$BUCKET" --scratch /scratch/raw
    STATUS=$?
    ;;
  prep)
    .venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
    .venv/bin/pip install -q numpy soundfile soxr silero-vad pyarrow
    bash /opt/turn/infra/prep_job.sh "$BUCKET"
    STATUS=$?
    ;;
  prep-openyap)
    .venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
    .venv/bin/pip install -q numpy soundfile soxr silero-vad
    bash /opt/turn/infra/prep_openyap_job.sh "$BUCKET"
    STATUS=$?
    ;;
  checks)
    .venv/bin/pip install -q numpy soundfile soxr pyarrow huggingface_hub
    bash /opt/turn/infra/checks_job.sh "$BUCKET"
    STATUS=$?
    ;;
  train:*)
    # JOB=train:<config>[:smoke]
    IFS=: read -r _ CONFIG SMOKE <<< "$JOB"
    .venv/bin/pip install -q torch==2.15.0
    .venv/bin/pip install -q -e "/opt/turn[train]"
    .venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))" || { STATUS=3; echo "CUDA check failed"; }
    if [ "${STATUS:-0}" = 0 ]; then
      bash /opt/turn/infra/train_job.sh "$BUCKET" "$CONFIG" "$([ "$SMOKE" = smoke ] && echo 1 || echo 0)" "$ID" "__CODE__"
      STATUS=$?
    fi
    ;;
  eval:*)
    # JOB=eval:<ckpt>[,<ckpt>...], each an s3:// URI or <run_name>/<file> (see infra/eval_job.sh)
    CKPTS=${JOB#eval:}
    dnf install -y -q git >/dev/null  # turnbench scorer is cloned from GitHub
    .venv/bin/pip install -q torch==2.15.0
    .venv/bin/pip install -q -e "/opt/turn[train]"
    .venv/bin/pip install -q uv  # turnbench scorer runs in its own uv environment
    .venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))" || { STATUS=3; echo "CUDA check failed"; }
    if [ "${STATUS:-0}" = 0 ]; then
      bash /opt/turn/infra/eval_job.sh "$BUCKET" "$CKPTS" "$ID" "__CODE__"
      STATUS=$?
    fi
    ;;
  submit:*)
    # JOB=submit:<ckpt>: TurnBench v2 dev + test probability files (see infra/submit_job.sh)
    dnf install -y -q git >/dev/null
    .venv/bin/pip install -q torch==2.15.0
    .venv/bin/pip install -q -e "/opt/turn[train]"
    .venv/bin/pip install -q uv
    .venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'" || { STATUS=3; echo "CUDA check failed"; }
    if [ "${STATUS:-0}" = 0 ]; then
      bash /opt/turn/infra/submit_job.sh "$BUCKET" "${JOB#submit:}" "$ID" "__CODE__"
      STATUS=$?
    fi
    ;;
  release:*)
    # JOB=release:<ckpt>: model.safetensors + config.json to s3://bucket/runs/release/<UTC stamp>/ (CPU is enough)
    CK=${JOB#release:}; [[ "$CK" == s3://* ]] || CK="s3://$BUCKET/runs/${CK%%/*}/ckpt/${CK#*/}"
    .venv/bin/pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
    .venv/bin/pip install -q -e "/opt/turn[train]"
    RDIR=/scratch/release; REL="s3://$BUCKET/runs/release/$(date -u +%Y%m%dT%H%M%SZ)"
    if .venv/bin/python -m turnmodel.release_export "$CK" "$RDIR" | tee /scratch/release.json; then
      cp /scratch/release.json "$RDIR/export.json"; aws s3 cp "$RDIR/" "$REL/" --recursive --only-show-errors && echo "release files: $REL"
      STATUS=$?
    else STATUS=1; fi
    ;;
  verify-release:*)
    # JOB=verify-release:<release stamp>: install release/srota-turn alone and reproduce TurnBench dev
    dnf install -y -q git >/dev/null
    .venv/bin/pip install -q uv  # the official scorer's environment; nothing else from /opt/turn is installed
    .venv/bin/pip install -q numpy pyarrow soundfile soxr huggingface_hub
    bash /opt/turn/infra/verify_release_job.sh "$BUCKET" "${JOB#verify-release:}"; STATUS=$?
    ;;
  tbcal)
    # TurnBench dev->test calibration with published baselines (see infra/tbcal_job.sh); CPU
    dnf install -y -q git >/dev/null
    .venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu && .venv/bin/pip install -q -e /opt/turn && .venv/bin/pip install -q uv
    bash /opt/turn/infra/tbcal_job.sh "$BUCKET"; STATUS=$?
    ;;
  bench:*)
    # JOB=bench:<release stamp>: latency of the released package on this instance (see infra/bench_job.sh)
    bash /opt/turn/infra/bench_job.sh "$BUCKET" "${JOB#bench:}"; STATUS=$?
    ;;
  cutin)
    # plain-language cut-in numbers on the held-out test set (see infra/cutin_job.sh); CPU
    .venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu && .venv/bin/pip install -q -e /opt/turn
    bash /opt/turn/infra/cutin_job.sh "$BUCKET"; STATUS=$?
    ;;
  clips:*)
    # JOB=clips:<release stamp>: real-caller demo clips, split + model + words (see infra/clips_job.sh)
    bash /opt/turn/infra/clips_job.sh "$BUCKET" "${JOB#clips:}"; STATUS=$?
    ;;
  clip:*)
    # JOB=clip:<release stamp>:<clip name>: model outputs + word timestamps for a stereo clip (see infra/clip_job.sh)
    ARGS=${JOB#clip:}
    bash /opt/turn/infra/clip_job.sh "$BUCKET" "${ARGS%%:*}" "${ARGS#*:}"; STATUS=$?
    ;;
  *)
    echo "unknown job $JOB"; STATUS=2 ;;
esac

echo "JOB $JOB finished with status $STATUS"
aws s3 cp "$LOG" "$LOGDEST" --only-show-errors
echo "$STATUS" | aws s3 cp - "s3://$BUCKET/logs/$JOBDIR/$ID.status"
shutdown -h now
