#!/bin/bash
# Calibrate TurnBench dev -> test: run published baselines on DEV with the benchmark's own code and score them with
# the official scorer, to compare with their published TEST scores (results/leaderboard-v2-test.json).
#   vad_logistic: Silero VAD features + logistic regression (coefficients fitted on dev by the benchmark; in-sample on dev)
#   smart_turn_v3: Pipecat Smart Turn v3.1 ONNX (not fitted on TurnBench)
# Uploads probs + scores to s3://bucket/runs/tbcal/<stamp>/. Args: bucket
set -uo pipefail
BUCKET=$1
STAMP=$(date -u +%Y%m%dT%H%M%SZ); OUT=/scratch/tbcal; mkdir -p $OUT
export HF_HOME=/scratch/hf UV_CACHE_DIR=/scratch/uv-cache PATH="/opt/turn/.venv/bin:$PATH"
cd /scratch && git clone -q https://github.com/SesameAILabs/turnbench tb && cd tb && git rev-parse HEAD > $OUT/turnbench_commit.txt
uv sync -q
rc=0
# vad_logistic: Silero tracks for dev, then the benchmark's published coefficients (model.json, the system behind its
# test score) applied to dev. predict.py would refit and also needs test tracks, which we do not need.
( uv run -q --with-requirements baselines/vad_logistic/requirements.txt python -m baselines.vad_logistic.vad --split dev &&
  uv run -q python -c "
import json
from baselines.vad_logistic import predict as P
import numpy as np
m = json.loads((P.HERE / 'model.json').read_text())
tracks = np.load(P.tracks_path('dev'))
feats = {c: P.conversation_features(tracks, c, d) for c, d in P.load_durations('dev').items()}
for task in ('eot', 'int'):
    (P.HERE / f'probs-{task}.json').write_text(P.probs_file(task, m['tasks'][task], feats).model_dump_json() + chr(10))
print('vad_logistic dev probs written with published coefficients')" &&
  mkdir -p $OUT/vad_logistic && cp baselines/vad_logistic/probs-eot.json baselines/vad_logistic/probs-int.json $OUT/vad_logistic/ ) \
  2>&1 | tail -20 || rc=1
# smart_turn_v3 (per its README)
D=baselines/smart_turn_v3/smart_turn
( rm -rf $D && git clone -q https://github.com/pipecat-ai/smart-turn $D &&
  uv run -q --with huggingface_hub python -c "
from huggingface_hub import hf_hub_download as d
for f in ('smart-turn-v3.1-gpu.onnx','smart-turn-v3.1-cpu.onnx'): d('pipecat-ai/smart-turn-v3', f, local_dir='$D')" &&
  cp $D/smart-turn-v3.1-cpu.onnx $D/smart-turn-v3.1.onnx &&
  mkdir -p /scratch/stubs && printf 'paInt16 = 8\n' > /scratch/stubs/pyaudio.py &&  # imported by smart-turn's mic demo module only
  PYTHONPATH=/scratch/stubs uv run -q --with-requirements baselines/smart_turn_v3/requirements.txt --with scipy python -m baselines.smart_turn_v3.predict &&
  mkdir -p $OUT/smart_turn_v3 && cp baselines/smart_turn_v3/probs-eot.json baselines/smart_turn_v3/probs-int.json $OUT/smart_turn_v3/ ) \
  2>&1 | tail -20 || rc=1
# official dev scores (turnmodel.turnbench_eval.score_dev runs the benchmark's scorer in its own env)
export TURNBENCH_DIR=/scratch/tb
for m in vad_logistic smart_turn_v3; do
  [ -f $OUT/$m/probs-eot.json ] || { echo "$m: no probs"; continue; }
  PYTHONPATH=/opt/turn/src /opt/turn/.venv/bin/python -c "
import json; from pathlib import Path; from turnmodel.turnbench_eval import score_dev
s = score_dev(Path('$OUT/$m')); json.dump(s, open('$OUT/$m/dev_scores.json','w'), indent=1, default=str)
print('TBCAL $m', json.dumps({k: s[k] for k in s if 'auc' in k}))" || rc=1
done
aws s3 cp $OUT/ s3://$BUCKET/runs/tbcal/$STAMP/ --recursive --only-show-errors
echo "tbcal results: s3://$BUCKET/runs/tbcal/$STAMP (status $rc)"
exit $rc
