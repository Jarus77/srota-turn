#!/bin/bash
# Data prep on EC2: pull raw shards from S3, prepare, push results. Run from job_userdata.sh.
# Order matters: oto-141h first, so its session ids can be skipped in oto-280h (141h is a cleaned version of 280h plus newer sessions).
set -euo pipefail
BUCKET=$1
PY=/opt/turn/.venv/bin/python
RAW=/scratch/raw; OUT=/scratch/prepared
WORKERS=$(nproc)

prep_twochannel() {  # name [skip-ids-file]
  local name=$1 skip=${2:-}
  aws s3 sync "s3://$BUCKET/raw/$name/" "$RAW/$name/" --only-show-errors --exclude "*" --include "data/*"
  $PY -m turnprep.prep_twochannel --in-dir "$RAW/$name" --out-dir "$OUT/$name" --source "$name" \
      --workers "$WORKERS" ${skip:+--skip-ids "$skip"}
  aws s3 sync "$OUT/$name/" "s3://$BUCKET/prepared/$name/" --only-show-errors
  rm -rf "$RAW/$name"
}

session_ids() {  # list session keys in prepared shards
  for t in "$OUT/$1"/*.tar; do tar tf "$t"; done | grep '\.json$' | sed 's/\.json$//' | sort -u
}

prep_twochannel oto-141h
session_ids oto-141h > /scratch/oto-141h.ids
echo "oto-141h sessions: $(wc -l < /scratch/oto-141h.ids)"
prep_twochannel oto-280h /scratch/oto-141h.ids
prep_twochannel oto-task-20h
prep_twochannel oto-task-v2

aws s3 sync "s3://$BUCKET/raw/smartturn-train/" "$RAW/smartturn-train/" --only-show-errors --exclude "*" --include "data/*"
$PY -m turnprep.prep_smartturn --in-dir "$RAW/smartturn-train" --out-dir "$OUT/smartturn-train-eng" --languages eng
aws s3 sync "$OUT/smartturn-train-eng/" "s3://$BUCKET/prepared/smartturn-train-eng/" --only-show-errors

for d in oto-141h oto-280h oto-task-20h oto-task-v2; do
  echo "== $d"; cat "$OUT/$d/stats.jsonl" | $PY -c "
import sys, json, collections
s = collections.Counter(); ev = collections.Counter()
for line in sys.stdin:
    r = json.loads(line); s['shards'] += 1; s['sessions'] += r.get('sessions', 0); s['skipped'] += r.get('skipped', 0)
    ev.update(r.get('events', {}))
print(dict(s), dict(ev))"
done
