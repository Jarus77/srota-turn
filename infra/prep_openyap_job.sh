#!/bin/bash
# Open Yap conversion on EC2 (CPU), run from job_userdata.sh (JOB=prep-openyap). Needs instance NVMe at /scratch
# (~85 GB raw + ~85 GB prepared + 2 extracted parts).
#  1. sync raw/open-yap-1k/ to /scratch, check every part named in _COMPLETE is there, verify SHA256SUMS
#  2. turnprep.prep_openyap -> /scratch/prepared/openyap (shards, conversations.jsonl, stats.json)
#  3. turnprep.split_openyap: prepared/split.json (oto, left untouched) + Open Yap train/val -> prepared/split-v2.json
#  4. upload prepared/openyap/ (incl. stats.json with the split summary) and prepared/split-v2.json
# Licence: Open Yap stays in this private bucket under prepared/openyap/, is never redistributed and is not part of
# the TurnBench leak check (checks_job.sh lists its sources explicitly).
set -euo pipefail
BUCKET=$1
PY=/opt/turn/.venv/bin/python
RAW=/scratch/raw/open-yap-1k; OUT=/scratch/prepared/openyap; WORK=/scratch/openyap-work; DATA=/scratch/data
# A worker peaks at ~4-6 GB on a 4 h conversation: cap workers by memory (6 GB each) so an OOM kill cannot take
# down the process pool.
MEM_GB=$(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo)
WORKERS=$(( MEM_GB / 6 < $(nproc) ? MEM_GB / 6 : $(nproc) )); [ "$WORKERS" -ge 1 ] || WORKERS=1
mkdir -p "$RAW" "$OUT" "$WORK" "$DATA"

# Read straight from the vendor delivery (fast in-region; role policy openyap-pickup-read); the copy into our own
# bucket (raw/open-yap-1k/) is kept for when the delivery expires after 30 days. Falls back to our copy.
DELIVERY=${OPENYAP_DELIVERY:?set OPENYAP_DELIVERY to the s3:// prefix of your Open Yap 1K delivery}
aws s3 sync "$DELIVERY/" "$RAW/" --only-show-errors || aws s3 sync "s3://$BUCKET/raw/open-yap-1k/" "$RAW/" --only-show-errors
$PY - "$RAW" <<'EOF'
import json, pathlib, sys
raw = pathlib.Path(sys.argv[1])
want = json.loads((raw / "_COMPLETE").read_text())["files"]
sums = {line.split()[1].lstrip("*") for line in (raw / "SHA256SUMS").read_text().splitlines() if line.strip()}
missing = [f for f in want if not (raw / f).is_file()]
unsummed = [f for f in want if f not in sums]
if missing or unsummed:
    sys.exit(f"incomplete delivery copy: missing {missing}, no checksum {unsummed}")
print(f"{len(want)} parts present")
EOF
# Checksums in parallel (one sha256sum per part); any mismatch fails the job.
(cd "$RAW" && grep -v '^[[:space:]]*$' SHA256SUMS | xargs -P "$WORKERS" -L 1 sh -c 'echo "$0  $1" | sha256sum -c --quiet -')
echo "SHA256SUMS verified"

$PY -m turnprep.prep_openyap --in-dir "$RAW" --out-dir "$OUT" --work-dir "$WORK" --workers "$WORKERS"

aws s3 cp "s3://$BUCKET/prepared/split.json" "$DATA/split.json" --only-show-errors
$PY -m turnprep.split_openyap --records "$OUT/conversations.jsonl" --base-split "$DATA/split.json" \
    --pair-sessions "$WORK/_meta/conversations/pair_sessions.json" --out "$DATA/split-v2.json"
$PY - "$OUT/stats.json" "$DATA/split-v2.json" <<'EOF'
import json, sys
stats_path, split_path = sys.argv[1:]
stats = json.load(open(stats_path))
stats["split"] = json.load(open(split_path))["stats"]["openyap"]
json.dump(stats, open(stats_path, "w"), indent=1)
print(json.dumps({k: v for k, v in stats.items() if k != "config"}, indent=1))
EOF

aws s3 sync "$OUT/" "s3://$BUCKET/prepared/openyap/" --only-show-errors --exclude "_done/*"
aws s3 cp "$DATA/split-v2.json" "s3://$BUCKET/prepared/split-v2.json" --only-show-errors
echo "uploaded s3://$BUCKET/prepared/openyap/ and s3://$BUCKET/prepared/split-v2.json"
