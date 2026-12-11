#!/bin/bash
# Real-caller demo clips (mono recordings of a caller and a voice agent): split each into two channels from
# speaker intervals, run the released package, and add Whisper word timestamps.
# Inputs on s3 media/cekura/: <clip>.mp3 and split.json {clip: {"caller": [[a,b],...], "agent": [[a,b],...]}}.
# Output: s3 media/cekura/preds.json. CPU is enough. Args: bucket release_stamp
set -euo pipefail
BUCKET=$1; STAMP=$2
python3.12 -m venv /opt/rel && /opt/rel/bin/pip install -q --upgrade pip
/opt/rel/bin/pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
/opt/rel/bin/pip install -q /opt/turn/release/srota-turn soundfile soxr faster-whisper
dnf install -y -q ffmpeg >/dev/null 2>&1 || /opt/rel/bin/pip install -q imageio-ffmpeg
mkdir -p /scratch/rel /scratch/cek
aws s3 cp "s3://$BUCKET/runs/release/$STAMP/" /scratch/rel/ --recursive --only-show-errors
aws s3 cp "s3://$BUCKET/media/cekura/" /scratch/cek/ --recursive --only-show-errors
export HF_HOME=/scratch/hf
/opt/rel/bin/python - <<'PY'
import json, subprocess, shutil
import numpy as np
from srota_turn import SrotaTurn
from faster_whisper import WhisperModel

ff = shutil.which("ffmpeg")
if ff is None:
    import imageio_ffmpeg; ff = imageio_ffmpeg.get_ffmpeg_exe()

def load(path, sr=16000):
    raw = subprocess.run([ff, "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()

split = json.load(open("/scratch/cek/split.json"))
m = SrotaTurn.from_pretrained("/scratch/rel", device="cpu")
asr = WhisperModel("medium.en", device="cpu", compute_type="int8")
out = {}
r4 = lambda a: [round(float(v), 4) for v in a]
for clip, spans in split.items():
    x = load(f"/scratch/cek/{clip}.mp3")
    chans = {}
    for who in ("caller", "agent"):
        mask = np.zeros_like(x)
        for a, b in spans[who]:
            mask[int(a * 16000):int(b * 16000)] = 1.0
        chans[who] = x * mask
    p = m.predict(chans["caller"], chans["agent"], 16000)
    segs, _ = asr.transcribe(x, language="en", word_timestamps=True, vad_filter=False, beam_size=5)
    words = [{"start": round(w.start, 2), "end": round(w.end, 2), "text": w.word.strip()} for s in segs for w in s.words]
    out[clip] = {"fps": p.fps, "times": r4(p.times), "eot": [r4(p.eot[0]), r4(p.eot[1])], "int": [r4(p.int[0]), r4(p.int[1])],
                 "words": words, "channels": ["caller", "agent"], "duration_s": len(x) / 16000}
    print("CLIP", clip, len(p.times), "frames", len(words), "words")
json.dump(out, open("/scratch/cek/preds.json", "w"))
PY
aws s3 cp /scratch/cek/preds.json "s3://$BUCKET/media/cekura/preds.json" --only-show-errors && echo "CLIPS uploaded"
