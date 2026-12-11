#!/bin/bash
# Real model outputs for the launch video: run the released package on a stereo clip (s3 media/<clip>.wav), plus
# word timestamps per channel (faster-whisper) so the video can caption what each speaker says.
# Writes s3 media/<clip>.preds.json. CPU is enough. Args: bucket release_stamp clip_name
set -euo pipefail
BUCKET=$1; STAMP=$2; CLIP=$3
python3.12 -m venv /opt/rel && /opt/rel/bin/pip install -q --upgrade pip
/opt/rel/bin/pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
/opt/rel/bin/pip install -q /opt/turn/release/srota-turn soundfile faster-whisper
mkdir -p /scratch/rel /scratch/clip
aws s3 cp "s3://$BUCKET/runs/release/$STAMP/" /scratch/rel/ --recursive --only-show-errors
aws s3 cp "s3://$BUCKET/media/$CLIP.wav" /scratch/clip/ --only-show-errors
export HF_HOME=/scratch/hf
/opt/rel/bin/python - <<PY
import json, numpy as np, soundfile as sf
from srota_turn import SrotaTurn
from faster_whisper import WhisperModel

audio, sr = sf.read("/scratch/clip/$CLIP.wav", dtype="float32")
assert audio.ndim == 2 and audio.shape[1] == 2, audio.shape
m = SrotaTurn.from_pretrained("/scratch/rel", device="cpu")
p = m.predict(audio[:, 0], audio[:, 1], sr)

asr = WhisperModel("medium.en", device="cpu", compute_type="int8")
words = []
for ch in (0, 1):
    segs, _ = asr.transcribe(audio[:, ch], language="en", word_timestamps=True, vad_filter=True, beam_size=5)
    for s in segs:
        for w in s.words:
            words.append({"ch": ch, "start": round(w.start, 2), "end": round(w.end, 2), "text": w.word.strip()})

r4 = lambda a: [round(float(v), 4) for v in a]
out = {"clip": "$CLIP", "duration_s": len(audio) / sr, "fps": p.fps, "times": r4(p.times),
       "eot": [r4(p.eot[0]), r4(p.eot[1])], "int": [r4(p.int[0]), r4(p.int[1])],
       "words": sorted(words, key=lambda w: w["start"])}
json.dump(out, open("/scratch/clip/preds.json", "w"))
print("CLIP frames", len(p.times), "words", len(words))
PY
aws s3 cp /scratch/clip/preds.json "s3://$BUCKET/media/$CLIP.preds.json" --only-show-errors && echo "CLIP uploaded"
