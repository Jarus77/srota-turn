"""Srota-Turn quickstart: turn-taking probabilities for a two-channel (stereo) recording.

    pip install git+https://huggingface.co/Suraj527/srota-turn soundfile
    python quickstart.py call.wav

Left channel = speaker A (in a voice agent: the user), right channel = speaker B (the agent).
"""
import sys

import soundfile as sf

from srota_turn import SrotaTurn

model = SrotaTurn.from_pretrained("Suraj527/srota-turn")  # cuda if available, else cpu
audio, sr = sf.read(sys.argv[1], dtype="float32", always_2d=True)  # [samples, channels]
ch_b = audio[:, 1] if audio.shape[1] > 1 else None  # mono file: channel B is silence
out = model.predict(audio[:, 0], ch_b, sample_rate=sr)

print(f"{len(out)} frames at {out.fps} Hz")
for k in range(0, len(out), int(out.fps)):  # one line per second
    print(f"t={out.times[k]:6.2f}s  A: eot={out.eot[0, k]:.2f} int={out.int[0, k]:.2f}  "
          f"B: eot={out.eot[1, k]:.2f} int={out.int[1, k]:.2f}")
