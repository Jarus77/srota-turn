# srota-turn

Inference package for [Srota-Turn](https://huggingface.co/Suraj527/srota-turn), a causal two-channel
turn-taking model for voice agents. It hears both sides of a call (user and agent, one channel each)
and, every 80 ms, gives each speaker two probabilities: is their turn ending, and is their overlap a
real interruption rather than a backchannel ("mm-hm").

```bash
pip install srota-turn
```

The weights (~800 MB, Apache-2.0) download from Hugging Face on first use.

## Recordings

```python
import soundfile as sf
from srota_turn import SrotaTurn

model = SrotaTurn.from_pretrained("Suraj527/srota-turn")   # CUDA if available, else CPU
audio, sr = sf.read("call.wav", dtype="float32", always_2d=True)   # left = user, right = agent
out = model.predict(audio[:, 0], audio[:, 1], sample_rate=sr)
out.user_eot   # P(the user's turn is ending), one value per 80 ms frame
out.user_int   # P(the user's overlap is a real interruption)
```

## Live calls

```python
stream = model.stream()                        # one per call
out = stream.push(user_chunk, agent_chunk)     # as audio arrives, any chunk size, 16 kHz by default
out.user_eot[-1]                               # latest reading
```

Each push computes only the new audio; the scores are exactly `predict`'s on the same audio.
`stream.peek(...)` scores audio without committing it. For faster CPU inference,
`SrotaTurn.from_pretrained(..., quantize="int8")` (scores shift slightly).

Thresholds, benchmarks and limitations: see the [model card](https://huggingface.co/Suraj527/srota-turn).
Training code: [github.com/Jarus77/srota-turn](https://github.com/Jarus77/srota-turn).
Pipecat plugin: [pipecat-srota-turn](https://github.com/Jarus77/pipecat-srota-turn).

Apache-2.0.
