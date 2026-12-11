# Srota-Turn: technical details

The model card is kept short; this page has everything else: architecture, training data and procedure, the full evaluation against TurnBench v2 baselines and on our held-out sets, limitations, licence, citation and acknowledgements.

## 🧬 Srota model family

| Model | Task |
|---|---|
| **[Srota-Turn](https://huggingface.co/Suraj527/srota-turn)** (this model) | Turn-taking for voice agents: end of turn, backchannel, barge-in |
| [Srota](https://huggingface.co/moorlee/qwen3-asr-0.6b-hinglish) | Hinglish speech recognition |

## ℹ️ What is Srota-Turn?

Most voice agents decide when to reply with a silence timer: wait 500–800 ms after the user stops, then speak. That is slow when the user is clearly done and too fast when they are only pausing to think. Barge-in is usually any sound on the user's side, so a polite "yeah" or a cough cuts the agent off.

Srota-Turn replaces both rules with a small audio model trained on more than 1,300 hours of real two-person conversation. It takes two audio channels (user and agent, or any two speakers) and outputs, for each speaker, every 80 ms:

- **`eot`**: the probability that this speaker's turn is ending (the other side should take over), as opposed to a pause within the turn;
- **`int`**: when this speaker starts talking over the other, the probability that it is a real interruption (they want the floor), as opposed to a backchannel ("mm-hm", "right", a laugh).

It is ~200M parameters (the ~186M audio encoder of Qwen3-ASR-0.6B, made causal, plus a ~13M fusion transformer and heads) and processes an hour of two-channel audio in about two seconds on one L40S GPU.

**Project.** Built by the team behind [susrota.com](https://www.susrota.com/). Srota-Turn is a research release; it is not yet running in a product.

## ✨ Highlights

- **Above the TurnBench v2 standard baselines on end of turn:** 0.866 AUC at +200 ms on dev with the official scorer, vs 0.822 for Voice Activity Projection, the strongest baseline, and 0.718 for silence and overlap cues alone. On interruption vs backchannel it is level with the best baselines (0.806 vs 0.812 / 0.801). (Test-split entry submitted; score pending.)
- **Better interruption detection.** The second training run (redefined interruption/backchannel labels, Open Yap data, non-speech negatives, longer training; not ablated separately) lifted interruption AUC on TurnBench dev from 0.746 to 0.806. On our own held-out sets the interruption gain is small and not statistically significant.
- **Holds up on phone-quality audio.** Trained with telephone-band, packet-loss and noise augmentation; on simulated 8 kHz calls it keeps most of its accuracy (0.79 / 0.79 AUC). The simulation uses the same kind of processing as the training augmentation, so real phone lines may be harder.
- **Causal by construction.** The encoder runs in 1.04 s chunks with no lookahead; tests check that changing future audio never changes past outputs.
- **Commercially usable.** Apache-2.0 weights; trained only on data whose licences allow commercial model release (otoSpeech, CC BY 4.0; Open Yap 1K under its data use agreement). No benchmark audio in training, no synthetic TTS speech.

## 📊 Results

### TurnBench v2: against the standard baselines

<div align="center">
  <img src="https://huggingface.co/Suraj527/srota-turn/resolve/main/assets/srota_turn_vs_baselines.png" alt="Srota-Turn vs TurnBench v2 standard baselines, AUC at +200 ms" width="100%"/>
</div>

[TurnBench v2](https://github.com/SesameAILabs/turnbench) reads each model's per-frame probabilities at hidden decision points in two-person conversations: 200 ms after a speaker stops (did the turn end, or is it a pause?) and 200 ms after an overlap starts (real interruption, or a backchannel?). AUC 0.5 is chance.

| System | What it is | End of turn | Interruption vs backchannel |
|---|---|---:|---:|
| **Srota-Turn** (test) | this model, 200M, Apache-2.0 | **0.894** | **0.831** |
| Voice Activity Projection | VAP, fine-tuned on oto conversation data | 0.822 | 0.801 |
| ESPnet turn-taking (per channel) | ESPnet toolkit model, each channel scored separately | 0.815 | 0.705 |
| Mimi endpointer | endpointer on Kyutai's Mimi codec | 0.801 | 0.678 |
| ESPnet turn-taking | ESPnet toolkit model | 0.786 | 0.769 |
| WavLM-large anchor | benchmark baseline on WavLM-large features | 0.723 | 0.812 |
| WavLM-large causal | causal baseline on WavLM-large features | 0.719 | 0.703 |
| VAD + logistic (floor) | silence and overlap cues only, no turn-taking model | 0.718 | 0.745 |
| WavLM-base causal | causal baseline on WavLM-base features | 0.698 | 0.780 |
| Kyutai semantic VAD | Kyutai's semantic end-of-turn detector | 0.694 | 0.545 |
| Smart Turn v3 | single-utterance end-of-turn classifier | 0.502 | 0.601 |

All rows are the benchmark's **published test-split scores** (Srota-Turn's computed by the TurnBench team from our submission; on the dev split it scores 0.866 / 0.806). To check that dev and test are comparable, we re-ran two of the baselines on dev with the benchmark's own code: both came within 0.01 of their test scores (VAD + logistic 0.726 / 0.754 on dev vs 0.718 / 0.745 on test; Smart Turn v3 0.504 / 0.605 vs 0.502 / 0.601).

In plain terms: 200 ms after a speaker goes quiet, Srota-Turn calls "finished vs just pausing" correctly about 79% of the time (balanced accuracy at the best-on-dev threshold), against about 66% for silence and overlap cues alone. Smart Turn v3 is built to judge one user utterance at a time rather than a two-speaker conversation, so this benchmark is outside what it was designed for.

The leaderboard also lists external submissions. On end of turn Srota-Turn placed third of 15 at listing; the two above it (VAP-2, 0.903, and Kuroko-2, 0.899) do not release weights under an open licence. On interruption it placed fifth.

### Our held-out sets, and each training stage

<div align="center">
  <img src="https://huggingface.co/Suraj527/srota-turn/resolve/main/assets/srota_turn_stages.png" alt="AUC of each training stage on TurnBench v2 dev and our held-out sets" width="95%"/>
</div>

<p align="center"><em>AUC at +200 ms on TurnBench v2 dev (official scorer) and our held-out speakers (clean and phone quality), for a voice-activity baseline, the pilot model, the released model and a second stage that was not shipped. Higher is better.</em></p>

| Set | Voice-activity baseline | Pilot | **Srota-Turn** |
|---|---:|---:|---:|
| TurnBench v2 dev, end of turn | 0.648 | 0.864 | **0.866** |
| TurnBench v2 dev, interruption vs backchannel | 0.712 | 0.746 | **0.806** |
| Held-out speakers (17 conversations, 6.7 h), end of turn | 0.575 | 0.810 | **0.825** (0.804–0.845) |
| Held-out speakers, interruption vs backchannel | 0.533 | 0.797 | **0.808** (0.765–0.851) |
| Held-out, phone quality, end of turn | 0.489 | 0.775 | **0.794** (0.774–0.817) |
| Held-out, phone quality, interruption vs backchannel | 0.548 | 0.773 | **0.788** (0.747–0.831) |

Brackets: 95% conversation-level bootstrap intervals. Balanced accuracy on TurnBench dev is 0.79 (end of turn) and 0.75 (interruption) at the thresholds that maximise it on dev itself (the benchmark's rule; optimistic for dev). The voice-activity baseline in this table is our own simple detector; it is not the leaderboard's "VAD + logistic" system.

## 🚀 Quickstart

Install the package straight from this repository (it pulls `torch`, `numpy`, `soxr`, `safetensors` and `huggingface_hub`):

```bash
pip install srota-turn soundfile      # Pipecat plugin: pip install pipecat-srota-turn
```

```python
import soundfile as sf
from srota_turn import SrotaTurn

model = SrotaTurn.from_pretrained("Suraj527/srota-turn")   # CUDA if available, else CPU

# Stereo recording: left = user, right = agent (any sample rate; resampled to 16 kHz)
audio, sr = sf.read("call.wav", dtype="float32", always_2d=True)
ch_b = audio[:, 1] if audio.shape[1] > 1 else None    # None = no agent channel
out = model.predict(audio[:, 0], ch_b, sample_rate=sr)

out.fps        # 12.5 frames per second
out.times      # [T] end time of each frame, in seconds
out.eot        # [2, T] P(this speaker's turn is ending), row 0 = user, row 1 = agent
out.int        # [2, T] P(this speaker's overlap is a real interruption, not a backchannel)
out.user_eot   # shortcut for out.eot[0]
```

**In a voice agent:** read `user_eot` at the frame ~200 ms after the user stops speaking and start the reply when it crosses a threshold. On TurnBench dev the best balanced accuracy is at **0.31** for `eot` and **0.22** for `int`; good starting points, best re-tuned on a few of your own calls. While the agent is speaking, read `user_int` after the user starts talking: above the threshold, stop the agent; below it, treat the sound as a backchannel and keep going.

- Outputs are causal: frame *k* uses only audio up to `out.times[k]`.
- **Live use: stream.** `stream = model.stream()` per call, then `out = stream.push(user_chunk, agent_chunk)` as audio arrives (any chunk sizes; `sample_rate=` for non-16 kHz input). Each push returns the frames it completed, and `out.user_eot[-1]` is the latest reading. The stream caches the network's state, so a new frame costs one small step instead of re-running ~20 s of audio. On an Apple M1 CPU (4 threads) a step takes about 65 ms whether it covers 80 or 160 ms of audio, against 0.6–1.4 s to re-score a window. The scores are exactly `predict`'s on the same audio. `stream.peek(...)` scores audio without committing it, for the newest frames whose agent audio may still change.
- **Faster on CPU: int8.** `SrotaTurn.from_pretrained(..., quantize="int8")` stores every linear layer's weights in 8 bits: a streaming step drops to about 30–40 ms on the same M1. TurnBench v2 dev is unchanged within noise (end of turn AUC 0.866 at +200 ms, same as float; interruption 0.804 vs 0.806; per-frame scores move by 0.011 on average).
- `predict` processes whole recordings in overlapping 20 s windows; bf16 autocast is used on CUDA (that is how the benchmark numbers were produced); CPU runs in float32.
- Only the user's side recorded? Pass `None` as the second channel and the agent side is treated as silence. (Both speakers mixed into one channel is not supported.)

Full example: [`examples/quickstart.py`](https://huggingface.co/Suraj527/srota-turn/blob/main/examples/quickstart.py).

## 🎯 Intended use & limitations of use

**Intended use**

- Deciding when a voice agent should start speaking (end-of-turn detection) instead of, or on top of, a fixed silence timer.
- Deciding whether user speech during the agent's turn should stop the agent (interruption) or be ignored (backchannel, laugh, cough).
- Research on turn-taking and full-duplex dialogue.

**Out of scope / not recommended**

- Languages other than English (trained on English only).
- Many-party meetings: the model expects two speakers on two channels.
- Safety-critical decisions without a fallback (e.g. a silence timer as a backstop).

## 📚 Training data

All training data is real two-person conversation with each speaker on its own channel:

| Corpus | Licence | Hours used for training |
|---|---|---:|
| [otoSpeech full-duplex 280h](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-280h) | CC BY 4.0 | 229 |
| [otoSpeech full-duplex 141h](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-processed-141h) | CC BY 4.0 | 141 |
| [otoSpeech task-oriented 20h](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-task-oriented-20h) and [v2](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-task-oriented-v2) | CC BY 4.0 | 25 |
| Open Yap 1K | Data use agreement v1 (allows training and releasing models; the audio is not redistributed) | 966 |
| **Total** | | **≈1,360** |

Validation and test sets use held-out speakers: no speaker in them appears in training. The test set is task-oriented calls (17 conversations, 10 speakers).

**TurnBench.** TurnBench audio is licensed non-commercially and was never used for training. Its dev scores informed the choice between training stages and the thresholds quoted above. TurnBench was recorded by otoearth, the same provider as our otoSpeech training data, so we checked for overlap: an audio-fingerprint search of all 116 test and 38 dev conversations against all otoSpeech training audio (834 channel-hours) found no shared recordings. Speakers may still overlap, which we cannot check. Open Yap is an unrelated corpus.

**Labels.** Voice activity per channel comes from Silero VAD. Turn events are derived from it: a *shift* when the floor changes after a pause, a *hold* when the same speaker continues; an *interruption* when the overlapping speaker talks for at least 1 s within the first 2 s and either outlasts the other speaker or keeps going for more than 2 s (the interrupted speaker need not stop); a *backchannel* when the overlap is at most 2 s, the original speaker resumes within 0.5 s, and the backchanneler does not take the floor right after. Short non-speech bursts (laughs, breaths, noise) are injected as extra negatives so the interruption head does not fire on any sound.

**Augmentation.** Telephone band-pass with 8 kHz G.711 round trips (half the examples), wideband codec emulation, bursty packet loss (up to 10%), background and babble noise at 5–30 dB SNR, reverberation, gain changes from −12 to +6 dB, random channel swaps, and muting one channel's audio in 30% of the examples.

## 🧠 Training procedure

| Setting | Value |
|---|---|
| Encoder | Qwen3-ASR-0.6B audio encoder (AuT, ~186M), converted to causal 1.04 s chunks with 8.3 s of left context |
| Fusion | 4-layer transformer, d=512, 8 heads, rotary positions, 20 s causal attention window; both channels' features interleaved |
| Heads | per channel `eot` and `int` (binary), plus a voice-activity-projection head (future activity of both speakers over 2 s) as an auxiliary task |
| Parameters | 199.8M, all trained (the encoder is fine-tuned, not frozen) |
| Optimizer | AdamW; learning rate 2e-5 encoder, 3e-4 fusion/heads; 1,000 warm-up steps, cosine decay |
| Batch | 64 crops of 20 s, bf16 |
| Steps | pilot 4,000 steps on otoSpeech, then 20,000 steps on otoSpeech + Open Yap; released checkpoint: step 15,000 of the second run |
| Hardware | 1× NVIDIA L40S; ~7.5 h of training for the shipped model |

<div align="center">
  <img src="https://huggingface.co/Suraj527/srota-turn/resolve/main/assets/srota_turn_training_curves.png" alt="Training and validation loss, and validation AUC over training" width="95%"/>
</div>

<p align="center"><em>Second training run. Validation loss bottoms out around step 13,000 while training loss keeps falling; the released checkpoint is step 15,000, chosen among the retained checkpoints (kept every 5,000 steps) as the one nearest the validation-loss minimum.</em></p>

**Did each stage help?** Every stage was scored against the previous one on the same sets with paired conversation-bootstrap intervals. The second run beat the pilot significantly on end of turn on every held-out set and on interruption on validation, and raised TurnBench dev interruption AUC from 0.746 to 0.806. A third stage that mixed in single-speaker end-of-utterance clips did not help (TurnBench dev +0.003 end of turn and +0.002 interruption, held-out sets slightly worse), so it was not shipped.

## 📈 Evaluation

**TurnBench v2** scores per-frame probabilities at hidden decision points: for end of turn, 200 ms after a speaker stops (shift vs hold); for interruption, 200 ms after an overlap starts (interruption vs backchannel). We ran the model over each whole conversation in 20 s windows with 10 s of warm-up and scored the files with the benchmark's official scorer. The same files pass `turnbench.v2.check`.

**Held-out sets** use the same decision-point protocol on our own test conversations, with labels from the definitions above, scored over whole conversations. The phone-quality set passes both channels through pink noise at 20 dB SNR, 300–3400 Hz band-pass, an 8 kHz G.711 round trip and 2% bursty packet loss.

## ⚠️ Limitations & biases

- **English only.** Accents and dialects that are rare in the training corpora may score lower.
- **Two speakers, two channels.** A mixed mono recording of both speakers is not supported.
- **Labels come from voice activity, not human annotation.** Interruption and backchannel follow rule-based definitions; borderline cases (a long "yeah, yeah" or a short real interruption) are where the model is least reliable.
- **Small test set.** Our own test set is 17 conversations; its intervals are wide, especially for interruption.
- **Agent-side endpointing on single-speaker clips is not measured.** All numbers are on two-person conversations.
- **TurnBench dev is not test.** Until the test score is published, compare against the leaderboard with care.
- **Single seed, single configuration.** No hyperparameter search was run.

## 📬 Contact

Questions, feedback, or want Srota-Turn tuned for your agent? Email **surajprasad8977@gmail.com**.

## 📄 License

**Apache-2.0.** You may use, modify and redistribute the weights, including commercially. The encoder weights derive from Qwen3-ASR-0.6B (Apache-2.0).

Training data: otoSpeech corpora are CC BY 4.0 (attribution: otoearth). Open Yap 1K was used under its data use agreement, which permits training and distributing models; its audio is not included or redistributed here.

**Demo video audio.** The real-caller recordings in the launch video come from the Cekura real-caller benchmark (benchmarks.cekura.ai), licensed CC BY 4.0. The voice agent in those recordings is not named.

## 📝 Citation

```bibtex
@misc{srotaturn2026,
  title  = {Srota-Turn: a causal turn-taking model for voice agents},
  author = {Suraj Prasad},
  year   = {2026},
  url    = {https://huggingface.co/Suraj527/srota-turn}
}

@article{shi2026qwen3asr,
  title  = {Qwen3-ASR Technical Report},
  author = {Shi, Xian and Wang, Xiong and Guo, Zhifang and Wang, Yongqi and
            Zhang, Pei and Zhang, Xinyu and Guo, Zishan and Hao, Hongkun and
            Xi, Yu and Yang, Baosong and Xu, Jin and Zhou, Jingren and
            Lin, Junyang},
  year   = {2026},
  url    = {https://arxiv.org/abs/2601.21337}
}

@inproceedings{ekstedt2022vap,
  title     = {Voice Activity Projection: Self-supervised Learning of Turn-taking Events},
  author    = {Ekstedt, Erik and Skantze, Gabriel},
  booktitle = {Proc. Interspeech 2022},
  year      = {2022}
}
```

## 🙏 Acknowledgements

We thank the **Qwen team** for Qwen3-ASR-0.6B, whose audio encoder Srota-Turn builds on; **otoearth** for the otoSpeech full-duplex corpora; the creators of **Open Yap 1K**; and **Sesame AI Labs** and **Gabriel Skantze** for TurnBench v2 and its decision-point protocol. The auxiliary voice-activity-projection objective follows Ekstedt & Skantze's VAP.
