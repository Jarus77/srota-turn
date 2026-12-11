# Srota-Turn: training recipe and code

Srota-Turn is a causal turn-taking model for voice agents. It listens to both sides of a call (caller
and agent, one channel each) and, every 80 ms, gives each speaker two probabilities: is their turn
ending, and is their overlap a real interruption or just a backchannel ("mm-hm")?

- **Weights and model card:** [huggingface.co/Suraj527/srota-turn](https://huggingface.co/Suraj527/srota-turn) (Apache-2.0)
- **Pipecat plugin:** [github.com/Jarus77/pipecat-srota-turn](https://github.com/Jarus77/pipecat-srota-turn)
- **TurnBench v2 (hidden test set):** end-of-turn AUC 0.894 at +200 ms (#3 of 15 at submission, the
  highest with openly licensed weights); interruption AUC 0.831.

This repository is everything used to build it: data preparation, labels, training, evaluation, the
AWS job scripts, and the inference package. The full write-up (data, labels, augmentation, training
procedure, evaluation, limitations) is in [docs/TECHNICAL.md](docs/TECHNICAL.md).

## Layout

| Path | What |
|---|---|
| `src/turnprep/` | Download and prepare two-channel corpora: voice activity (Silero), turn events (shift/hold, interruption/backchannel), shards, speaker-disjoint splits, leak check |
| `src/turnmodel/` | Causal encoder (Qwen3-ASR-0.6B audio tower made causal), two-channel fusion transformer, losses, data loader with augmentation, training loop, evaluation, TurnBench v2 harness, release export |
| `configs/` | Training runs: `pilot` -> `stage1-v2` (the shipped model, step 15,000) -> `stage2` (tried, not shipped) |
| `infra/` | One-shot EC2 jobs (prep, train, eval, TurnBench submission) driven by `infra/launch.sh` |
| `srota-turn/` | The `srota_turn` inference package (`pip install srota-turn`): `predict` for recordings, `stream` for live calls |
| `tests/` | Unit and integration tests (`pytest`) |

## Reproducing the model

1. **Install:** `pip install -e ".[dev,train]"` (Python 3.11+).
2. **Data.** `turnprep-download` fetches the otoSpeech full-duplex corpora (CC BY 4.0) from Hugging Face
   to S3; `turnprep-twochannel` prepares them. Open Yap 1K is distributed under a data use agreement, so you need your
   own delivery (`turnprep-openyap`, `infra/prep_openyap_job.sh` with `OPENYAP_DELIVERY` set). Then
   build the speaker-disjoint split (`python -m turnprep.split`, `turnprep-split-openyap`).
3. **Train.** `turnmodel-train --config configs/pilot.json`, then `configs/stage1-v2.json` initialised
   from the pilot. Replace the `s3://turnmodel-data-<ACCOUNT_ID>-<REGION>/...` paths with your own
   checkpoint locations. The shipped run took ~7.5 h on one NVIDIA L40S.
4. **Evaluate.** `python -m turnmodel.evaluate` for the held-out sets and
   `python -m turnmodel.turnbench_eval --predictor turnmodel --checkpoint <ckpt> --split dev --out runs/x`
   for TurnBench v2 dev with the official scorer.
5. **Export.** `python -m turnmodel.release_export` writes `config.json` + `model.safetensors` for `srota_turn`.

On AWS: `infra/setup.sh` creates the bucket and instance role once; `infra/launch.sh <job>` packages the
code and runs a job (`download`, `prep`, `train:<config>`, `eval:<ckpt>`, ...) on a fresh instance.

## Data and licences

- Code: Apache-2.0 ([LICENSE](LICENSE)). Encoder weights derive from Qwen3-ASR-0.6B (Apache-2.0).
- No audio is included here. Open Yap 1K may not be redistributed; TurnBench v2 audio is licensed for
  non-commercial evaluation only and was never trained on (the code only scores against it).

## Tests

```bash
pytest tests                 # training code
pytest srota-turn/tests      # inference package (streaming must equal predict exactly)
```

Some integration tests read local sample shards (`TURNPREP_SAMPLE_DIR`) and skip without them.

Built by [Srota](https://www.susrota.com/).
