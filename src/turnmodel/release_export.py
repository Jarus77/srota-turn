"""Export a training checkpoint as release files: model.safetensors + config.json (CPU; run on EC2, not a laptop).

    python -m turnmodel.release_export s3://bucket/runs/<run>/ckpt/step-0015000.pt OUT_DIR

config.json holds everything the standalone inference package needs to rebuild the network without
downloading the base model: the Qwen3-ASR audio-encoder config, the encoder's causal left context and the
fusion config. Weights stay float32 (the training dtype; inference casts as it likes).
"""
import argparse
import dataclasses
import hashlib
import json
import logging
from pathlib import Path

import torch
from safetensors.torch import save_file

from turnmodel.infer import config_from_dict, fetch, read_checkpoint

log = logging.getLogger(__name__)
FORMAT_VERSION = 1


def export(src: str, out: Path) -> dict:
    from huggingface_hub import hf_hub_download
    from turnmodel.encoder import _audio_config

    weights, cfg_dict, step = read_checkpoint(fetch(src))
    cfg = config_from_dict(cfg_dict)
    tensors = {k: v.detach().to(torch.float32).contiguous().clone() for k, v in weights.items()}
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    encoder_config = _audio_config(Path(hf_hub_download(cfg.encoder, "config.json")))
    config = {
        "format_version": FORMAT_VERSION,
        "architecture": "srota-turn",
        "base_encoder": cfg.encoder,
        "encoder_config": encoder_config,
        "encoder_left_context_frames": cfg.encoder_left_context_frames,
        "fusion": dataclasses.asdict(cfg.fusion),
        "fps": 12.5,
        "sample_rate": 16000,
        "training_step": step,
        "n_parameters": int(sum(t.numel() for t in tensors.values())),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    digest = hashlib.sha256((out / "model.safetensors").read_bytes()).hexdigest()
    log.info("exported %s (step %s, %d tensors, %d params, sha256 %s)", src, step, len(tensors),
             config["n_parameters"], digest)
    return {**config, "sha256": digest}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    info = export(args.src, args.out)
    print(json.dumps({k: v for k, v in info.items() if k != "encoder_config"}))


if __name__ == "__main__":
    main()
