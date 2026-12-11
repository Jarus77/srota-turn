"""Sharded Qwen3-ASR checkpoints (e.g. Qwen3-ASR-1.7B): only audio-tower shards are read, across files."""
import json

import pytest
import torch
from safetensors.torch import save_file

from turnmodel.encoder import WEIGHT_PREFIX, _audio_shards, _load_audio_weights, _resolve_files


@pytest.mark.unit
def test_sharded_local_dir_reads_audio_tensors_from_every_audio_shard(tmp_path) -> None:
    save_file({f"{WEIGHT_PREFIX}a": torch.ones(2), "thinker.model.x": torch.zeros(1)}, str(tmp_path / "s1.safetensors"))
    save_file({f"{WEIGHT_PREFIX}b": torch.full((3,), 2.0)}, str(tmp_path / "s2.safetensors"))
    save_file({"thinker.lm_head": torch.zeros(1)}, str(tmp_path / "s3.safetensors"))
    weight_map = {f"{WEIGHT_PREFIX}a": "s1.safetensors", "thinker.model.x": "s1.safetensors",
                  f"{WEIGHT_PREFIX}b": "s2.safetensors", "thinker.lm_head": "s3.safetensors"}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (tmp_path / "config.json").write_text("{}")
    config, files = _resolve_files(str(tmp_path))
    assert config.name == "config.json" and [f.name for f in files] == ["s1.safetensors", "s2.safetensors"]
    weights = _load_audio_weights(files)
    assert set(weights) == {"a", "b"} and weights["b"].dtype == torch.float32 and float(weights["b"][0]) == 2.0


@pytest.mark.unit
def test_single_file_dir_and_index_without_audio(tmp_path) -> None:
    save_file({f"{WEIGHT_PREFIX}a": torch.ones(1)}, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text("{}")
    _, files = _resolve_files(str(tmp_path))
    assert [f.name for f in files] == ["model.safetensors"] and set(_load_audio_weights(files[0])) == {"a"}
    idx = tmp_path / "idx.json"
    idx.write_text(json.dumps({"weight_map": {"thinker.lm_head": "x.safetensors"}}))
    with pytest.raises(KeyError):
        _audio_shards(idx)
