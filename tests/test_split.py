import io
import json
import random
import sys
import tarfile
from pathlib import Path

import pytest

from turnprep import split as sp

CFG = sp.SplitConfig()


def synthetic(seed: int = 0) -> list[sp.Conv]:
    """Task sources: 200 speakers paired at random (one big connected graph); general: 600 speakers."""
    rng = random.Random(seed)
    task = [f"speaker_{i:016x}" for i in range(200)]
    general = [f"{i:032x}" for i in range(600)]
    convs = []
    for i in range(400):
        a, b = rng.sample(task, 2)
        convs.append(sp.Conv(f"session_{i:04d}", rng.choice(sp.TEST_SOURCES), rng.uniform(600, 1500), (a, b)))
    for i in range(1500):
        a, b = rng.sample(general, 2)
        convs.append(sp.Conv(f"g{i:05d}", rng.choice(["oto-141h", "oto-280h"]), rng.uniform(900, 1100), (a, b)))
    return convs


def speakers(convs: list[sp.Conv]) -> set[str]:
    return {s for c in convs for s in c.speakers}


@pytest.mark.unit
def test_held_out_speakers_never_in_train_or_val() -> None:
    splits, info = sp.make_splits(synthetic(), CFG)
    held = set(info["held_out_speakers"]["test"])
    assert held and not held & speakers(splits["train"] + splits["val"])
    assert speakers(splits["test"]) <= held
    val = set(info["held_out_speakers"]["val"])
    assert val and not val & speakers(splits["train"]) and not val & held


@pytest.mark.unit
def test_fractions_and_sources() -> None:
    splits, info = sp.make_splits(synthetic(), CFG)
    assert len(info["held_out_speakers"]["test"]) == round(0.15 * info["test_speaker_pool"])
    assert len(info["held_out_speakers"]["val"]) == round(0.03 * info["val_speaker_pool"])
    assert {c.source for c in splits["test"]} <= set(sp.TEST_SOURCES)
    assert {c.source for c in splits["val"]} <= {"oto-141h", "oto-280h"}
    assert splits["test"] and splits["val"]


@pytest.mark.unit
def test_every_conversation_is_assigned_or_counted_as_dropped() -> None:
    convs = synthetic()
    splits, info = sp.make_splits(convs, CFG)
    n_assigned = sum(len(v) for v in splits.values())
    assert n_assigned + sum(info["dropped"].values()) == len(convs)
    keys = [c.key for v in splits.values() for c in v]
    assert len(keys) == len(set(keys))


@pytest.mark.unit
def test_greedy_growth_drops_fewer_than_random_holdout() -> None:
    convs = synthetic()
    _, info = sp.make_splits(convs, CFG)
    pool = sorted(speakers([c for c in convs if c.source in sp.TEST_SOURCES]))
    rand_held = set(random.Random(0).sample(pool, round(0.15 * len(pool))))
    _, rand_dropped = sp.assign(convs, rand_held, set())
    assert info["dropped"]["mixed_test_train"] < rand_dropped["mixed_test_train"]


@pytest.mark.unit
def test_disjoint_pairs_lose_nothing() -> None:
    # Speakers only ever talk within fixed pairs: whole pairs can be held out with zero drops.
    convs = [sp.Conv(f"s{i}", "oto-task-v2", 1000.0, (f"a{i % 20}", f"b{i % 20}")) for i in range(60)]
    splits, info = sp.make_splits(convs, CFG)
    assert info["dropped"].get("mixed_test_train", 0) == 0
    assert len(info["held_out_speakers"]["test"]) == 6
    assert len(splits["test"]) == 9  # 3 pairs x 3 conversations


@pytest.mark.unit
def test_deterministic_and_seed_dependent() -> None:
    convs = synthetic()
    a = sp.build_manifest(convs, CFG)
    b = sp.build_manifest(list(reversed(convs)), CFG)
    c = sp.build_manifest(convs, sp.SplitConfig(seed=1))
    assert a["test"] == b["test"] and a["val"] == b["val"]
    assert a["test"] != c["test"]


@pytest.mark.unit
def test_missing_ids_and_cross_source_ids() -> None:
    convs = [
        sp.conv_from_meta({"key": "k1", "source": "oto-task-v2", "duration_s": 3600,
                           "speakers": [{"channel": 1, "speaker_id": "speaker_00000000000000aa"},
                                        {"channel": 0, "speaker_id": None}]}),
        sp.Conv("k2", "oto-280h", 1800.0, ("speaker_00000000000000aa", "f" * 32)),
    ]
    assert convs[0].speakers == ("missing:k1:0", "speaker_00000000000000aa")
    diag = sp.id_diagnostics(convs)
    assert diag["shared_ids_between_sources"] == {"oto-280h&oto-task-v2": 1}
    assert diag["id_formats"]["oto-task-v2"] == {"missing": 1, "speaker_hex16": 1}
    # The shared speaker is held out of the task source, so its general-source conversation can't be train.
    splits, info = sp.make_splits(convs, sp.SplitConfig(test_frac=1.0))
    assert splits["train"] == [] and info["dropped"]["mixed_test_train"] == 2


def _write_shard(path: Path, metas: list[dict]) -> None:
    with tarfile.open(path, "w") as tar:
        for m in metas:
            for name, data in ((f"{m['key']}.ch0.flac", b"\0" * 4096), (f"{m['key']}.json", json.dumps(m).encode())):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))


@pytest.mark.unit
def test_cli_reads_json_members_and_writes_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    convs = synthetic()
    for src in ("oto-task-v2", "oto-task-20h", "oto-141h", "oto-280h"):
        (tmp_path / src).mkdir()
        metas = [{"key": c.key, "source": c.source, "duration_s": c.duration_s,
                  "speakers": [{"channel": i, "speaker_id": s} for i, s in enumerate(c.speakers)]}
                 for c in convs if c.source == src]
        _write_shard(tmp_path / src / "shard-000000.tar", metas)
    out = tmp_path / "manifest.json"
    argv = ["split", "--shards", *[str(p) for p in tmp_path.iterdir() if p.is_dir()], "--out", str(out),
            "--workers", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    sp.main()
    manifest = json.loads(out.read_text())
    assert manifest == sp.build_manifest(convs, CFG)
    st = manifest["stats"]
    assert st["conversations_in"] == len(convs)
    assert st["splits"]["train"]["hours"] > st["splits"]["test"]["hours"] > 0
