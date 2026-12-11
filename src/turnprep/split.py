"""Speaker-disjoint train / val / test manifests for prepared two-channel shards.

Test: ~15% of the speakers of the phone-quality task sources (oto-task-20h, oto-task-v2) are held
out. A conversation goes to test only if *all* its speakers are held out; a conversation mixing a
held-out and a non-held-out speaker is dropped (from any source), so no held-out speaker is ever
heard in training. Val: ~3% of the remaining speakers of the general sources, same rule.

Held-out speakers are chosen by greedy cluster growth on the speaker graph (edge = conversation),
seeded and deterministic: starting from a random speaker, repeatedly add the neighbour that removes
the most cut conversations; repeat from --restarts seed speakers and keep the set with the best
(held-out hours - drop_penalty * dropped hours). This keeps conversation partners together, which a
plain random 15% of speakers would not (with random pairing it would drop ~25% of conversations).

Only the .json members of the shards are read (tar headers are walked, audio is skipped).

    python -m turnprep.split --shards /data/prepared/oto-* --out manifest.json
"""
import argparse
import json
import logging
import random
import re
import tarfile
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

log = logging.getLogger("split")

TEST_SOURCES = ("oto-task-20h", "oto-task-v2")
ID_PATTERNS = {"hex32": re.compile(r"[0-9a-f]{32}"), "speaker_hex16": re.compile(r"speaker_[0-9a-f]{16}")}


@dataclass(frozen=True)
class Conv:
    key: str
    source: str
    duration_s: float
    speakers: tuple[str, ...]  # one id per channel; a missing id becomes a unique "missing:<key>:<ch>"


@dataclass(frozen=True)
class SplitConfig:
    test_frac: float = 0.15
    val_frac: float = 0.03
    seed: int = 0
    restarts: int = 32  # greedy restarts from different seed speakers; the best-scoring one is kept
    drop_penalty: float = 0.5  # score = held-out hours - drop_penalty * dropped hours
    test_sources: tuple[str, ...] = TEST_SOURCES


# ---------------------------------------------------------------- reading

def conv_from_meta(meta: dict, fallback_source: str = "") -> Conv:
    key = meta["key"]
    ids = []
    for i, s in enumerate(sorted(meta.get("speakers") or [], key=lambda s: s.get("channel") or 0)):
        sid = s.get("speaker_id")
        ids.append(str(sid) if sid else f"missing:{key}:{s.get('channel', i)}")
    return Conv(key, meta.get("source") or fallback_source, float(meta.get("duration_s") or 0.0), tuple(ids))


def read_shard_meta(tar_path: Path) -> list[Conv]:
    """Read only the K.json members of one shard (random-access tar: audio members are seeked over)."""
    out = []
    with tarfile.open(tar_path, "r:") as tar:
        for m in tar:
            if m.isfile() and m.name.endswith(".json"):
                out.append(conv_from_meta(json.loads(tar.extractfile(m).read()), tar_path.parent.name))
    return out


def read_all(dirs: Iterable[Path], workers: int) -> list[Conv]:
    shards = sorted({p for d in dirs for p in (d.rglob("*.tar") if d.is_dir() else [d])})
    if not shards:
        raise SystemExit(f"no .tar shards under {list(dirs)}")
    with ProcessPoolExecutor(workers) as pool:
        convs = [c for batch in pool.map(read_shard_meta, shards) for c in batch]
    log.info("read %d conversations from %d shards", len(convs), len(shards))
    return convs


def dedupe(convs: list[Conv]) -> tuple[list[Conv], int]:
    seen: dict[str, Conv] = {}
    for c in convs:
        seen.setdefault(c.key, c)
    return sorted(seen.values(), key=lambda c: (c.source, c.key)), len(convs) - len(seen)


# ---------------------------------------------------------------- speaker selection

def speaker_graph(convs: Iterable[Conv]) -> dict[str, Counter]:
    adj: dict[str, Counter] = defaultdict(Counter)
    for c in convs:
        for s in c.speakers:
            adj[s]  # register speakers with no partner too
        for a, b in combinations(sorted(set(c.speakers)), 2):
            adj[a][b] += 1
            adj[b][a] += 1
    return adj


def grow_holdout(adj: dict[str, Counter], eligible: set[str], target: int, rng: random.Random) -> set[str]:
    """Greedy min-cut cluster growth over `eligible` speakers until `target` speakers are held out."""
    rank = {s: i for i, s in enumerate(rng.sample(sorted(eligible), len(eligible)))}
    held: set[str] = set()
    links: Counter = Counter()  # conversations linking a candidate to the held-out set
    while len(held) < min(target, len(eligible)):
        frontier = [s for s in links if s not in held and s in eligible]
        if frontier:  # adding s turns links[s] cut edges internal and cuts its other edges
            pick = min(frontier, key=lambda s: (sum(adj[s].values()) - 2 * links[s], rank[s]))
        else:
            pick = min(eligible - held, key=rank.__getitem__)
        held.add(pick)
        for n, w in adj[pick].items():
            links[n] += w
    return held


def holdout_score(convs: Iterable[Conv], held: set[str], drop_penalty: float) -> float:
    """Hours fully held out minus `drop_penalty` x hours lost to mixed held-out/other conversations."""
    kept = dropped = 0.0
    for c in convs:
        spk = set(c.speakers)
        if spk <= held:
            kept += c.duration_s
        elif spk & held:
            dropped += c.duration_s
    return kept - drop_penalty * dropped


def best_holdout(convs: list[Conv], eligible: set[str], frac: float, cfg: SplitConfig, tag: str) -> set[str]:
    """Run grow_holdout from `restarts` seeded starts; keep the most hours held out per hour dropped."""
    adj, target = speaker_graph(convs), round(frac * len(eligible))
    tries = [grow_holdout(adj, eligible, target, random.Random(f"{tag}:{cfg.seed}:{i}")) for i in range(cfg.restarts)]
    scores = [holdout_score(convs, h, cfg.drop_penalty) for h in tries]
    best = max(range(len(tries)), key=lambda i: (scores[i], -i))
    log.info("%s: %d/%d speakers held out, best of %d restarts (score %.2f h)", tag, len(tries[best]),
             len(eligible), cfg.restarts, scores[best] / 3600)
    return tries[best]


def assign(convs: list[Conv], test_spk: set[str], val_spk: set[str]) -> tuple[dict[str, list[Conv]], Counter]:
    splits: dict[str, list[Conv]] = {"train": [], "val": [], "test": []}
    dropped: Counter = Counter()
    for c in convs:
        spk = set(c.speakers)
        if spk & test_spk:
            if spk <= test_spk:
                splits["test"].append(c)
            else:
                dropped["mixed_test_train"] += 1
        elif spk & val_spk:
            if spk <= val_spk:
                splits["val"].append(c)
            else:
                dropped["mixed_val_train"] += 1
        else:
            splits["train"].append(c)
    return splits, dropped


def make_splits(convs: list[Conv], cfg: SplitConfig) -> tuple[dict[str, list[Conv]], dict]:
    test_src = [c for c in convs if c.source in cfg.test_sources]
    test_pool = {s for c in test_src for s in c.speakers if not s.startswith("missing:")}
    test_spk = best_holdout(convs, test_pool, cfg.test_frac, cfg, "test")

    general = [c for c in convs if c.source not in cfg.test_sources and not set(c.speakers) & test_spk]
    val_pool = {s for c in general for s in c.speakers if not s.startswith("missing:")}
    val_spk = best_holdout(general, val_pool, cfg.val_frac, cfg, "val")

    splits, dropped = assign(convs, test_spk, val_spk)
    check_disjoint(splits)
    info = {"test_speaker_pool": len(test_pool), "val_speaker_pool": len(val_pool), "dropped": dict(dropped),
            "held_out_speakers": {"test": sorted(test_spk), "val": sorted(val_spk)}}
    return splits, info


def check_disjoint(splits: dict[str, list[Conv]]) -> None:
    spk = {name: {s for c in cs for s in c.speakers} for name, cs in splits.items()}
    for a, b in combinations(spk, 2):
        if spk[a] & spk[b]:
            raise AssertionError(f"speakers shared between {a} and {b}: {sorted(spk[a] & spk[b])[:5]}")


# ---------------------------------------------------------------- stats

def id_format(sid: str) -> str:
    if sid.startswith("missing:"):
        return "missing"
    return next((name for name, pat in ID_PATTERNS.items() if pat.fullmatch(sid)), "other")


def id_diagnostics(convs: list[Conv]) -> dict:
    """Per-source id formats and cross-source shared ids: are speaker ids comparable across sources?"""
    by_src: dict[str, set[str]] = defaultdict(set)
    for c in convs:
        by_src[c.source].update(c.speakers)
    formats = {src: dict(Counter(id_format(s) for s in ids)) for src, ids in sorted(by_src.items())}
    shared = {f"{a}&{b}": len(by_src[a] & by_src[b]) for a, b in combinations(sorted(by_src), 2)}
    return {"speakers_per_source": {s: len(v) for s, v in sorted(by_src.items())},
            "id_formats": formats, "shared_ids_between_sources": shared}


def split_stats(splits: dict[str, list[Conv]]) -> dict:
    out = {}
    for name, cs in splits.items():
        per_src: dict[str, dict] = defaultdict(lambda: {"conversations": 0, "hours": 0.0})
        for c in cs:
            per_src[c.source]["conversations"] += 1
            per_src[c.source]["hours"] += c.duration_s / 3600
        out[name] = {"conversations": len(cs), "hours": round(sum(c.duration_s for c in cs) / 3600, 2),
                     "speakers": len({s for c in cs for s in c.speakers}),
                     "by_source": {s: {**v, "hours": round(v["hours"], 2)} for s, v in sorted(per_src.items())}}
    return out


def build_manifest(convs: list[Conv], cfg: SplitConfig) -> dict:
    convs, n_dup = dedupe(convs)
    splits, info = make_splits(convs, cfg)
    stats = {"config": {**asdict(cfg), "test_sources": list(cfg.test_sources)},
             "conversations_in": len(convs), "duplicate_keys_skipped": n_dup,
             "hours_in": round(sum(c.duration_s for c in convs) / 3600, 2),
             "missing_speaker_ids": sum(s.startswith("missing:") for c in convs for s in c.speakers),
             "test_speaker_pool": info["test_speaker_pool"], "val_speaker_pool": info["val_speaker_pool"],
             "dropped": info["dropped"], "splits": split_stats(splits), "speaker_ids": id_diagnostics(convs)}
    return {**{name: [c.key for c in cs] for name, cs in splits.items()},
            "held_out_speakers": info["held_out_speakers"], "stats": stats}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", type=Path, nargs="+", required=True, help="dirs (or .tar files) of prepared shards")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--test-frac", type=float, default=SplitConfig.test_frac)
    ap.add_argument("--val-frac", type=float, default=SplitConfig.val_frac)
    ap.add_argument("--seed", type=int, default=SplitConfig.seed)
    ap.add_argument("--restarts", type=int, default=SplitConfig.restarts)
    ap.add_argument("--drop-penalty", type=float, default=SplitConfig.drop_penalty)
    ap.add_argument("--test-sources", nargs="+", default=list(TEST_SOURCES))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = SplitConfig(args.test_frac, args.val_frac, args.seed, args.restarts, args.drop_penalty,
                      tuple(args.test_sources))
    manifest = build_manifest(read_all(args.shards, args.workers), cfg)
    args.out.write_text(json.dumps(manifest, indent=2))
    st = manifest["stats"]
    for name, s in st["splits"].items():
        log.info("%-5s %5d conversations %7.2f h %4d speakers", name, s["conversations"], s["hours"], s["speakers"])
    log.info("dropped %s; id formats %s; shared ids %s -> %s", st["dropped"], st["speaker_ids"]["id_formats"],
             st["speaker_ids"]["shared_ids_between_sources"], args.out)


if __name__ == "__main__":
    main()
