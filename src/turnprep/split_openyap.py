"""Speaker-disjoint Open Yap train/val split, merged with the existing oto manifest into a new manifest.

Val = ~val_frac of Open Yap hours, made of whole connected components of the speaker graph (edge =
conversation), so no val speaker, nor anyone who ever talked to one, is heard in training and nothing is
dropped. If the graph has no component mix close to the target (e.g. one giant component), it falls back to
turnprep.split's greedy min-cut growth, dropping the few conversations that mix val and train speakers.
Every chunk of a conversation follows the conversation; segments of one source conversation share speakers,
so they land together; overlapping segments of the same source are kept once. Open Yap gets no test split.
The oto train/val/test keys are copied unchanged.

    python -m turnprep.split_openyap --records /scratch/prepared/openyap/conversations.jsonl \\
        --base-split /scratch/data/split.json --out /scratch/data/split-v2.json
"""
import argparse
import json
import logging
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from turnprep.split import Conv, SplitConfig, best_holdout, check_disjoint

log = logging.getLogger("split_openyap")
SOURCE = "openyap"


@dataclass(frozen=True)
class OpenYapSplitConfig:
    val_frac: float = 0.03  # of hours
    seed: int = 0
    tol: float = 0.25  # accept held-out hours within (1 - tol, 1 + tol) x target


def read_records(path: Path) -> list[dict]:
    recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return list({r["conversation_id"]: r for r in recs}.values())


def dedupe_segments(records: list[dict]) -> tuple[list[dict], int]:
    """Drop segments overlapping an earlier kept segment of the same source conversation."""
    kept, dropped, spans = [], 0, {}
    order = sorted(records, key=lambda r: (str((r.get("segment") or {}).get("source_conversation_id")),
                                           (r.get("segment") or {}).get("segment_start_seconds") or 0.0,
                                           r["conversation_id"]))
    for r in order:
        seg = r.get("segment") or {}
        src, s, e = seg.get("source_conversation_id"), seg.get("segment_start_seconds"), seg.get("segment_end_seconds")
        if seg.get("is_segment") and src and s is not None and e is not None:
            if any(s < pe and e > ps for ps, pe in spans.get(src, [])):
                dropped += 1
                continue
            spans.setdefault(src, []).append((s, e))
        kept.append(r)
    return sorted(kept, key=lambda r: r["conversation_id"]), dropped


def to_convs(records: list[dict]) -> list[Conv]:
    return [Conv(r["conversation_id"], SOURCE, float(r["duration_s"]), tuple(r["speakers"])) for r in records]


def components(convs: list[Conv]) -> list[set[str]]:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for c in convs:
        root = find(c.speakers[0])
        for s in c.speakers[1:]:
            parent[find(s)] = root
    groups: dict[str, set[str]] = {}
    for s in list(parent):
        groups.setdefault(find(s), set()).add(s)
    return sorted(groups.values(), key=lambda g: sorted(g)[0])


def pick_val_speakers(convs: list[Conv], cfg: OpenYapSplitConfig) -> tuple[set[str], str]:
    comps = components(convs)
    hours = Counter()
    comp_of = {s: i for i, g in enumerate(comps) for s in g}
    for c in convs:
        hours[comp_of[c.speakers[0]]] += c.duration_s
    target = cfg.val_frac * sum(hours.values())
    order = list(range(len(comps)))
    random.Random(f"openyap-val:{cfg.seed}").shuffle(order)
    held, got = set(), 0.0
    for i in order:
        if got >= target * (1 - cfg.tol):
            break
        if got + hours[i] <= target * (1 + cfg.tol):
            held |= comps[i]
            got += hours[i]
    if got >= target * (1 - cfg.tol):
        return held, "components"
    pool = {s for c in convs for s in c.speakers}
    frac = cfg.val_frac  # speaker share as a proxy for the hour share
    sc = SplitConfig(val_frac=frac, seed=cfg.seed, test_sources=())
    return best_holdout(convs, pool, frac, sc, "openyap-val"), "greedy_cut"


def assign(convs: list[Conv], val_spk: set[str]) -> tuple[dict[str, list[Conv]], int]:
    out: dict[str, list[Conv]] = {"train": [], "val": []}
    mixed = 0
    for c in convs:
        spk = set(c.speakers)
        if spk <= val_spk:
            out["val"].append(c)
        elif spk & val_spk:
            mixed += 1
        else:
            out["train"].append(c)
    check_disjoint(out)
    return out, mixed


def pair_session_check(records: list[dict], pair_sessions: dict | None) -> dict:
    """pair_sessions.json numbers each pair's sessions; compare its counts with the speaker-id pairs."""
    if not pair_sessions:
        return {}
    per_pair = Counter(tuple(sorted(r["speakers"])) for r in records)
    bad = sum(1 for r in records if r["conversation_id"] in pair_sessions
              and pair_sessions[r["conversation_id"]].get("pair_session_count") != per_pair[tuple(sorted(r["speakers"]))])
    return {"speaker_pairs": len(per_pair), "conversations_with_count_mismatch": bad}


def build_manifest(records: list[dict], base: dict, cfg: OpenYapSplitConfig, pair_sessions: dict | None = None) -> dict:
    ok = [r for r in records if r.get("status") == "ok"]
    ok, overlap_dropped = dedupe_segments(ok)
    convs = to_convs(ok)
    base_held = {s for v in (base.get("held_out_speakers") or {}).values() for s in v}
    clash = base_held & {s for c in convs for s in c.speakers}
    if clash:
        raise ValueError(f"Open Yap speaker ids collide with oto held-out ids: {sorted(clash)[:3]}")
    val_spk, method = pick_val_speakers(convs, cfg)
    splits, mixed = assign(convs, val_spk)
    chunks = {r["conversation_id"]: [c["key"] for c in r["chunks"]] for r in ok}
    keys = {name: [k for c in cs for k in chunks[c.key]] for name, cs in splits.items()}
    comps = components(convs)
    stats = {
        "method": method, "config": asdict(cfg),
        "conversations": len(convs), "hours": round(sum(c.duration_s for c in convs) / 3600, 2),
        "speakers": len({s for c in convs for s in c.speakers}), "speaker_components": len(comps),
        "largest_component_speakers": max((len(g) for g in comps), default=0),
        "dropped": {"mixed_val_train": mixed, "overlapping_segment": overlap_dropped},
        "pair_sessions": pair_session_check(ok, pair_sessions),
        "splits": {name: {"conversations": len(cs), "chunks": len(keys[name]),
                          "hours": round(sum(c.duration_s for c in cs) / 3600, 2),
                          "speakers": len({s for c in cs for s in c.speakers})} for name, cs in splits.items()},
    }
    held = {**(base.get("held_out_speakers") or {}), "openyap_val": sorted(val_spk)}
    return {"train": list(base["train"]) + keys["train"], "val": list(base["val"]) + keys["val"],
            "test": list(base["test"]), "held_out_speakers": held,
            "stats": {**(base.get("stats") or {}), SOURCE: stats}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", type=Path, required=True, help="conversations.jsonl written by prep_openyap")
    ap.add_argument("--base-split", type=Path, required=True, help="existing oto split.json (left unchanged)")
    ap.add_argument("--pair-sessions", type=Path, help="delivery pair_sessions.json (consistency check only)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val-frac", type=float, default=OpenYapSplitConfig.val_frac)
    ap.add_argument("--seed", type=int, default=OpenYapSplitConfig.seed)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.out.resolve() == args.base_split.resolve():
        raise SystemExit("--out must differ from --base-split (the oto manifest is never overwritten)")
    base = json.loads(args.base_split.read_text())
    pairs = json.loads(args.pair_sessions.read_text()) if args.pair_sessions else None
    manifest = build_manifest(read_records(args.records), base, OpenYapSplitConfig(args.val_frac, args.seed), pairs)
    args.out.write_text(json.dumps(manifest, indent=2))
    log.info("train %d val %d test %d keys; openyap %s -> %s", len(manifest["train"]), len(manifest["val"]),
             len(manifest["test"]), json.dumps(manifest["stats"][SOURCE]), args.out)


if __name__ == "__main__":
    main()
