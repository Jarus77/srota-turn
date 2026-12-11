"""Filter Smart Turn parquet shards to the languages we train on, keeping audio and labels as-is."""
import argparse
import json
import logging
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

log = logging.getLogger("prep_smartturn")


def filter_shard(src: Path, dst: Path, languages: list[str]) -> dict:
    table = pq.read_table(src)
    kept = table.filter(pc.is_in(table["language"], value_set=pc.cast(languages, table["language"].type)))
    pq.write_table(kept, dst, compression="zstd")
    ends = pc.sum(pc.cast(kept["endpoint_bool"], "int64")).as_py() or 0
    return {"shard": src.name, "rows_in": table.num_rows, "rows_kept": kept.num_rows, "complete": ends}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--languages", nargs="+", default=["eng"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    totals = {"rows_in": 0, "rows_kept": 0, "complete": 0}
    for src in sorted(args.in_dir.rglob("*.parquet")):
        result = filter_shard(src, args.out_dir / src.name, args.languages)
        log.info("%s", result)
        for k in totals:
            totals[k] += result[k]
    (args.out_dir / "stats.json").write_text(json.dumps({"languages": args.languages, **totals}))
    log.info("totals %s", totals)


if __name__ == "__main__":
    main()
