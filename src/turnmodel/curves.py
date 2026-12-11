"""Pull a run's training curves from S3 (job log or metrics.jsonl) into compact rows for charts.

    python -m turnmodel.curves s3://bucket/logs/train-pilot-smoke/<instance>.log --run small-v01-pilot
Prints JSON: {"train": [{step, loss, vap, eot, int, lr, sec_per_step, data_wait_s}], "val": [{step, auc_eot@200, ...}]}
Train rows are averaged into at most --max-points buckets so a chart stays light.
"""
import argparse
import json
import re
import subprocess
import sys

TRAIN_KEYS = ("loss", "vap", "eot", "int", "lr", "sec_per_step", "data_wait_s")
LINE = re.compile(r"r0 INFO (\{.*\})\s*$")
VAL = re.compile(r"r0 INFO val (\{.*\})\s*$")


def read_s3(uri: str) -> str:
    res = subprocess.run(["aws", "s3", "cp", uri, "-"], capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(f"cannot read {uri}: {res.stderr.strip()}")
    return res.stdout


def parse(text: str, run_marker: str | None) -> tuple[list[dict], list[dict]]:
    """Train and val rows from log lines; with a run marker, keep only lines after the run's last start."""
    lines = text.splitlines()
    if run_marker:
        starts = [i for i, l in enumerate(lines) if run_marker in l]
        lines = lines[starts[-1]:] if starts else []
    train, val = [], []
    for line in lines:
        m = VAL.search(line)
        if m:
            val.append(json.loads(m.group(1)))
            continue
        m = LINE.search(line)
        if m and '"step"' in m.group(1):
            train.append(json.loads(m.group(1)))
    return train, val


def bucket(rows: list[dict], max_points: int) -> list[dict]:
    if len(rows) <= max_points:
        return [{k: r[k] for k in ("step", *TRAIN_KEYS) if k in r} for r in rows]
    size = -(-len(rows) // max_points)
    out = []
    for i in range(0, len(rows), size):
        chunk = rows[i : i + size]
        row = {"step": chunk[-1]["step"]}
        for k in TRAIN_KEYS:
            vals = [r[k] for r in chunk if k in r]
            if vals:
                row[k] = sum(vals) / len(vals)
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("uri")
    ap.add_argument("--run", help="text marking the run's start in a shared log, e.g. its s3 prefix")
    ap.add_argument("--max-points", type=int, default=150)
    args = ap.parse_args()
    text = read_s3(args.uri) if args.uri.startswith("s3://") else open(args.uri).read()
    train, val = parse(text, args.run)
    keep = ("step", "auc_eot@0", "auc_eot@200", "auc_eot@500", "auc_int@0", "auc_int@200", "auc_int@500",
            "val_loss", "val_vap", "val_eot", "val_int")
    val_rows = [{k: v[k] for k in keep if k in v} for v in val]
    json.dump({"train": bucket(train, args.max_points), "val": val_rows}, sys.stdout)


if __name__ == "__main__":
    main()
