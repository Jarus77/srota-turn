"""Download source datasets from Hugging Face and copy them to S3, one dataset at a time.

Needs HF_TOKEN in the environment (gated datasets) and AWS credentials with write access to the bucket.
Each dataset is removed from local disk after a successful sync, so disk only needs to fit the largest one.
"""
import argparse
import json
import logging
import shutil
import subprocess
import time
from pathlib import Path

from huggingface_hub import snapshot_download

from turnprep.datasets import BY_NAME, SOURCES

log = logging.getLogger("download")


def fetch(name: str, scratch: Path, s3_prefix: str) -> dict:
    src = BY_NAME[name]
    local = scratch / name
    t0 = time.time()
    snapshot_download(
        src.repo, repo_type="dataset", local_dir=local,
        allow_patterns=list(src.allow_patterns) or None, max_workers=16,
    )
    size = sum(p.stat().st_size for p in local.rglob("*") if p.is_file() and ".cache" not in p.parts)
    dest = f"{s3_prefix.rstrip('/')}/raw/{name}/"
    subprocess.run(["aws", "s3", "sync", str(local), dest, "--exclude", ".cache/*", "--only-show-errors"], check=True)
    shutil.rmtree(local)
    return {"dataset": name, "repo": src.repo, "license": src.license, "use": src.use,
            "bytes": size, "s3": dest, "seconds": round(time.time() - t0)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--s3-prefix", required=True, help="e.g. s3://my-bucket")
    ap.add_argument("--scratch", type=Path, default=Path("/scratch/raw"))
    ap.add_argument("--only", nargs="*", help="dataset names (default: all)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    names = args.only or [s.name for s in SOURCES]
    manifest = args.scratch.parent / "download_manifest.jsonl"
    args.scratch.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in names:
        try:
            result = fetch(name, args.scratch, args.s3_prefix)
        except Exception:
            log.exception("download failed: %s", name)
            failed.append(name)
            continue
        log.info("%s", result)
        with open(manifest, "a") as f:
            f.write(json.dumps(result) + "\n")
    subprocess.run(["aws", "s3", "cp", str(manifest), f"{args.s3_prefix.rstrip('/')}/raw/download_manifest.jsonl"],
                   check=False)
    if failed:
        raise SystemExit(f"failed: {failed}")


if __name__ == "__main__":
    main()
