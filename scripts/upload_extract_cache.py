"""Verify the full Extract cache and publish a single downloadable archive."""

import argparse
import json
import re
import shutil
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import pyarrow.parquet as pq
from huggingface_hub import HfApi, get_token, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError


CHECKPOINT = "extract/checkpoint.zip"
COMPLETE = "extract/extract-cache.zip"
SHARD_NAME = re.compile(r"data-\d+\.\d+\.parquet")


def restore(work, repo):
    source = work / "extract"
    source.mkdir(parents=True, exist_ok=True)
    for filename in (COMPLETE, CHECKPOINT):
        try:
            archive = hf_hub_download(repo, filename, repo_type="dataset")
            break
        except EntryNotFoundError:
            continue
    else:
        return
    with ZipFile(archive) as bundle:
        config = bundle.read("extract/manifest.json")
        manifest = source / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_bytes()) != json.loads(config):
            raise ValueError("The downloaded checkpoint and local cache configurations differ.")
        restored = 0
        for entry in bundle.infolist():
            name = entry.filename.removeprefix("extract/")
            if not SHARD_NAME.fullmatch(name):
                continue
            dest = source / name
            if dest.exists():
                continue
            tmp = dest.with_suffix(".part")
            with bundle.open(entry) as stream, tmp.open("wb") as output:
                shutil.copyfileobj(stream, output)
            tmp.replace(dest)
            restored += 1
        if not manifest.exists():
            tmp = manifest.with_suffix(".part")
            tmp.write_bytes(config)
            tmp.replace(manifest)
    print(f"Restored {restored:,} Extract shards from {repo}/{filename}", flush=True)


def upload(work, repo, *, partial=False):
    token = get_token()
    if not token:
        raise SystemExit("Set HF_TOKEN to a token with write access to the output dataset.")
    source = work / "extract"
    manifest = source / "manifest.json"
    if not manifest.is_file():
        raise SystemExit("The full Extract cache is missing. Run data preparation first.")
    shards = []
    rows = 0
    shards = sorted(file for file in source.glob("*.parquet") if SHARD_NAME.fullmatch(file.name))
    rows = sum(pq.read_metadata(shard).num_rows for shard in shards)
    complete = rows == 652492 and len(shards) == 1304
    if not complete and not partial:
        raise SystemExit(f"Expected 652,492 rows in 1,304 shards, found {rows:,} in {len(shards):,}.")
    if not shards:
        print("No completed Extract shards to upload.", flush=True)
        return
    destination = COMPLETE if complete else CHECKPOINT
    archive = work / Path(destination).name
    tmp = archive.with_suffix(".part")
    with ZipFile(tmp, "w", compression=ZIP_STORED) as output:
        for file in [manifest, *shards]:
            output.write(file, f"extract/{file.name}")
    tmp.replace(archive)
    api = HfApi(token=token)
    url = api.upload_file(
        path_or_fileobj=archive, path_in_repo=destination, repo_id=repo, repo_type="dataset",
        commit_message=f"Save Extract cache with {len(shards)} shards",
    )
    print(f"Uploaded {rows:,} rows in {len(shards):,} shards.")
    print(url)
    print(f"Download: https://huggingface.co/datasets/{repo}/resolve/main/{destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    if args.restore:
        restore(args.work, args.repo)
    else:
        upload(args.work, args.repo, partial=True)
