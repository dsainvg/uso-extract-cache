"""Fetch the public input snapshot and unpack its two verified D1 bundles."""

import argparse
import json
import re
import shutil
from pathlib import Path
from zipfile import ZipFile

from huggingface_hub import snapshot_download


def fetch(work, revision):
    snapshot_download(
        "dsainvg/uso-teacher-cache", repo_type="dataset", revision=revision,
        local_dir=work, token=False,
        allow_patterns=["release/*", "splits/manifest.json", "d1/*.zip"],
    )
    split = json.loads((work / "splits/manifest.json").read_text())
    if split["revision"] != "cd1b0c7871931c47e5cf7462cbde65491a2a5e70":
        raise ValueError("Unexpected source dataset revision")
    out = work / "d1"
    with ZipFile(out / "d1-3060.zip") as left, ZipFile(out / "d1-5060ti.zip") as right:
        manifest = json.loads(left.read("manifest.json"))
        if manifest != json.loads(right.read("manifest.json")):
            raise ValueError("D1 bundle manifests differ")
        archives = {"3060": left, "5060ti": right}
        for task in manifest["tasks"]:
            name = f"{task['file']}.{task['group']:05d}.jsonl"
            if not re.fullmatch(r"data-\d+\.parquet\.\d+\.jsonl", name):
                raise ValueError(f"Invalid shard name: {name}")
            archive = archives[task["worker"]]
            dest = out / name
            if dest.is_file() and dest.stat().st_size == archive.getinfo(name).file_size:
                continue
            tmp = dest.with_suffix(".part")
            with archive.open(name) as src, tmp.open("wb") as stream:
                shutil.copyfileobj(src, stream)
            tmp.replace(dest)
    tmp = out / "manifest.part"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(out / "manifest.json")
    print(f"Ready: {len(manifest['tasks']):,} D1 shards and the pinned source release")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    fetch(args.work, args.revision)
