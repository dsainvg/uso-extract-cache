"""Recover verified Pilot rows and prepare a shared split on kgpsh."""

import argparse
import hashlib
import json
from array import array
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from extend_answerability_enum import OUTPUT, audit
from huggingface_hub import snapshot_download

REPO = "dsainvg/agent-primitives-answerability-1m"
REVISION = "cd1b0c7871931c47e5cf7462cbde65491a2a5e70"
PILOT = {"agent_primitives", "agent_primitives_struct"}
KEYS = ["id", "document_id", "pair_id", "source_family", "source_ref"]


def release(root):
    snapshot_download(
        REPO,
        repo_type="dataset",
        revision=REVISION,
        local_dir=root,
        allow_patterns=["data-*.parquet", "manifest.json"],
        token=False,
        max_workers=4,
    )
    files = sorted(root.glob("data-*.parquet"))
    expected = json.loads((root / "manifest.json").read_text())["rows"]
    if len(files) != 14 or sum(pq.read_metadata(f).num_rows for f in files) != expected:
        raise ValueError("Unexpected Parquet files or row count in pinned release")
    return files


def records(files, columns=None):
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(
            batch_size=8192, columns=columns
        ):
            yield from batch.to_pylist()


def recover(source, ids):
    counts = Counter()
    recovered = []
    for row in records([source]):
        if row["source_family"] not in PILOT or row["id"] in ids:
            continue
        if reason := audit(row, counts):
            raise ValueError(
                f"Omitted Pilot row {row['id']} failed validation: {reason}"
            )
        row["options"] = None
        recovered.append(row)
    if len(recovered) != 4026 or len({r["id"] for r in recovered}) != 4026:
        raise ValueError(
            f"Expected 4,026 unique verified omissions, got {len(recovered)}"
        )
    return recovered


def partitions(keys):
    """Keep connected documents, matched pairs and upstream records together."""
    parent = array("I", range(len(keys)))
    first = {}

    def root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for i, row in enumerate(keys):
        group_keys = [("document", row["document_id"])]
        if row["pair_id"]:
            group_keys.append(("pair", row["pair_id"]))
        if row["source_ref"]:
            family = row["source_family"]
            ref = row["source_ref"]
            if family == "wikisql":
                ref = ref.rsplit(":", 1)[0]
            group_keys.append(("source", family, ref))
        for key in group_keys:
            a, b = root(i), root(first.setdefault(key, i))
            if a != b:
                parent[max(a, b)] = min(a, b)

    held_out = {"validation": [], "test": []}
    for i, row in enumerate(keys):
        group = keys[root(i)]["id"]
        value = int.from_bytes(hashlib.blake2b(group.encode(), digest_size=4).digest())
        slot = value % 100
        if slot < 2:
            held_out["validation" if slot == 0 else "test"].append(row["id"])
    return held_out


def atomic_parquet(rows, path):
    temporary = path.with_suffix(".parquet.part")
    pq.write_table(
        pa.Table.from_pylist(rows, schema=OUTPUT),
        temporary,
        compression="zstd",
        row_group_size=768,
    )
    temporary.replace(path)


def main(args):
    files = release(args.release_dir)
    keys = list(records(files, KEYS))
    ids = {r["id"] for r in keys}
    if len(ids) != len(keys):
        raise ValueError("Duplicate IDs in pinned release")
    recovered = recover(args.verified, ids)
    keys.extend({k: row[k] for k in KEYS} for row in recovered)
    split_ids = partitions(keys)
    assigned = {row_id: split for split, ids in split_ids.items() for row_id in ids}
    counts = {split: Counter() for split in split_ids}
    selected = defaultdict(list)

    # Score a deterministic sample of each primitive and answerability class.
    def collect(row):
        split = assigned.get(row["id"])
        if split is None:
            return
        group = (row["primitive"], row["abstention"])
        if counts[split][group] < args.eval_per_class:
            counts[split][group] += 1
            selected[split].append(row)

    evaluation_ids = pa.array(list(assigned), type=pa.string())
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=4096):
            for row in batch.filter(
                pc.is_in(batch.column("id"), value_set=evaluation_ids)
            ).to_pylist():
                collect(row)
    for row in recovered:
        collect(row)
    for split in split_ids:
        if len(counts[split]) != 12:
            raise ValueError(f"{split} lacks a primitive or an answerability class")

    args.output.mkdir(parents=True, exist_ok=True)
    atomic_parquet(recovered, args.output / "recovered-pilot.parquet")
    for split in split_ids:
        atomic_parquet(selected[split], args.output / f"{split}.parquet")
    manifest = {
        "dataset": REPO,
        "revision": REVISION,
        "released_rows": len(keys) - len(recovered),
        "recovered_rows": len(recovered),
        "recovered_by_primitive": dict(Counter(r["primitive"] for r in recovered)),
        "recovered_training_rows": sum(r["id"] not in assigned for r in recovered),
        "train_rows": len(keys) - len(assigned),
        "held_out_ids": split_ids,
        "evaluation_counts": {
            split: {f"{kind}/{flag}": n for (kind, flag), n in counter.items()}
            for split, counter in counts.items()
        },
    }
    temporary = args.output / "manifest.json.part"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output / "manifest.json")
    print({k: v for k, v in manifest.items() if k != "held_out_ids"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--verified", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-per-class", type=int, default=32)
    main(parser.parse_args())
