"""Time offline value-branch labeling on the pinned release."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from train_lfm_teacher_distillation import (
    TYPES,
    Teachers,
    encode_input,
    train_rows,
)
from uso.compact import BASE, REVISION


def benchmark(root, output, batch_sizes):
    teacher_path = root / "distill-dec04/extract"
    teacher = SimpleNamespace(
        tokenizer=AutoTokenizer.from_pretrained(teacher_path, local_files_only=True),
        extract=AutoModelForCausalLM.from_pretrained(
            teacher_path, torch_dtype=torch.bfloat16, local_files_only=True
        ).cuda().eval(),
    )
    teacher.tokenizer.padding_side = "left"
    student = SimpleNamespace(
        tokenizer=AutoTokenizer.from_pretrained(BASE, revision=REVISION, local_files_only=True)
    )
    manifest = json.loads((root / "prepared/manifest.json").read_text())
    excluded = set(manifest["held_out_ids"]["validation"] + manifest["held_out_ids"]["test"])
    files = sorted((root / "release").glob("data-*.parquet"))
    sample = []
    skipped = Counter()
    for row in train_rows(files, excluded, 18421):
        if row["primitive"] not in TYPES:
            continue
        start = time.perf_counter()
        example = encode_input(student, row, 1024)
        if example is None:
            skipped["context"] += 1
            continue
        values = list(dict.fromkeys(v for v in example[2] if v is not None))
        if not values:
            skipped["no_nonnull_candidates"] += 1
            continue
        sample.append((row, values, time.perf_counter() - start))
        if len(sample) == 144:
            break
    print(json.dumps({"mix": Counter(r["primitive"] for r, _, _ in sample[16:]),
                      "skipped_during_sampling": skipped}), flush=True)

    Teachers.extract_plans(teacher, [r for r, _, _ in sample[:16]],
                           [v for _, v, _ in sample[:16]])
    sample = sample[16:]
    for size in batch_sizes:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        records = []
        try:
            for offset in range(0, len(sample), size):
                batch = sample[offset:offset + size]
                rows, values, _ = zip(*batch)
                plans = Teachers.extract_plans(teacher, rows, values)
                for row, candidates, (branches, winner) in zip(rows, values, plans, strict=True):
                    records.append({
                        "id": row["id"],
                        "primitive": row["primitive"],
                        "candidate_order_sha256": candidate_hash(candidates),
                        "winner": winner,
                        "branches": [
                            {"groups": groups, "probabilities": logp.exp().tolist()}
                            for groups, logp in branches
                        ],
                    })
            path = output / f"batch-{size}.parquet"
            pq.write_table(pa.Table.from_pylist(records), path, compression="zstd")
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start + sum(t for _, _, t in sample)
            print(json.dumps({"batch": size, "rows": len(records), "seconds": seconds,
                              "rows_per_second": len(records) / seconds,
                              "bytes": path.stat().st_size,
                              "peak_bytes": torch.cuda.max_memory_allocated()}), flush=True)
        except torch.OutOfMemoryError:
            print(json.dumps({"batch": size, "oom": True}), flush=True)
            torch.cuda.empty_cache()


def candidate_hash(candidates):
    from hashlib import sha256

    encoded = json.dumps(candidates, ensure_ascii=False, allow_nan=False).encode()
    return sha256(encoded).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[4, 16])
    args = parser.parse_args()
    if any(size < 1 for size in args.batch_sizes):
        parser.error("Batch sizes must be positive")
    benchmark(args.root, args.output, args.batch_sizes)
