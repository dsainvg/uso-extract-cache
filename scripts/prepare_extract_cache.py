"""Build a resumable offline LFM2-350M-Extract cache from the pinned release."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark_extract_cache import candidate_hash
from prepare_answerability_field_loss import REVISION, release
from train_lfm_teacher_distillation import COLUMNS, END_LIMIT, TYPES, Teachers, encode_input
from upload_extract_cache import upload
from uso.compact import BASE, REVISION as BASE_REVISION


EXTRACT = "LiquidAI/LFM2-350M-Extract"
EXTRACT_REVISION = "d99a6f06ea16a2f83998789389a64b66d40c4198"
SCHEMA = pa.schema([
    ("id", pa.string()),
    ("primitive", pa.string()),
    ("status", pa.string()),
    ("candidate_order_sha256", pa.string()),
    ("winner", pa.int32()),
    ("branches", pa.list_(pa.struct([
        ("groups", pa.list_(pa.list_(pa.int32()))),
        ("probabilities", pa.list_(pa.float32())),
    ]))),
])


def label(teacher, student, rows, context):
    result, ready, values = [], [], []
    for row in rows:
        example = encode_input(student, row, context)
        entry = {"id": row["id"], "primitive": row["primitive"]}
        result.append(entry)
        if example is None:
            entry["status"] = "context_overflow"
            continue
        candidates = list(dict.fromkeys(v for v in example[2] if v is not None))
        if not candidates:
            entry["status"] = "no_candidates"
            continue
        entry["candidate_order_sha256"] = candidate_hash(candidates)
        # The shared teacher implementation omits suffixes above its decode limit.
        suffixes = [" " + json.dumps(v, ensure_ascii=False, allow_nan=False) + "}"
                    for v in candidates]
        shortest = teacher.tokenizer(min(suffixes, key=len), add_special_tokens=False)["input_ids"]
        eos = teacher.tokenizer.eos_token_id
        if (len(shortest) > END_LIMIT or eos in shortest) and not any(
            len(tokens) <= END_LIMIT and eos not in tokens
            for tokens in teacher.tokenizer(suffixes, add_special_tokens=False)["input_ids"]
        ):
            entry["status"] = "no_teacher_path"
            continue
        entry["status"] = "ok"
        ready.append((row, entry))
        values.append(candidates)
    if ready:
        plans = Teachers.extract_plans(teacher, [row for row, _ in ready], values)
        for (_, entry), (branches, winner) in zip(ready, plans, strict=True):
            entry["winner"] = winner
            entry["branches"] = [
                {"groups": groups, "probabilities": logp.exp().tolist()}
                for groups, logp in branches
            ]
    return result


def main(args):
    source = args.work / "release"
    files = sorted(source.glob("data-*.parquet"))
    if not files:
        files = release(source)
    elif len(files) != 14 or sum(pq.read_metadata(file).num_rows for file in files) != 997460:
        raise ValueError("The local release does not match the pinned corpus size")
    tasks = [(file, group) for file in files
             for group in range(pq.read_metadata(file).num_row_groups)]
    if args.plan:
        print(f"{len(tasks)} source shards ready")
        return
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU and a working PyTorch CUDA installation are required.")
    teacher_path = snapshot_download(
        EXTRACT, revision=EXTRACT_REVISION, token=False,
        allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.model", "vocab.*", "merges.txt"],
    )
    teacher = SimpleNamespace(
        tokenizer=AutoTokenizer.from_pretrained(teacher_path, padding_side="left"),
        extract=AutoModelForCausalLM.from_pretrained(teacher_path, dtype=torch.bfloat16).cuda().eval(),
    )
    student = SimpleNamespace(tokenizer=AutoTokenizer.from_pretrained(BASE, revision=BASE_REVISION))
    out = args.work / ("extract-smoke" if args.smoke else "extract")
    out.mkdir(parents=True, exist_ok=True)
    config = {
        "dataset_revision": REVISION, "teacher": EXTRACT,
        "teacher_revision": EXTRACT_REVISION, "tokenizer_revision": BASE_REVISION,
        "context": args.context, "candidate_protocol": args.protocol,
        "prompt": "existing-json-prefill-nonnull-mask", "format_version": 1,
    }
    manifest = out / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError("Existing cache configuration differs. Choose a separate work directory.")
    else:
        tmp = manifest.with_suffix(".part")
        tmp.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        tmp.replace(manifest)

    completed = 0
    last_uploaded = 0
    start = time.monotonic()
    next_upload = start
    finished = True
    size = args.batch_size
    for file, index in tasks[args.worker::args.workers]:
        dest = out / f"{file.stem}.{index:05d}.parquet"
        rows = [row for row in pq.ParquetFile(file).read_row_group(index, columns=COLUMNS).to_pylist()
                if row["primitive"] in TYPES]
        if args.smoke:
            if not rows:
                continue
            rows = rows[:8]
        if dest.exists():
            if pq.read_table(dest, columns=["id"])["id"].to_pylist() != [r["id"] for r in rows]:
                raise ValueError(f"Existing shard has incorrect row IDs: {dest}")
            if args.smoke:
                break
            continue
        if args.deadline and time.time() >= args.deadline:
            finished = False
            break
        records = []
        offset = 0
        while offset < len(rows):
            batch = rows[offset:offset + size]
            try:
                records.extend(label(teacher, student, batch, args.context))
            except RuntimeError as error:
                # PyTorch can surface memory pressure as an NVML assertion on a MIG slice.
                message = str(error)
                allocator_assert = (
                    "NVML_SUCCESS == r INTERNAL ASSERT FAILED" in message
                    and "CUDACachingAllocator.cpp" in message
                )
                if size == 1 or not (isinstance(error, torch.OutOfMemoryError) or allocator_assert):
                    raise
                size = max(1, size // 2)
            else:
                offset += len(batch)
                continue
            torch.cuda.empty_cache()
            print(f"CUDA allocator error, retrying at batch {size}", flush=True)
        tmp = dest.with_suffix(".part")
        pq.write_table(pa.Table.from_pylist(records, schema=SCHEMA), tmp, compression="zstd")
        tmp.replace(dest)
        completed += len(rows)
        print(json.dumps({"shard": dest.name, "rows": len(rows), "written": completed,
                          "elapsed_seconds": time.monotonic() - start}), flush=True)
        if args.upload_repo and time.monotonic() >= next_upload:
            try:
                upload(args.work, args.upload_repo, partial=True)
            except Exception as error:
                print(f"Checkpoint upload failed, will retry: {type(error).__name__}", flush=True)
                next_upload = time.monotonic() + 120
            else:
                last_uploaded = completed
                next_upload = time.monotonic() + args.checkpoint_seconds
        if args.smoke:
            break
    if args.upload_repo and (finished or completed != last_uploaded):
        upload(args.work, args.upload_repo, partial=not finished)
    print(json.dumps({"worker": args.worker, "done": finished, "written": completed}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--upload-repo")
    parser.add_argument("--checkpoint-seconds", type=int, default=3600)
    parser.add_argument("--deadline", type=int)
    args = parser.parse_args()
    if min(args.batch_size, args.context, args.checkpoint_seconds) < 1 or not 0 <= args.worker < args.workers:
        parser.error("Use positive sizes and a worker index from 0 to workers minus 1")
    main(args)
