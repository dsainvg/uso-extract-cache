"""Streaming corpus input, atomic exports and memory-mapped training shards."""

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


def rows(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for i, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{i}: invalid JSON") from exc


@contextmanager
def new_directory(path):
    from shutil import rmtree

    dest = Path(path)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".uso-", dir=dest.parent))
    try:
        yield stage
        stage.rename(dest)
    finally:
        if stage.exists():
            rmtree(stage)


def write_rows(path, records):
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=dest.parent, mode="w", encoding="utf-8", delete=False
    ) as f:
        tmp = Path(f.name)
        try:
            for item in records:
                f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, dest)


def pack(tokenizer, source, dest, limit, base, revision, shard_size=256):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from safetensors.torch import save_file

    from .engine import compile_row, serialize

    with new_directory(dest) as folder:
        tokens, metadata, count = [], [], 0
        quantiles, probabilities = [], []

        def flush():
            stem = folder / f"part-{count:08d}"
            save_file(
                {
                    "ids": torch.tensor(tokens, dtype=torch.int32),
                    "quantiles": torch.tensor(quantiles, dtype=torch.float16),
                    "probabilities": torch.tensor(probabilities, dtype=torch.float32),
                },
                str(stem.with_suffix(".safetensors")),
            )
            pq.write_table(pa.Table.from_pylist(metadata), stem.with_suffix(".parquet"))
            tokens.clear()
            metadata.clear()
            quantiles.clear()
            probabilities.clear()

        for row in rows(source):
            trace = compile_row(tokenizer, row, limit)
            events = serialize(trace)
            for e in events:
                if e["family"] == "dist":
                    qs, obs = e["target"]
                    e["target"] = [len(quantiles), len(qs), obs]
                    quantiles.extend(qs)
                elif e["family"] == "decision":
                    probs = e["target"]
                    e["target"] = [len(probabilities), len(probs)]
                    probabilities.extend(probs)
            metadata.append(
                {
                    "start": len(tokens),
                    "length": len(trace.ids),
                    "events": json.dumps(events),
                    "row": json.dumps(row, allow_nan=False),
                }
            )
            tokens.extend(trace.ids)
            count += 1
            if len(metadata) == shard_size:
                flush()
        if metadata:
            flush()
        if not count:
            raise ValueError("Empty source corpus")
        (folder / "manifest.json").write_text(
            json.dumps(
                {
                    "slot_protocol": 2,
                    "base": base,
                    "revision": revision,
                    "count": count,
                    "limit": limit,
                }
            )
        )


def examples(source, model, config, noise, rng):
    from .engine import compile_row, deserialize

    path = Path(source)
    if path.is_file():
        for row in rows(path):
            yield row, compile_row(model.tokenizer, row, config["context"], noise, rng)
        return
    import pyarrow.parquet as pq
    from safetensors import safe_open

    manifest = json.loads((path / "manifest.json").read_text())
    if any(manifest[k] != config[k] for k in ("base", "revision")):
        raise ValueError("Shard tokenizer revision mismatch")
    for part in sorted(path.glob("part-*.parquet")):
        with safe_open(str(part.with_suffix(".safetensors")), framework="pt") as data:
            ids = data.get_slice("ids")
            for record in pq.read_table(part).to_pylist():
                row = json.loads(record["row"])
                start, n = record["start"], record["length"]
                if n > config["context"]:
                    raise ValueError("Packed document exceeds training context")
                if noise or manifest.get("slot_protocol") != 2:
                    trace = compile_row(
                        model.tokenizer, row, config["context"], noise, rng
                    )
                else:
                    events = json.loads(record["events"])
                    for e in events:
                        if e["family"] == "dist":
                            at, size, obs = e["target"]
                            qs = (
                                data.get_slice("quantiles")[at : at + size]
                                .float()
                                .tolist()
                                if size
                                else []
                            )
                            e["target"] = [qs, obs]
                        elif e["family"] == "decision":
                            at, size = e["target"]
                            e["target"] = data.get_slice("probabilities")[
                                at : at + size
                            ].tolist()
                    trace = deserialize(ids[start : start + n].tolist(), events)
                yield row, trace
