"""Compare weighted 4-way and 8-way token objectives on grounded fields."""

import argparse
import json
import random
import time
from collections import Counter
from decimal import Decimal
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq
import torch
from clean_agent_primitives import NUMBERS, normalized_number
from prepare_answerability_field_loss import REVISION, records, release
from safetensors.torch import load_file, save_file
from scale_answerability_release import date_ranges
from uso.compact import CompactModel, batch_loss, candidates, checkpoint_config, encode
from uso.token_branch import beam_value, gold_branches, paths, shortlist_loss

FIELD_WEIGHT = 0.65
WIDTHS = (1, 4, 8)


def wire(value):
    if type(value) is bool:
        return str(value).lower()
    if type(value) is float:
        return format(Decimal(str(value)), "f")
    return str(value)


def comparable(kind, value):
    if kind == "string" and value is not None:
        return " ".join(value.casefold().split())
    return value


def numeric_spans(document, schema):
    kind = schema["type"]
    spans = set(candidates(document, schema))
    for match in NUMBERS.finditer(document):
        normalized = normalized_number(match)
        if normalized is None:
            continue
        value, unit = normalized
        if kind == "number":
            if (
                unit is None
                and value == value.to_integral_value()
                and abs(value) < 2**63
            ):
                spans.add((*match.span(), int(value)))
        else:
            spans.add((*match.span(), float(value)))
            if unit == "percent":
                spans.add((*match.span(), float(value * 100)))
    return sorted(spans)


def prepare(tokenizer, row, limit):
    primitive = row["primitive"]
    kind = "boolean" if primitive == "bool" else primitive
    schema = {"type": kind, "instructions": row["question"]}
    if kind == "enum":
        schema["options"] = row["options"]
    value = row["answer"][primitive] if row["abstention"] else None
    request = {"document": row["document"], "schema": schema, "target": value}
    evidence = None
    if kind == "date":
        evidence = sorted(date_ranges(row["document"]))
    elif kind in ("number", "float"):
        evidence = numeric_spans(row["document"], schema)
    try:
        example = encode(tokenizer, request, limit, source_spans=evidence)
    except ValueError as exc:
        if str(exc) != f"Input exceeds {limit} tokens":
            raise
        return None, value
    gold = comparable(kind, value)
    mask = [comparable(kind, v) == gold for v in example[2]]
    return (example, mask, None), value


def training_batches(files, held_out, model, args, stats):
    rng = random.Random(args.seed)
    readers = [pq.ParquetFile(file) for file in files]
    groups = [
        (i, j) for i, reader in enumerate(readers) for j in range(reader.num_row_groups)
    ]
    batch = []
    while True:
        eligible = 0
        rng.shuffle(groups)
        for i, j in groups:
            rows = readers[i].read_row_group(j).to_pylist()
            rng.shuffle(rows)
            for row in rows:
                if row["id"] in held_out:
                    continue
                item, _ = prepare(model.tokenizer, row, args.context)
                if item is None:
                    stats["over_context"] += 1
                elif not any(item[1]):
                    stats["target_unavailable"] += 1
                else:
                    eligible += 1
                    stats[row["primitive"]] += 1
                    if files[i].name == "recovered-pilot.parquet":
                        stats["recovered_pilot"] += 1
                    batch.append(item)
                    if len(batch) == args.batch_size:
                        yield batch
                        batch = []
        if not eligible:
            raise ValueError(
                "The dataset has no trainable fields at this context limit"
            )


@torch.inference_mode()
def evaluate(model, data, microbatch):
    totals, eligible, correct = Counter(), Counter(), Counter()
    scores_loss = 0.0
    loss_n = 0
    encoded = []
    for row, item, target in data:
        group = f"{row['primitive']}/{'null' if target is None else 'answerable'}"
        totals[group] += 1
        if item is not None:
            eligible[group] += any(item[1])
            encoded.append((group, row["primitive"], item, target))
    for start in range(0, len(encoded), microbatch):
        batch = encoded[start : start + microbatch]
        logits = model([item[0] for _, _, item, _ in batch])
        for (group, kind, (example, gold, _), target), scores in zip(
            batch, logits, strict=True
        ):
            values = example[2]
            scores = scores[: len(values)]
            if any(gold):
                mask = torch.tensor(gold, device=scores.device)
                scores_loss += (scores.logsumexp(0) - scores[mask].logsumexp(0)).item()
                loss_n += 1
            sequences = paths(model.tokenizer, values, render=wire)
            probabilities = scores.softmax(0).tolist()
            for width in WIDTHS:
                obtained = beam_value(sequences, values, probabilities, width)
                correct[width, group] += comparable(kind, obtained) == comparable(
                    kind, target
                )
    return {
        "field_loss": scores_loss / loss_n if loss_n else None,
        "rows": sum(totals.values()),
        "representable": dict(eligible),
        "counts": dict(totals),
        "accuracy": {
            str(width): {
                "overall": sum(correct[width, g] for g in totals)
                / sum(totals.values()),
                "macro": sum(correct[width, g] / n for g, n in totals.items())
                / len(totals),
                "by_primitive_and_answerability": {
                    g: correct[width, g] / n for g, n in totals.items()
                },
            }
            for width in WIDTHS
        },
    }


def evaluation_rows(model, path, args):
    data = []
    for row in records([path]):
        item, value = prepare(model.tokenizer, row, args.context)
        data.append((row, item, value))
    if not data:
        raise ValueError(f"Empty evaluation set: {path}")
    return data


def training_step(model, optimizer, batch, args):
    optimizer.zero_grad(set_to_none=True)
    accumulated = torch.zeros(3, device=args.device)
    for start in range(0, len(batch), args.microbatch):
        micro = batch[start : start + args.microbatch]
        plans = [
            gold_branches(
                paths(model.tokenizer, example[2], render=wire), mask.index(True)
            )
            for example, mask, _ in micro
        ]
        scores, field = batch_loss(model, micro)
        token = shortlist_loss(scores, plans, args.shortlist, weighted_pairs=True)
        loss = FIELD_WEIGHT * field + (1 - FIELD_WEIGHT) * token
        (loss.sum() / len(batch)).backward()
        accumulated += torch.stack(
            [x.detach().sum() / len(batch) for x in (loss, field, token)]
        )
    torch.nn.utils.clip_grad_norm_(model.heads.parameters(), 1, error_if_nonfinite=True)
    optimizer.step()
    return dict(
        zip(
            ("objective", "field_loss", "token_loss"), accumulated.tolist(), strict=True
        )
    )


def main(args):
    if (
        not 0 < args.microbatch <= args.batch_size
        or min(args.context, args.eval_every) <= 0
    ):
        raise ValueError(
            "Expected positive batch sizes, context and evaluation interval"
        )
    if (args.steps is not None and args.steps < 1) or (
        args.hours is not None and args.hours <= 0
    ):
        raise ValueError("Training budget must be positive")
    manifest = json.loads((args.prepared / "manifest.json").read_text())
    if manifest["revision"] != REVISION or manifest["recovered_rows"] != 4026:
        raise ValueError("Unexpected preparation manifest")
    held_out = set(manifest["held_out_ids"]["validation"]) | set(
        manifest["held_out_ids"]["test"]
    )
    files = release(args.release_dir) + [args.prepared / "recovered-pilot.parquet"]
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    model = CompactModel(args.device).eval()
    model.heads.load_state_dict(load_file(args.heads))
    optimizer = torch.optim.AdamW(model.heads.parameters(), lr=0.00015)
    validation = evaluation_rows(model, args.prepared / "validation.parquet", args)
    (args.output / "config.json").write_text(
        json.dumps(
            {
                **checkpoint_config(model, args.context),
                "dataset_revision": REVISION,
                "shortlist": args.shortlist,
                "field_weight": FIELD_WEIGHT,
                "weighted_token_rivals": True,
                "seed": args.seed,
                "batch_size": args.batch_size,
                "microbatch": args.microbatch,
                "steps": args.steps,
                "hours": args.hours,
                "validation_selection_decode_width": 4,
            },
            indent=2,
        )
    )
    best_file = args.output / "best.safetensors"
    best = -1.0
    stats = Counter()

    def report(**entry):
        with (args.output / "history.jsonl").open("a", encoding="utf-8") as stream:
            print(json.dumps(entry), file=stream)
        print(json.dumps(entry), flush=True)

    def check(step):
        nonlocal best
        metrics = evaluate(model, validation, args.microbatch)
        report(step=step, validation=metrics, train_counts=dict(stats))
        quality = metrics["accuracy"]["4"]["macro"]
        if quality > best:
            best = quality
            temporary = best_file.with_suffix(".part")
            save_file(
                {k: v.detach().cpu() for k, v in model.heads.state_dict().items()},
                temporary,
            )
            temporary.replace(best_file)

    check(0)
    start = time.monotonic()
    batches = training_batches(files, held_out, model, args, stats)
    batches = islice(batches, args.steps)
    for step, batch in enumerate(batches, 1):
        loss = training_step(model, optimizer, batch, args)
        if step == 1 or step % 25 == 0:
            report(
                step=step, elapsed_seconds=time.monotonic() - start, training_loss=loss
            )
        elapsed = time.monotonic() - start
        finished = args.hours is not None and elapsed >= args.hours * 3600
        if step % args.eval_every == 0 or finished or step == args.steps:
            check(step)
        if finished:
            break
    model.heads.load_state_dict(load_file(best_file))
    test = evaluation_rows(model, args.prepared / "test.parquet", args)
    report(
        final_test=evaluate(model, test, args.microbatch), best_validation_macro=best
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("prepared", "release-dir", "heads", "output"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--shortlist", required=True, type=int, choices=(4, 8))
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--steps", type=int)
    budget.add_argument("--hours", type=float)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=7319)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--microbatch", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=500)
    main(parser.parse_args())
