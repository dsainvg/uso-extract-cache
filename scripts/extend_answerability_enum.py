"""Audit typed answers and add strictly bounded enum supervision."""

import argparse
import json
import math
import random
import re
from bisect import bisect_left
from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path
from tarfile import open as tar_open

import pyarrow as pa
import pyarrow.parquet as pq

from build_agent_answerability import SCHEMA
from clean_agent_primitives import (
    DAY_FIRST, ISO, MONTH_FIRST, NUMERIC_DATE, batches, canonical_number, clean,
    digest, normalize, normalized_dates,
)
from scale_answerability_release import TIERS, cell, cell_matches, parquet_rows, table_answer

OPTION_FIELDS = [*SCHEMA.field("answer").type, pa.field("enum", pa.string())]
FIELDS = [
    pa.field("answer", pa.struct(OPTION_FIELDS)) if field.name == "answer" else field
    for field in SCHEMA
]
OUTPUT = pa.schema([*FIELDS, pa.field("options", pa.list_(pa.string())), pa.field("canonical_answer", pa.string())])
CANON_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
CANON_NUMBER = re.compile(r"-?[0-9]+\Z")
CANON_FLOAT = re.compile(r"-?[0-9]+(?:\.[0-9]+)?\Z")
NUMBERS_IN_TEXT = re.compile(r"(?<![\w.,])\d{4}(?![\w.]|,\d)")


def legal_answer(row):
    primitive = row["primitive"]
    answer = row.get("answer")
    if type(row["abstention"]) is not bool:
        return None, "invalid_answerability_flag"
    if not row["abstention"]:
        return (None, None) if answer is None else (None, "non_null_abstention_target")
    if not isinstance(answer, dict):
        return None, "missing_answer"
    active = {k: v for k, v in answer.items() if v is not None}
    if set(active) != {primitive}:
        return None, "wrong_answer_field"
    value = active[primitive]
    canonical = None
    if primitive == "number" and type(value) is int:
        canonical = str(value)
        if not CANON_NUMBER.fullmatch(canonical):
            return None, "invalid_integer"
    elif primitive == "float" and type(value) is float and math.isfinite(value):
        canonical = canonical_number(Decimal(str(value)))
        if "." not in canonical:
            canonical += ".0"
        if not CANON_FLOAT.fullmatch(canonical):
            return None, "invalid_decimal"
    elif primitive == "date" and isinstance(value, str):
        if not CANON_DATE.fullmatch(value):
            source_form = value.strip()
            dates = set(normalized_dates(source_form))
            if len(dates) == 1 and any(form.fullmatch(source_form) for form in (ISO, NUMERIC_DATE, MONTH_FIRST, DAY_FIRST)):
                normalized = next(iter(dates))
                row["answer"] = {"date": normalized}
                value = normalized
            else:
                return None, "invalid_calendar_date"
        try:
            if date.fromisoformat(value).isoformat() != value:
                return None, "invalid_calendar_date"
        except ValueError:
            return None, "invalid_calendar_date"
        canonical = value
    elif primitive == "bool" and type(value) is bool:
        canonical = "true" if value else "false"
    elif primitive in {"string", "enum"} and isinstance(value, str) and value.strip() and "\x00" not in value:
        canonical = value
    else:
        return None, "malformed_typed_value"
    return canonical, None


def audit(row, counts):
    if not isinstance(row["question"], str) or not row["question"].strip() or "\x00" in row["question"] or "\x00" in row["document"]:
        raise ValueError("Invalid question or document")
    if row["primitive"] == "enum":
        options = row.get("options")
        if not isinstance(options, list) or len(options) < 3 or any(
            not isinstance(x, str) or not x.strip() or "\x00" in x or "\n" in x for x in options
        ) or len({normalize(x) for x in options}) != len(options):
            raise ValueError("Invalid enum options")
        if row["abstention"] and row["answer"]["enum"] not in options:
            raise ValueError("Enum gold value absent from options")
    elif row.get("options"):
        raise ValueError("Options belong to enum examples")
    value = row.get("answer", {})
    old_date = value.get("date") if value else None
    canonical, error = legal_answer(row)
    if error:
        return error
    if old_date and row["answer"]["date"] != old_date:
        counts["date_values_normalized"] += 1
    row["canonical_answer"] = canonical
    counts["valid/" + row["primitive"]] += 1
    return None


def choice_rows(path, cap, stats):
    valid = {}
    conflicts = set()
    for i, raw, _ in batches(path):
        if raw is None:
            continue
        try:
            text, target, primitive, options, _ = [(v or b"").decode("utf8") for v in raw]
        except UnicodeError:
            stats["native_invalid_utf8"] += 1
            continue
        if primitive != "choice":
            stats["native_primitive_mismatch"] += 1
            continue
        result, error = clean(primitive, 1, text, target, options)
        if error:
            stats["native_" + error] += 1
            continue
        _, value, _, opts = result
        if not 3 <= len(opts) <= 10 or not 8 <= len(text) <= 2200 or any(len(x) > 200 or "\n" in x or "\x00" in x for x in opts):
            stats["native_outside_format"] += 1
            continue
        key = digest(normalize(text) + "\0" + json.dumps(sorted(map(normalize, opts))))
        if key in valid:
            if valid[key][0] != value:
                conflicts.add(key)
            else:
                stats["native_duplicate"] += 1
            continue
        valid[key] = value, text, opts, i
    stats["native_conflicting_keys"] = len(conflicts)
    keep = sorted(set(valid) - conflicts)[:cap]
    for k in keep:
        value, text, opts, i = valid[k]
        choice = list(opts)
        random.Random(k).shuffle(choice)
        question = "Which of the listed options is the correct answer to the question above?"
        yield enum_row(text, question, choice, value, "agent_primitives_native_choice",
                       f"{path.name}:{i}", "0a920ddbd83caf999687e7519eb8e1ffa02dbf54",
                       "source_multiple_choice_label")


def enum_row(doc, question, options, target, source, reference, revision, construction, pair=None):
    choices = "\n".join(f"{i}. {option}" for i, option in enumerate(options, 1))
    text = f"Document:\n{doc}\n\nOptions:\n{choices}\n\nQuestion: {question}"
    return {"id": digest(text), "pair_id": pair, "document_id": digest(doc),
            "document": doc, "question": question, "input": text,
            "primitive": "enum", "abstention": target is not None,
            "answer": {"enum": target} if target is not None else None, "options": options,
            "construction": construction, "source_ref": reference,
            "source_revision": revision, "source_family": source}


def option_text(kind, value):
    if kind in {"string", "date"}:
        return value.strip()
    if kind == "number":
        return str(value)
    if kind == "float":
        return canonical_number(Decimal(str(value)))
    return None


def table_options(archive_path):
    result = {}
    with tar_open(archive_path, "r:bz2") as archive:
        tables = {row["id"]: row for row in map(json.loads, archive.extractfile("data/train.tables.jsonl"))}
        for index, qa in enumerate(map(json.loads, archive.extractfile("data/train.jsonl"))):
            query = qa["sql"]
            if query["agg"] or not query["conds"] or any(x[1] != 0 for x in query["conds"]):
                continue
            table = tables[qa["table_id"]]
            column = table["header"][query["sel"]]
            options = {kind: set() for kind in ("date", "number", "float", "string")}
            for entity in table["rows"]:
                value = cell(entity[query["sel"]])
                if not value or len(value) > 100:
                    continue
                kind, answer = table_answer(value, column, qa["question"])
                candidate = option_text(kind, answer)
                if candidate and "\n" not in candidate:
                    options[kind].add(candidate)
            result[f"{qa['table_id']}:{index}"] = options
    return result


def build_options(positive, negative, by_ref):
    kind = positive["primitive"]
    value = positive["answer"][kind]
    gold = option_text(kind, value)
    if not gold or len(gold) > 100 or "\n" in gold:
        return None
    documents = positive["document"], negative["document"]
    source = positive["source_family"]
    if source == "wikisql":
        pool = by_ref.get(positive["source_ref"], {}).get(kind, set())
    elif source == "wikibio" and kind == "date":
        observed = set(normalized_dates(documents[0])) | set(normalized_dates(documents[1]))
        if len(observed - {gold}) < 1:
            return None
        base = date.fromisoformat(gold)
        for offset in (-9, -5, -2, 2, 5, 9):
            try:
                observed.add(base.replace(year=base.year + offset).isoformat())
            except ValueError:
                pass
        pool = observed
    elif source == "wikibio" and kind == "number":
        observed = set(NUMBERS_IN_TEXT.findall(documents[0])) | set(NUMBERS_IN_TEXT.findall(documents[1]))
        if len(observed - {gold}) < 1:
            return None
        pool = observed | {str(value + offset) for offset in (-9, -5, -2, 2, 5, 9)}
    else:
        return None
    unique = {}
    for rival in sorted(pool):
        key = normalize(rival)
        if key and key != normalize(gold) and "\n" not in rival and "\x00" not in rival:
            unique.setdefault(key, rival)
    rivals = sorted(unique.values())
    if len(rivals) < 2:
        return None
    rng = random.Random(positive["id"])
    if source == "wikibio":
        present = set(normalized_dates(documents[1])) if kind == "date" else set(NUMBERS_IN_TEXT.findall(documents[1]))
        visible = sorted(present.intersection(rivals))
        selected = [rng.choice(visible)] if visible else []
        selected += rng.sample([v for v in rivals if v not in selected], min(3, len(rivals)) - len(selected))
    else:
        selected = rng.sample(rivals, min(3, len(rivals)))
    options = [gold, *selected]
    rng.shuffle(options)
    return options, gold


class Writer:
    def __init__(self, output, prefix, tokenizer):
        self.output, self.prefix, self.tokenizer = output, prefix, tokenizer
        self.writer = None
        self.count = 0
        self.shard = 0

    def put(self, items):
        if not items:
            return
        missing = [r for r in items if r.get("input_tokens") is None]
        for row, encoded in zip(missing, self.tokenizer.encode_batch([r["input"] for r in missing], add_special_tokens=False), strict=True):
            row["input_tokens"] = len(encoded.ids)
            row["tier"] = f"t{bisect_left(TIERS, row['input_tokens']) + 1}"
        if self.writer is None or self.count // 75_000 >= self.shard:
            self.close()
            self.shard += 1
            f = self.output / f"{self.prefix}-{self.shard:03}.parquet"
            self.writer = pq.ParquetWriter(f, OUTPUT, compression="zstd")
        self.writer.write_table(pa.Table.from_pylist(items, schema=OUTPUT))
        self.count += len(items)

    def close(self):
        if self.writer:
            self.writer.close()
            self.writer = None


def main(source, raw, tokenizer_path, result, pairs):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    result.mkdir(exist_ok=False)
    stats = Counter()
    labels = Counter()
    tiers = Counter()
    retained_sources = Counter()
    review = []
    unmatched = {}
    added = 0
    pair_counts = Counter()
    files = sorted(source.glob("data-*.parquet"))
    if not files:
        raise ValueError("Missing input shards")
    by_ref = table_options(raw / "wikisql.tar.bz2")
    known_ids = set()
    during = Writer(result, "data", tokenizer)
    native = Writer(result, "native-enum", tokenizer)

    def emit(writer, pending):
        writer.put(pending)
        for row in pending:
            if writer is during:
                labels[row["primitive"], row["abstention"]] += 1
                tiers[row["tier"]] += 1
                retained_sources[row["source_family"]] += 1
        pending.clear()

    try:
        for f in files:
            pending = []
            for r in parquet_rows(f):
                old_label = r["abstention"]
                error = audit(r, stats)
                if error:
                    raise ValueError(f"Malformed original target at {r['id']}: {error}")
                if r["id"] in known_ids:
                    raise ValueError("Duplicate original row")
                known_ids.add(r["id"])
                pending.append(r)
                category = r["source_family"]
                pair_id = r["pair_id"]
                if added < pairs and pair_id and category in {"wikibio", "wikisql"}:
                    # Preserve at least half of the enum budget for original
                    # WikiSQL questions grounded in different columns and tables.
                    cap = pairs if category == "wikisql" else pairs * 2 // 5
                    if pair_counts[category] < cap:
                        other = unmatched.pop(pair_id, None)
                        if other is None:
                            unmatched[pair_id] = {
                                k: r[k] for k in ("id", "document", "question", "primitive",
                                                  "answer", "abstention", "source_family",
                                                  "source_revision", "source_ref")
                            }
                        elif old_label is not other["abstention"]:
                            pos, neg = (r, other) if old_label else (other, r)
                            option = build_options(pos, neg, by_ref)
                            if option:
                                opts, answer = option
                                pair = digest("enum:" + pair_id)
                                for row, target in ((pos, answer), (neg, None)):
                                    typed = enum_row(row["document"], row["question"], opts, target,
                                                     category, row["source_ref"], row["source_revision"],
                                                     "option_set_for_matched_evidence", pair)
                                    error = audit(typed, stats)
                                    if error or typed["id"] in known_ids:
                                        raise ValueError(f"Invalid generated enum row: {error}")
                                    known_ids.add(typed["id"])
                                    pending.append(typed)
                                added += 1
                                pair_counts[category] += 1
                                if len(review) < 14 or added % 5000 == 0:
                                    review.extend(pending[-2:])
                if len(pending) >= 768:
                    emit(during, pending)
            emit(during, pending)
            print(f.name, "main rows", during.count, "option pairs", added, flush=True)
        unmatched.clear()
        by_ref.clear()
        pending = []
        native_file = raw / "choice_t1.parquet"
        if native_file.exists():
            for i, row in enumerate(choice_rows(native_file, 50000, stats)):
                if audit(row, stats):
                    raise ValueError("Native option row failed format audit")
                pending.append(row)
                if i % 5000 == 0:
                    review.append(row)
                if len(pending) >= 768:
                    emit(native, pending)
            emit(native, pending)
    finally:
        during.close()
        native.close()
    count = sum(pq.ParquetFile(f).metadata.num_rows for f in result.glob("data-*.parquet"))
    assert count == during.count and sum(labels.values()) == count
    manifest = {"rows": count, "enum_matched_pairs": added, "enum_pair_sources": pair_counts,
                "native_enum_supplement_rows": native.count,
                "label_counts": {f"{p}/{str(flag).lower()}": v for (p, flag), v in labels.items()},
                "source_counts": retained_sources, "tier_counts": tiers, "format_audit": stats,
                "label_definition": {"true": "answerable", "false": "target is null"},
                "canonical_answer": "Integer digits with optional minus; decimal notation with optional minus; valid YYYY-MM-DD; lowercase JSON bool; exact chosen option or string. Null stays null."}
    (result / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    with (result / "options-review.jsonl").open("w", encoding="utf8") as f:
        for row in review:
            print(json.dumps(row, ensure_ascii=False), file=f)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("tokenizer", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--pairs", type=int, default=50000)
    args = ap.parse_args()
    main(args.source, args.raw, args.tokenizer, args.output, args.pairs)
