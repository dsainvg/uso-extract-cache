"""Build large answerability stages from annotated, pinned CPU-only sources."""

import argparse
import json
import math
import re
import sqlite3
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
from tarfile import open as tar_open

import pyarrow as pa
import pyarrow.parquet as pq

from build_agent_answerability import SCHEMA, bits, infer, render
from clean_agent_primitives import (
    DAY_FIRST, ISO, MONTH_FIRST, NUMERIC_DATE, allocate, digest, normalize,
    normalized_dates, numeric_value,
)
from preview_agent_abstention import TYPES

TIERS = (512, 1024, 2048, 4096, 8192, 16384, 32768)
WEIGHTS = {"string": 32, "number": 13, "float": 6, "date": 23, "bool": 26}
WIKISQL_REF = "cffb423077756d04c1bac5bcd45167c86903fbcb"


def parquet_rows(path, columns=None):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=columns):
        yield from batch.to_pylist()


def revision(root, source):
    return json.loads((root / f"{source}-meta.json").read_text())["revision"]


def nli_question(claim):
    claim = claim.strip().rstrip(".")
    variants = (
        'Based on this passage, what truth value can be assigned to "{}" (true, false, or null)?',
        'Does the passage establish that "{}" is true, establish that it is false, or leave it undetermined?',
        'What can be concluded about "{}" using only the passage (true, false, or null)?',
    )
    return variants[int(digest(claim)[:8], 16) % len(variants)].format(claim)


def inference_rows(root, source):
    if source == "vitamin":
        path = root / "vitamin-train.jsonl"
        mirror = root / "vitamin-train.parquet"
        if not path.exists() and not mirror.exists():
            return
        rev = revision(root, source)
        labels = {"SUPPORTS": True, "REFUTES": False, "NOT ENOUGH INFO": None}
        def verified_labels(rows):
            for r in rows:
                if r.get("revision_type") != "real" or r.get("label") not in labels:
                    continue
                doc, claim = r["evidence"].strip(), r["claim"].strip()
                if not 35 <= len(doc) <= 1200 or not 12 <= len(claim) <= 300:
                    continue
                pair = digest(f"vitaminc:{r['case_id']}:{normalize(claim)}")
                yield render(doc, nli_question(claim), "bool", labels[r["label"]],
                             "vitaminc", r["unique_id"], rev, "annotated_evidence_truth", pair)
        if mirror.exists():
            yield from verified_labels(parquet_rows(mirror))
        else:
            with path.open(encoding="utf8") as f:
                yield from verified_labels(map(json.loads, f))
        return
    paths = sorted(root.glob(f"{source}-train*.parquet"))
    if not paths:
        return
    rev = revision(root, source)
    labels = {0: True, 1: None, 2: False}
    for path in paths:
        for index, row in enumerate(parquet_rows(path)):
            label = row["label"]
            if label not in labels:
                continue
            doc, claim = row["premise"].strip(), row["hypothesis"].strip()
            if not 30 <= len(doc) <= 1800 or not 10 <= len(claim) <= 320 or normalize(doc) == normalize(claim):
                continue
            ref = row.get("uid") or row.get("pairID") or f"{path.name}:{index}"
            subsource = "anli" if source == "anli" else "multinli"
            yield render(doc, nli_question(claim), "bool", labels[label], subsource, ref, rev,
                         "annotated_entailment_truth")


def readable(text):
    replacements = {"-lrb-": "(", "-rrb-": ")", "-lsb-": "[", "-rsb-": "]"}
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = re.sub(r"\s+([,.;:!?%)\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    return " ".join(text.strip().split())


def date_ranges(text):
    values = set()
    for pattern in (ISO, NUMERIC_DATE, MONTH_FIRST, DAY_FIRST):
        for m in pattern.finditer(text):
            for date_value in normalized_dates(m[0]):
                values.add((m.start(), m.end(), date_value))
    return values


def omitted_date(doc, start, end, date_value):
    left, right = doc.rfind("(", max(0, start - 90), start), doc.find(")", end, end + 90)
    before, after = doc[:start], doc[end:]
    if left != -1 and right != -1 and right - left <= 120 and "(" not in doc[start:right]:
        before, after = doc[:left], doc[right + 1:]
    else:
        before = re.sub(r"(?i)\bon\s*$", "", before)
        after = re.sub(r"^\s*[,;]?\s*", " ", after)
    if re.match(r"(?i)^\s*(?:in|at)\s+[^.,;]{1,70}\b(?:is|was)\b", after):
        return None
    edited = readable(before.rstrip() + " " + after.lstrip())
    if len(edited) < max(90, .6 * len(doc)) or edited == doc:
        return None
    if date_value in set(normalized_dates(edited)):
        return None
    return edited


def bio_rows(root, only=None):
    paths = [only] if only else sorted(root.glob("bio-train*.parquet"))
    if not paths:
        return
    rev = revision(root, "bio")
    for path in paths:
        for i, row in enumerate(parquet_rows(path, ["input_text", "target_text"])):
            doc = readable(row["target_text"])
            if not 120 <= len(doc) <= 3200:
                continue
            table = row["input_text"]["table"]
            fields = defaultdict(list)
            if isinstance(table, dict):
                cells = zip(table["column_header"], table["content"], strict=True)
            else:
                cells = ((c["column_header"], c["content"]) for c in table)
            for key, value in cells:
                fields[normalize(key).replace(" ", "_")].append(value)
            name = readable(" ".join(fields.get("name") or fields.get("article_title") or []))
            if not 4 <= len(name) <= 95 or normalize(name) not in normalize(doc[:210]):
                continue
            matches = date_ranges(doc[:550])
            ref = f"{path.name}:{i}"
            roles = [("birth_date", "born"), ("death_date", "die")]
            for role, verb in roles:
                raw = readable(" ".join(fields.get(role, [])))
                values = set(normalized_dates(raw))
                year_only = bool(re.fullmatch(r"\d{4}", raw))
                if year_only:
                    pattern = (
                        r"(?i)\b(?:born|birth)\b[^.;()\d]{0,36}(?P<year>"
                        if verb == "born" else r"(?i)\b(?:died|death|passed away)\b[^.;()\d]{0,36}(?P<year>"
                    ) + raw + r")(?!\d)"
                    spans = [m.span("year") for m in re.finditer(pattern, doc[:550])]
                    exact = raw
                elif len(values) == 1:
                    exact = next(iter(values))
                    spans = [(a, b) for a, b, value in matches if value == exact]
                else:
                    continue
                if len(spans) != 1:
                    continue
                start, end = spans[0]
                left = doc.rfind("(", max(0, start - 90), start)
                right = doc.find(")", end, end + 90)
                lifespan = left >= 0 and right > end and normalize(name) in normalize(doc[:left]) and left < 220
                cue = r"\b(?:born|birth)\b" if verb == "born" else r"\b(?:died|death|passed away)\b"
                if not lifespan and not re.search(cue, doc[max(0, start - 55):start], re.I):
                    continue
                if lifespan and not re.search(cue, doc[left:right], re.I):
                    # Unlabeled parentheticals are reliable only for two dates
                    # in lifespan order, or a lone birth date introduced by "b.".
                    dates_in_scope = sorted(date_ranges(doc[left:right]))
                    if len(dates_in_scope) == 2:
                        inferred = dates_in_scope[0 if verb == "born" else 1][2]
                        if exact != inferred:
                            continue
                    elif not (verb == "born" and re.search(r"\bb\.\s*", doc[left:start], re.I)):
                        continue
                edited = omitted_date(doc, start, end, exact)
                if not edited or normalize(name) not in normalize(edited[:230]):
                    continue
                year = exact[:4]
                if year_only or int(digest(name + role)[:12], 16) % 3 == 0:
                    if re.search(r"(?<!\d)" + year + r"(?!\d)", edited):
                        continue
                    kind, value = "number", int(year)
                    question = f"In what year was {name} born?" if verb == "born" else f"In what year did {name} die?"
                else:
                    kind, value = "date", exact
                    question = f"On what date was {name} born?" if verb == "born" else f"On what date did {name} die?"
                pair = digest(f"wiki_bio:{ref}:{role}")
                yield render(doc, question, kind, value, "wikibio", ref, rev,
                             "infobox_date_verified_against_article", pair)
                yield render(edited, question, kind, None, "wikibio", ref, rev,
                             "same_subjects_annotated_date_omitted", pair)


def table_answer(raw, column, question):
    dates = set(normalized_dates(raw))
    if len(dates) == 1 and re.search(r"\b(?:date|day|born|birth|death)\b", column, re.I):
        return "date", next(iter(dates))
    numeric = numeric_value(raw)
    if numeric:
        n, unit = numeric
        if unit:
            return "float", float(n * 100)
        if n == n.to_integral_value() and abs(n) < 2**63 and not re.search(
            r"(price|cost|rate|salary|weight|height|percentage|amount|margin|average)", column, re.I
        ):
            return "number", int(n)
        return "float", float(n)
    return infer(question, raw)


def cell(value):
    return str(value).replace("\r", " ").replace("\n", " ").replace("|", " / ").strip()


def table_text(header, rows):
    return "\n".join(["Columns: " + " | ".join(map(cell, header)),
                      *(" | ".join(map(cell, row)) for row in rows)])


def cell_matches(left, right, kind):
    if kind == "real":
        a, b = numeric_value(str(left)), numeric_value(str(right))
        if a is not None and b is not None:
            return a == b
    return normalize(str(left)) == normalize(str(right))


def wikisql_rows(root):
    path = root / "wikisql.tar.bz2"
    if not path.exists():
        return
    with tar_open(path, "r:bz2") as archive:
        tables = {r["id"]: r for r in map(json.loads, archive.extractfile("data/train.tables.jsonl"))}
        for index, row in enumerate(map(json.loads, archive.extractfile("data/train.jsonl"))):
            sql = row["sql"]
            if sql["agg"] != 0 or not sql["conds"] or any(cond[1] != 0 for cond in sql["conds"]):
                continue
            table = tables[row["table_id"]]
            if not 4 <= len(table["rows"]) <= 40:
                continue
            question = row["question"].strip()
            matching, distractors = [], []
            for record in table["rows"]:
                satisfied = all(cell_matches(record[col], value, table["types"][col]) for col, _, value in sql["conds"])
                (matching if satisfied else distractors).append(record)
            if not matching or len(distractors) < max(3, len(matching) * 2):
                continue
            answers = {cell(record[sql["sel"]]) for record in matching}
            if len(answers) != 1:
                continue
            raw = answers.pop()
            if not raw or len(raw) > 100:
                continue
            kind, value = table_answer(raw, table["header"][sql["sel"]], question)
            doc = table_text(table["header"], table["rows"])
            donor = table_text(table["header"], distractors)
            if len(doc) > 3100:
                continue
            ref = f"{row['table_id']}:{index}"
            pair = digest("wikisql:" + ref)
            yield render(doc, question, kind, value, "wikisql", ref, WIKISQL_REF,
                         "unique_cell_under_annotated_filters", pair)
            yield render(donor, question, kind, None, "wikisql", ref, WIKISQL_REF,
                         "all_annotated_matching_rows_removed", pair)


def materialize(path, rows):
    if path.exists():
        return pq.ParquetFile(path).metadata.num_rows
    temp = path.with_suffix(".tmp")
    count, batch = 0, []
    with pq.ParquetWriter(temp, SCHEMA, compression="zstd") as writer:
        for r in rows:
            batch.append(r)
            if len(batch) == 1024:
                writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                count += len(batch)
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
            count += len(batch)
    temp.replace(path)
    return count


def index_sources(work, sources):
    db = sqlite3.connect(work / "select.sqlite")
    db.execute("pragma journal_mode=off")
    db.execute("pragma synchronous=off")
    db.execute("drop table if exists records")
    db.execute("""create table records(
                     id text primary key, stage integer, position integer, kind text, flag integer,
                     source text, pair text, signature text, conflicting integer default 0
                 ) without rowid""")
    upsert = """insert into records(id,stage,position,kind,flag,source,pair,signature)
                values(?,?,?,?,?,?,?,?) on conflict(id) do update set
                conflicting=max(records.conflicting,records.signature != excluded.signature)"""
    columns = ["id", "primitive", "abstention", "source_family", "pair_id", "answer"]
    for stage, path in enumerate(sources):
        args = ((r["id"], stage, i, r["primitive"], r["abstention"], r["source_family"], r["pair_id"],
                 json.dumps([r["primitive"], r["answer"]], sort_keys=True, ensure_ascii=False))
                for i, r in enumerate(parquet_rows(path, columns)))
        db.executemany(upsert, args)
        db.commit()
    db.execute("create index by_kind_flag on records(kind,flag,conflicting,source,id)")
    db.execute("create index by_pair on records(pair,kind,source)")
    db.execute("create index by_stage on records(stage,position)")
    return db


def pick(db, ceiling):
    available = Counter({(kind, flag): n for kind, flag, n in db.execute(
        "select kind,flag,count(*) from records where conflicting=0 group by kind,flag")})
    pairs = {kind: min(available[kind, False], available[kind, True]) for kind in TYPES}
    quotas = allocate(pairs, WEIGHTS, min(ceiling // 2, sum(pairs.values())))
    db.execute("drop table if exists selected")
    db.execute("create table selected(id text primary key) without rowid")
    # Select complete contrast pairs first, then balance remaining source groups.
    db.execute("""create temp table complete as
                  select pair,kind,source from records where conflicting=0 and pair is not null
                  group by pair,kind,source having count(*)=2 and sum(flag)=1""")
    db.execute("create index complete_key on complete(kind,source,pair)")
    picked = Counter()
    for kind, quota in quotas.items():
        each_source = Counter(dict(db.execute("select source,count(*) from complete where kind=? group by source", (kind,))))
        pair_quota = allocate(each_source, {k: min(v, 60_000) for k, v in each_source.items()},
                              int(quota * .85))
        for source, n in pair_quota.items():
            db.execute("""insert or ignore into selected
                          select r.id from records r join (
                              select pair from complete where kind=? and source=? order by pair limit ?
                          ) c on c.pair=r.pair and r.kind=? and r.source=? where r.conflicting=0""",
                       (kind, source, n, kind, source))
        for flag in (0, 1):
            already = db.execute(
                "select count(*) from records r join selected s on s.id=r.id where r.kind=? and r.flag=?",
                (kind, flag),
            ).fetchone()[0]
            if quota - already:
                cap = Counter(dict(db.execute(
                    """select source,count(*) from records r where kind=? and flag=? and conflicting=0
                       and not exists(select 1 from selected s where s.id=r.id) group by source""", (kind, flag))))
                extra = allocate(cap, {k: min(v, 50_000) for k, v in cap.items()}, quota - already)
                for source, n in extra.items():
                    db.execute(
                        """insert or ignore into selected select r.id from records r where kind=? and flag=? and source=?
                           and conflicting=0 and not exists(select 1 from selected s where s.id=r.id)
                           order by r.id limit ?""", (kind, flag, source, n))
            picked[kind, flag] = quota
    db.commit()
    return available, picked


def write_release(out, db, paths, tokenizer_file, expected, available):
    from tokenizers import Tokenizer

    out.mkdir(exist_ok=False)
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    shard_count = max(1, math.ceil(sum(expected.values()) / 75_000))
    buffers = [[] for _ in range(shard_count)]
    n = 0
    counts, tiers, origins = Counter(), Counter(), Counter()
    sample_tokens = Counter()
    samples = defaultdict(list)
    from contextlib import ExitStack

    with ExitStack() as files:
        writers = [
            files.enter_context(pq.ParquetWriter(out / f"data-{i + 1:03}.parquet", SCHEMA, compression="zstd"))
            for i in range(shard_count)
        ]
        for stage, path in enumerate(paths):
            selection = iter(db.execute(
                """select position from records r join selected s on r.id=s.id where stage=? order by position""", (stage,)))
            current = next(selection, None)
            offset = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=768):
                if current is None:
                    break
                indices = []
                while current is not None and current[0] < offset + batch.num_rows:
                    indices.append(current[0] - offset)
                    current = next(selection, None)
                offset += batch.num_rows
                if not indices:
                    continue
                items = batch.take(pa.array(indices, type=pa.int64())).to_pylist()
                needs_tokens = []
                for row in items:
                    if not row["input"]:
                        row["input"] = f"Document:\n{row['document']}\n\nQuestion: {row['question']}"
                    if row["input_tokens"] is None:
                        needs_tokens.append(row)
                encodings = tokenizer.encode_batch([r["input"] for r in needs_tokens], add_special_tokens=False)
                for row, encoded in zip(needs_tokens, encodings, strict=True):
                    row["input_tokens"] = len(encoded.ids)
                    row["tier"] = f"t{bisect_left(TIERS, row['input_tokens']) + 1}"
                for row in items:
                    key = row["primitive"], int(row["abstention"])
                    assert (row["answer"] is not None) is row["abstention"]
                    counts[key] += 1
                    origins[row["source_family"]] += 1
                    tiers[row["tier"]] += 1
                    if int(row["id"][:6], 16) < 90000:
                        tokens = re.findall(r"\w+|[^\w\s]", normalize(row["document"]))[:32]
                        sample_tokens.update("<number>" if any(c.isdigit() for c in t) else t for t in tokens)
                    rank = digest("review:" + row["id"])
                    reservoir = samples[key]
                    if len(reservoir) < 3 or rank < reservoir[-1][0]:
                        reservoir.append((rank, row))
                        reservoir.sort(key=lambda x: x[0])
                        del reservoir[3:]
                for row in items:
                    slot = int(row["id"][:8], 16) % shard_count
                    buffer = buffers[slot]
                    buffer.append(row)
                    if len(buffer) >= 512:
                        writers[slot].write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
                        buffer.clear()
                n += len(items)
            print("wrote through", path.name, n, flush=True)
        for writer, buffer in zip(writers, buffers, strict=True):
            if buffer:
                writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
    if counts != expected:
        raise RuntimeError(f"Expected {expected}; exported {counts}")
    readback = sum(pq.ParquetFile(f).metadata.num_rows for f in out.glob("data-*.parquet"))
    if readback != n:
        raise RuntimeError(f"Read-back count {readback} differs from output {n}")
    manifest = {"rows": n, "source_counts": origins, "tier_counts": tiers,
                "label_counts": {f"{k}/{str(bool(v)).lower()}": count for (k, v), count in counts.items()},
                "candidate_supply": {f"{k}/{str(bool(v)).lower()}": count for (k, v), count in available.items()},
                "label_definition": {"true": "answerable", "false": "answer is null"},
                "sample_document_lexical_bits_per_token": bits(sample_tokens),
                "tokenizer_revision": "f37d3f5c8c5484bc01dad379a595cf4c68c4e70e",
                "duplicate_conflicting_keys_excluded": db.execute("select count(*) from records where conflicting=1").fetchone()[0]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    with (out / "manual-review.jsonl").open("w", encoding="utf8") as sample:
        for key in sorted(samples):
            for _, row in samples[key]:
                print(json.dumps(row, ensure_ascii=False), file=sample)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("tokenizer", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--ceiling", type=int, default=900_000)
    ap.add_argument("--include-noncommercial", action="store_true")
    ap.add_argument("--bio-shard", type=Path)
    ap.add_argument("--stage", choices=("bio", "sql", "vitamin", "anli", "mnli"))
    args = ap.parse_args()
    stages = {
        "bio": lambda: bio_rows(args.work),
        "sql": lambda: wikisql_rows(args.work),
        "vitamin": lambda: inference_rows(args.work, "vitamin"),
        "anli": lambda: inference_rows(args.work, "anli"),
        "mnli": lambda: inference_rows(args.work, "mnli"),
    }
    if args.bio_shard:
        shard = args.bio_shard
        home = args.work / f"stage-{shard.name}"
        n = materialize(home, bio_rows(args.work, shard))
        print(shard.name, n, flush=True)
        return
    if args.stage:
        name = args.stage
        n = materialize(args.work / f"stage-{name}.parquet", stages[name]())
        print(name, n, flush=True)
        return
    paths = [args.baseline]
    for name, factory in stages.items():
        if name == "anli" and not args.include_noncommercial:
            continue
        if name == "bio":
            for shard in sorted(args.work.glob("bio-train*.parquet")):
                stage = args.work / f"stage-{shard.name}"
                n = materialize(stage, bio_rows(args.work, shard))
                if n:
                    paths.append(stage)
                print(shard.name, n, flush=True)
            continue
        stage = args.work / f"stage-{name}.parquet"
        n = materialize(stage, factory())
        if n:
            paths.append(stage)
        print(name, n, flush=True)
    db = index_sources(args.work, paths)
    try:
        available, picked = pick(db, args.ceiling)
        print("planned", sum(picked.values()), dict(picked), flush=True)
        write_release(args.output, db, paths, args.tokenizer, picked, available)
    finally:
        db.close()


if __name__ == "__main__":
    main()
