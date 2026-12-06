"""Build balanced answerability shards from source labels and checked evidence omissions."""

import argparse
from bisect import bisect_left
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from clean_agent_primitives import (
    batches, clean, digest, literal_present, normalize, normalized_dates, numeric_value, sections,
)
from preview_agent_abstention import ANSWER, SOURCE_REV, TYPES, answer_present

SQUAD_REV = "squad-v2.0-official-train"
TOKEN = re.compile(r"[A-Za-z][A-Za-z'-]{2,}")
SENTENCES = re.compile(r"(?:[.!?][\"']?\s+|\n{2,})")
SKIP = set("what which who where when why how are was were does did the and that this these those they their there then than from with about have has had can could for into during information passage text mention following answer according would said first also most".split())
SCHEMA = pa.schema([
    pa.field("id", pa.string()), pa.field("pair_id", pa.string()), pa.field("document_id", pa.string()),
    pa.field("document", pa.string()), pa.field("question", pa.string()), pa.field("input", pa.string()),
    pa.field("primitive", pa.string()), pa.field("abstention", pa.bool_()), pa.field("answer", ANSWER),
    pa.field("construction", pa.string()), pa.field("source_ref", pa.string()), pa.field("source_revision", pa.string()),
    pa.field("source_family", pa.string()), pa.field("tier", pa.string()),
    pa.field("input_tokens", pa.int32()),
])


def keywords(text):
    return {w.casefold() for w in TOKEN.findall(text) if w.casefold() not in SKIP}


def infer(question, value):
    q = question.casefold()
    if value is None and re.match(r"^(?:is|are|was|were|does|do|did|can|could|has|have|had|will|would|should)\b", q):
        return "bool", None
    if re.match(r"^(?:when\b|(?:on )?(?:what|which) (?:date|day)\b)", q):
        if value is None:
            return "date", None
        dates = set(normalized_dates(value))
        if len(dates) == 1:
            return "date", dates.pop()
    if re.match(r"^(?:how many\b|what (?:is|was) the (?:number|count) of\b)", q):
        if value is None:
            return "number", None
        v = numeric_value(value)
        if v and v[1] is None and v[0] == v[0].to_integral_value() and abs(v[0]) < 2**63:
            return "number", int(v[0])
    if re.match(r"^(?:how much\b|what (?:percentage|price|rate|amount|average|cost)\b|what (?:is|was) the (?:percentage|rate|amount|price|average|cost)\b)", q):
        if value is None:
            return "float", None
        v = numeric_value(value)
        if v:
            return "float", float(v[0] * 100 if v[1] else v[0])
    return "string", value


def render(doc, question, kind, target, source, ref, revision, method, pair_id=None):
    key = digest(normalize(doc) + "\0" + normalize(question))
    return {"id": key, "pair_id": pair_id, "document_id": digest(doc), "document": doc,
            "question": question,
            "primitive": kind, "abstention": target is not None,
            "answer": {kind: target} if target is not None else None, "construction": method,
            "source_ref": ref, "source_revision": revision, "source_family": source}


def apart(doc, question, literal):
    """Remove localized evidence while preserving related sentences and avoiding visible edit markers."""
    if not literal or len(doc) < 170 or len(doc) > 3000:
        return None
    question_words = keywords(question)
    if len(question_words) < 2:
        return None
    sentences = SENTENCES.split(doc, maxsplit=80)
    if len(sentences) < 3:
        return None
    locations = [i for i, sentence in enumerate(sentences) if literal_present(literal, sentence)]
    if len(locations) != 1:
        return None
    index = locations[0]
    evidence_words = keywords(sentences[index])
    if len(question_words & evidence_words) < 2:
        return None
    sentence_parts = list(SENTENCES.finditer(doc))
    if index > len(sentence_parts) or len(sentence_parts) != len(sentences) - 1:
        return None
    left = sentence_parts[index - 1].end() if index else 0
    right = sentence_parts[index].end() if index < len(sentence_parts) else len(doc)
    remaining = (doc[:left] + doc[right:]).strip()
    overlap = question_words & keywords(remaining)
    if len(remaining) < 120 or len(remaining) < .6 * len(doc) or len(overlap) < 2:
        return None
    if literal_present(literal, remaining):
        return None
    # At least one thing asked about was supported only where the annotated answer occurred.
    if not (question_words & evidence_words) - overlap:
        return None
    return remaining


class Builder:
    def __init__(self):
        self.pools = defaultdict(list)
        self.labels = {}
        self.conflicts = set()

    def add(self, row):
        key = row["id"]
        signature = json.dumps(row["answer"], sort_keys=True, ensure_ascii=False)
        if key in self.labels:
            if self.labels[key] != signature:
                self.conflicts.add(key)
            return
        self.labels[key] = signature
        self.pools[row["primitive"], row["abstention"]].append(row)

    def pair(self, doc, question, kind, target, source, ref, revision, negative, method):
        pair = digest(normalize(doc) + "\0" + normalize(question))
        self.add(render(doc, question, kind, target, source, ref, revision, "source_answer", pair))
        self.add(render(negative, question, kind, None, source, ref, revision, method, pair))


def source_examples(root, builder):
    tracked = Counter()
    for pattern in ("span_t[1-4].parquet", "str_t[12].parquet", "noul_t[2345].parquet",
                    "noul_t1_part*.parquet", "int_t[12].parquet", "float_t[12].parquet", "date_t[12].parquet"):
        for path in sorted(root.glob(pattern)):
            tier = int(re.search(r"_t([1-8])", path.stem)[1])
            for i, row, _ in batches(path):
                if row is None:
                    continue
                try:
                    text, target, primitive, options, _ = [(v or b"").decode("utf8") for v in row]
                except UnicodeError:
                    continue
                # Check short contexts only. Long synthetic wrappers contain unrelated filler.
                if len(text) > 3400:
                    continue
                doc, question, _ = sections(text)
                if not doc or not question or len(question) > 240 or not 55 <= len(doc) <= 3000:
                    continue
                result, _ = clean(primitive, tier, text, target, options)
                if result is None:
                    continue
                selected, value, evidence, _ = result
                ref = f"{path.name}:{i}"
                if selected == "bool":
                    kind = "bool"
                elif selected == "null":
                    kind, _ = infer(question, None)
                elif selected in {"str", "span"}:
                    kind, value = infer(question, value)
                elif selected == "date":
                    kind = "date"
                elif selected in {"int", "float"} and evidence == "numeric_evidence":
                    kind = "number" if selected == "int" else "float"
                    number, unit = numeric_value(value)
                    if kind == "number" and abs(number) >= 2**63:
                        continue
                    value = int(number) if kind == "number" else float(number * 100 if unit else number)
                else:
                    continue
                tracked[path.name] += 1
                changed = apart(doc, question, target.strip()) if value is not None and kind != "bool" else None
                if changed and not answer_present(kind, value, changed):
                    builder.pair(doc, question, kind, value, "agent_primitives", ref, SOURCE_REV, changed,
                                 "same_document_evidence_sentence_omitted")
                else:
                    builder.add(render(doc, question, kind, value, "agent_primitives", ref, SOURCE_REV,
                                       "source_answer" if value is not None else "source_explicit_abstention"))
            print("audited", path.name, tracked[path.name], flush=True)
    return tracked


def squad_examples(path, builder):
    if not path.exists():
        return
    data = json.loads(path.read_bytes())
    for article in data["data"]:
        paragraphs = article["paragraphs"]
        for paragraph in paragraphs:
            doc = paragraph["context"]
            if not 55 <= len(doc) <= 3000:
                continue
            for qa in paragraph["qas"]:
                question = qa["question"].strip()
                ref = qa["id"]
                if qa["is_impossible"]:
                    kind, _ = infer(question, None)
                    builder.add(render(doc, question, kind, None, "squad_v2", ref, SQUAD_REV,
                                       "source_explicit_abstention"))
                    continue
                answers = qa.get("answers", ())
                if not answers:
                    continue
                answer = answers[0]
                literal = answer["text"]
                offset = answer["answer_start"]
                if len(literal) > 90 or doc[offset:offset + len(literal)] != literal:
                    continue
                kind, value = infer(question, literal)
                changed = apart(doc, question, literal)
                if changed and not answer_present(kind, value, changed):
                    builder.pair(doc, question, kind, value, "squad_v2", ref, SQUAD_REV, changed,
                                 "same_document_evidence_sentence_omitted")
                else:
                    builder.add(render(doc, question, kind, value, "squad_v2", ref, SQUAD_REV, "source_answer"))
    print("loaded official SQuAD v2 train", flush=True)


def include_struct(path, builder):
    if not path.exists():
        return
    f = pq.ParquetFile(path)
    for batch in f.iter_batches():
        for row in batch.to_pylist():
            value = row["answer"][row["primitive"]] if row["answer"] is not None else None
            builder.add(render(row["document"], row["question"], row["primitive"], value,
                               "agent_primitives_struct", row["source_ref"], SOURCE_REV,
                               row["construction"], row["pair_id"]))


RELEVANCE = re.compile(r"^Is this memory relevant for answering the query\?", re.I)

def include_previous(path, builder):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
        for row in batch.to_pylist():
            row.pop("input", None)
            if row["construction"] == "source_negative_relevance":
                continue
            if row["construction"] == "source_explicit_abstention" and row["source_family"] != "agent_primitives_struct":
                row["primitive"] = infer(row["question"], None)[0]
            builder.add(row)


def append_extra_positives(root, builder):
    for path in sorted(root.glob("noul_t[12]*.parquet")):
        for index, raw, _ in batches(path):
            if raw is None:
                continue
            try:
                text, target, primitive, options, _ = [(v or b"").decode() for v in raw]
            except UnicodeError:
                continue
            if primitive != "noul" or len(text) > 2200 or target.strip() not in {"0", "1", "True", "False", "true", "false"}:
                continue
            doc, question, _ = sections(text)
            # Avoid recurring relevance and scenario templates when sourcing the gate's true class.
            if not 55 <= len(doc) <= 1700 or not 12 <= len(question) <= 145 or RELEVANCE.match(question):
                continue
            if "scenario one where" in question.lower() or "should action " in question.lower():
                continue
            if not re.match(r"^(?:is|are|was|were|does|do|did|can|could|has|have|had|will|would|should)\b", question, re.I):
                continue
            if len(keywords(question) & keywords(doc)) < 2:
                continue
            result, _ = clean(primitive, 1, text, target, options)
            if result is None or result[0] != "bool":
                continue
            builder.add(render(doc, question, "bool", result[1], "agent_primitives",
                               f"{path.name}:{index}", SOURCE_REV, "source_answer"))



def hotpot_examples(root, builder):
    revision_file = root / "hotpot-revision.txt"
    if not revision_file.exists():
        return
    revision = revision_file.read_text().strip()
    count = 0
    for path in sorted(root.glob("hotpot-train-*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=96):
            for row in batch.to_pylist():
                question, literal = row["question"].strip(), row["answer"].strip()
                if not question or not literal or len(literal) > 90:
                    continue
                actual = row["supporting_facts"]
                titles = set(actual["title"])
                if not 2 <= len(titles) <= 3:
                    continue
                context = row["context"]
                q_words = keywords(question)
                support = []
                distractors = []
                for title, sentences in zip(context["title"], context["sentences"], strict=True):
                    doc = (title + "\n" + " ".join(sentences)).strip()
                    if title in titles:
                        support.append(doc)
                    else:
                        distractors.append((len(q_words & keywords(doc)), doc))
                if len(support) != len(titles):
                    continue
                binary = literal.lower() in {"yes", "no"}
                if binary:
                    kind, target = "bool", literal.lower() == "yes"
                else:
                    if not any(literal_present(literal, doc) for doc in support):
                        continue
                    kind, target = infer(question, literal)
                candidates = [
                    doc for overlap, doc in sorted(distractors, reverse=True)
                    if overlap and (binary or not literal_present(literal, doc)
                                    and not answer_present(kind, target, doc))
                ]
                if len(candidates) < len(titles) + 1:
                    continue
                size = len(titles) + 1
                supported_parts = [candidates[0], *support]
                omitted_parts = candidates[:size]
                rng = random.Random(row["id"])
                rng.shuffle(supported_parts)
                rng.shuffle(omitted_parts)
                original = "\n\n".join(supported_parts)
                matched = "\n\n".join(omitted_parts)
                if not 150 <= len(original) <= 3600 or not 150 <= len(matched) <= 3600:
                    continue
                if not .60 <= len(matched) / len(original) <= 1.65:
                    continue
                if not binary and (literal_present(literal, matched) or answer_present(kind, target, matched)):
                    continue
                builder.pair(original, question, kind, target, "hotpotqa", row["id"], revision,
                             matched, "annotated_support_documents_replaced_with_distractors")
                count += 1
    print("HotpotQA grounded pairs", count, flush=True)


def select(builder, ceiling):
    rng = random.Random(812013)
    eligible = {key: [r for r in items if r["id"] not in builder.conflicts]
                for key, items in builder.pools.items()}
    capacity = {kind: min(len(eligible.get((kind, flag), [])) for flag in (True, False)) for kind in TYPES}
    half = min(ceiling // 2, sum(capacity.values()))
    quotas = Counter()
    while sum(quotas.values()) < half:
        remaining = half - sum(quotas.values())
        active = [k for k in TYPES if quotas[k] < capacity[k]]
        step = max(1, remaining // len(active))
        for kind in active:
            if sum(quotas.values()) < half:
                quotas[kind] += min(step, capacity[kind] - quotas[kind], half - sum(quotas.values()))
    records = []
    for kind in TYPES:
        q = quotas[kind]
        negative = eligible.get((kind, False), [])
        positive = eligible.get((kind, True), [])
        by_id = {r["id"]: r for r in positive}
        source_absent = [r for r in negative if r["construction"] == "source_explicit_abstention"]
        derived = [r for r in negative if r["construction"] != "source_explicit_abstention"]
        rng.shuffle(source_absent)
        rng.shuffle(derived)
        sampled = (source_absent[:q] + derived)[:q]
        chosen = {}
        for item in sampled:
            pair = item.get("pair_id")
            if pair in by_id:
                chosen[pair] = by_id[pair]
        rng.shuffle(positive)
        for p in positive:
            if len(chosen) == q:
                break
            chosen.setdefault(p["id"], p)
        records.extend(chosen.values())
        records.extend(sampled)
    rng.shuffle(records)
    return records, {f"{k}/{v}": len(items) for (k, v), items in eligible.items()}, dict(quotas)


def bits(counts):
    n = sum(counts.values())
    return -sum(v/n * math.log2(v/n) for v in counts.values()) if n else 0


def export(out, records, coverage, quota, audited, tokenizer_file):
    out.mkdir(parents=True, exist_ok=True)
    sink = out / "answerability.parquet"
    tmp = out / "answerability.tmp"
    tier_counts = Counter()
    tokenizer = None
    if tokenizer_file.is_file():
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(tokenizer_file))
    with pq.ParquetWriter(tmp, SCHEMA, compression="zstd") as writer:
        for i in range(0, len(records), 1024):
            batch = [
                {**r, "input": f"Document:\n{r['document']}\n\nQuestion: {r['question']}"}
                for r in records[i:i+1024]
            ]
            if tokenizer is not None:
                encoded = tokenizer.encode_batch([r["input"] for r in batch], add_special_tokens=False)
                for row, ids in zip(batch, encoded, strict=True):
                    row["input_tokens"] = len(ids.ids)
                    row["tier"] = f"t{bisect_left((512,1024,2048,4096,8192,16384,32768), len(ids.ids)) + 1}"
                    tier_counts[row["tier"]] += 1
            writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
    tmp.replace(sink)
    labels = Counter(f"{r['primitive']}/{str(r['abstention']).lower()}" for r in records)
    construction = Counter(r["construction"] for r in records)
    assert pq.ParquetFile(sink).metadata.num_rows == len(records)
    sample = random.Random(4201).sample(records, min(4000, len(records)))
    tokens = Counter(token for r in sample for token in re.findall(r"\w+|[^\w\s]", normalize(r["document"]))[:32])
    manifest = dict(rows=len(records), counts=labels, eligible_counts=coverage, pairs_per_type_quota=quota,
                    construction=construction, audited_upstream_rows=audited,
                    source_count=Counter(r["source_family"] for r in records),
                    unique_documents=len({r["document_id"] for r in records}), tier_counts=tier_counts,
                    tier_tokenizer_revision="f37d3f5c8c5484bc01dad379a595cf4c68c4e70e" if tokenizer else None,
                    normalized_question_entropy_bits=bits(Counter(normalize(r["question"]) for r in records)),
                    sample_document_lexical_bits_per_token=bits(tokens),
                    label_definition={"true": "answerable", "false": "answer is null"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    with (out / "manual-review.jsonl").open("w", encoding="utf8") as f:
        for p in TYPES:
            for flag in (True, False):
                subset = [r for r in records if (r["primitive"], r["abstention"]) == (p, flag)]
                for r in random.Random(f"review:{p}:{flag}").sample(subset, min(3, len(subset))):
                    print(json.dumps(r, ensure_ascii=False), file=f)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--struct-preview", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--ceiling", type=int, default=1_000_000)
    args = parser.parse_args()
    builder = Builder()
    if args.previous:
        include_previous(args.previous, builder)
        audited = json.loads(args.previous.with_name("manifest.json").read_text())["audited_upstream_rows"]
        append_extra_positives(args.input_root / "raw", builder)
    else:
        if args.struct_preview:
            include_struct(args.struct_preview, builder)
        squad_examples(args.input_root / "squad-train.json", builder)
        audited = source_examples(args.input_root / "raw", builder)
    hotpot_examples(args.input_root, builder)
    selected, coverage, quotas = select(builder, args.ceiling)
    export(args.output, selected, coverage, quotas, audited, args.input_root / "tokenizer.json")
