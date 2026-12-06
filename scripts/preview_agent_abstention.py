"""Make an inspectable CPU pilot of scope-matched answerability pairs."""

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from clean_agent_primitives import (
    batches, clean, context_number, literal_present, normalize, normalized_dates, numeric_value,
)

ANCHORS = ("ticket_number", "order_number", "booking_reference", "invoice_number",
           "confirmation_number", "policy_number", "reference_number", "customer_name",
           "passenger_name", "recipient_name", "member_name", "account_holder", "organization_name")
TYPES = ("string", "number", "float", "date", "bool")
DIRECTIONAL = re.compile(r"^(arrival|departure|origin|destination|flight_number)")
MULTILEG = re.compile(r"(?is)\boutbound\b.{0,850}\b(?:return|inbound)\b|\bflight\s+2\b")
MONEY = re.compile(r"(amount|price|fee|balance|cost|payment|subtotal|deposit|charge|budget|fare|rate)")
ROLE = re.compile(r"\w+", re.UNICODE)
SOURCE_REV = "0a920ddbd83caf999687e7519eb8e1ffa02dbf54"
ANSWER = pa.struct([
    pa.field("string", pa.string()), pa.field("number", pa.int64()),
    pa.field("float", pa.float64()), pa.field("date", pa.string()), pa.field("bool", pa.bool_()),
])


def identifier(text):
    return hashlib.sha256(text.encode()).hexdigest()


def project(key, value):
    if type(value) is bool:
        return "bool", value
    if isinstance(value, str) and re.search(r"(date|birthday)", key):
        dates = set(normalized_dates(value))
        if len(dates) == 1:
            return "date", dates.pop()
    if type(value) is int and -(2**63) <= value < 2**63:
        return ("float", float(value)) if MONEY.search(key) else ("number", value)
    if type(value) is float:
        return "float", value
    if type(value) is str and value.strip():
        return "string", value
    return None


def terms(doc):
    return frozenset(w for w in ROLE.findall(normalize(doc)) if len(w) > 2 and not w.isdigit())


def gather(root):
    grouped = {}
    for path in sorted(root.glob("struct_t[12].parquet")):
        for row, columns, _ in batches(path):
            if columns is None:
                continue
            try:
                text, target, primitive, options, _ = [(x or b"").decode() for x in columns]
            except UnicodeError:
                continue
            head, boundary, _ = text.partition("\n\nTask:")
            if not boundary or not head.startswith("Context Document:\n"):
                continue
            document = head.removeprefix("Context Document:\n").strip()
            if not 90 <= len(document) <= 1650:
                continue
            valid, failure = clean(primitive, 1, text, target, options)
            if failure or valid[0] != "struct":
                continue
            record = grouped.setdefault(document, {})
            for role, value in valid[1].items():
                if value is not None and project(role, value):
                    record.setdefault(role, {})[(type(value), value)] = (path.name, row)
    for document, fields in grouped.items():
        unique = {role: next(iter(answers.items())) for role, answers in fields.items() if len(answers) == 1}
        for key in ANCHORS:
            if key not in unique:
                continue
            label = unique[key][0][1]
            if isinstance(label, str) and 5 <= len(label) <= 90 and literal_present(label, document):
                yield document, key, label, unique
                break


def answer_present(kind, value, document):
    if kind == "date":
        return value in set(normalized_dates(document))
    if kind in ("number", "float"):
        value_pair = numeric_value(str(value))
        return value_pair is not None and context_number(*value_pair, document)
    return kind == "string" and literal_present(value, document)


def remove_explicit_field(document, kind, value, anchor, role):
    if kind not in ("string", "number", "float"):
        return None
    marker = re.sub(r"[^a-z0-9]", "", role.casefold())
    lines = document.splitlines()
    matching = []
    for index, line in enumerate(lines):
        label = re.split(r":|\||\t|\s{2,}", line.strip(), maxsplit=1)[0]
        label = re.sub(r"[^a-z0-9]", "", label.casefold())
        if marker == label and answer_present(kind, value, line):
            matching.append(index)
    if len(matching) != 1:
        return None
    position = matching[0]
    edited = "\n".join(lines[:position] + lines[position + 1:])
    if not literal_present(anchor, edited) or answer_present(kind, value, edited):
        return None
    return edited


def build_pairs(root, per_type):
    records = list(gather(root))
    random.Random(731).shuffle(records)
    buckets = defaultdict(list)
    for document, key, anchor, fields in records:
        lexical = terms(document)
        for role, ((_, value), provenance) in fields.items():
            if key == role or value == anchor or DIRECTIONAL.search(role) and MULTILEG.search(document):
                continue
            kind, value = project(role, value)
            buckets[key, role, kind].append((document, anchor, value, provenance, lexical))
    found = defaultdict(list)
    ids = set()
    for (key, role, kind), bucket in sorted(buckets.items()):
        for i, (document, anchor, value, provenance, lexical) in enumerate(bucket):
            if len(found[kind]) >= per_type:
                break
            ranked = []
            for donor in bucket[max(0, i - 18):i] + bucket[i + 1:i + 19]:
                other, other_anchor, other_value, _, other_lexical = donor
                if normalize(anchor) == normalize(other_anchor) or literal_present(anchor, other):
                    continue
                if kind != "bool" and (value == other_value or answer_present(kind, value, other)):
                    continue
                similarity = len(lexical & other_lexical) / max(1, len(lexical | other_lexical))
                if similarity >= 0.23:
                    ranked.append((similarity, donor))
            if ranked:
                score, (other, other_anchor, _, donor_provenance, _) = max(ranked, key=lambda x: x[0])
                label = key.replace("_", " ")
                property_name = role.replace("_", " ")
                question = f'What is the recorded {property_name} for {label} "{anchor}"?'
                if role in ("checked_bags", "checked_baggage") and re.search(
                    r"per (?:travell?er|passenger)|bags each", document, re.I
                ):
                    question = f'How many checked bags are included per passenger for {label} "{anchor}"?'
                if kind == "bool":
                    question = f'For {label} "{anchor}", is "{property_name}" true?'
                    if role == "breakfast_included":
                        question = f'Is breakfast included for {label} "{anchor}"?'
                pair_id = identifier(question + "\0" + document)[:24]
                if pair_id in ids:
                    continue
                ids.add(pair_id)
                construction = "related_document_different_scope"
                if int(pair_id[:4], 16) % 3 == 0:
                    edited = remove_explicit_field(document, kind, value, anchor, role)
                    if edited:
                        other, other_anchor, donor_provenance = edited, anchor, provenance
                        score = len(lexical & terms(edited)) / max(1, len(lexical))
                        construction = "same_document_explicit_field_removed"
                found[kind].append({
                    "pair_id": pair_id, "question": question, "kind": kind, "answer": value,
                    "negative_construction": construction,
                    "positive_document": document, "similar_document": other, "anchor": anchor,
                    "similar_document_anchor": other_anchor, "document_similarity": round(score, 3),
                    "positive_source": f"{provenance[0]}:{provenance[1]}",
                    "similar_source": f"{donor_provenance[0]}:{donor_provenance[1]}",
                })
    return found


def parquet_rows(pairs):
    for by_type in pairs.values():
        for pair in by_type:
            for supported, side, origin in ((True, "positive_document", "positive_source"),
                                            (False, "similar_document", "similar_source")):
                document = pair[side]
                question = pair["question"]
                yield {
                    "pair_id": pair["pair_id"], "document": document, "question": question,
                    "input": f"Document:\n{document}\n\nQuestion: {question}",
                    "primitive": pair["kind"], "abstention": supported,
                    "answer": {pair["kind"]: pair["answer"]} if supported else None,
                    "construction": "source_answer" if supported else pair["negative_construction"],
                    "source_ref": pair[origin], "source_revision": SOURCE_REV,
                }


def explicit_abstentions(root, maximum=24):
    file = root / "noul_t5.parquet"
    if not file.exists():
        return
    from clean_agent_primitives import sections

    candidates = []
    for row, columns, _ in batches(file):
        if columns is None:
            continue
        try:
            text, target, primitive, options, _ = [(x or b"").decode() for x in columns]
        except UnicodeError:
            continue
        value, error = clean(primitive, 5, text, target, options)
        if error or value[0] != "null":
            continue
        doc, question, _ = sections(text)
        if not doc or not question or len(doc) > 20000:
            continue
        question = question.strip()
        candidates.append({"pair_id": identifier(text)[:24], "document": doc, "question": question,
               "input": f"Document:\n{doc}\n\nQuestion: {question}",
               "primitive": "string", "abstention": False, "answer": None,
               "construction": "source_explicit_abstention", "source_ref": f"{file.name}:{row}",
               "source_revision": SOURCE_REV})
    yield from sorted(candidates, key=lambda row: len(row["document"]))[:maximum]


def write_review(path, pairs, original_nulls):
    rng = random.Random(20261203)
    lines = [
        "# Answerability sample for manual review", "",
        "Each pair asks the same question over two related source documents. The review shows the expected answer and boolean label. In this file, `abstention: true` means the question is answerable. `abstention: false` accompanies a `null` extraction target.", "",
        "Sampled one pair per available primitive after CPU checks. Full source passages are included so the absence claim can be reviewed.", "",
    ]
    for kind in TYPES:
        if not pairs.get(kind):
            continue
        donors = [pair for pair in pairs[kind] if pair["negative_construction"] == "related_document_different_scope"]
        pair = rng.choice(donors or pairs[kind])
        lines += [f"## {kind}", "", f'Question — {pair["question"]}', "",
                  f'Expected answer — `{json.dumps(pair["answer"], ensure_ascii=False)}`',
                  "", f'Source rows — `{pair["positive_source"]}` and `{pair["similar_source"]}`', ""]
        for heading, side, expected in (("Answerable document", "positive_document", "true"),
                                        ("Related document with different scope", "similar_document", "false")):
            lines += [f"### {heading}", "", f"`abstention: {expected}`", "",
                      "~~~text", pair[side], "", "Question: " + pair["question"], "~~~", ""]
    omissions = [pair for group in pairs.values() for pair in group
                 if pair["negative_construction"] == "same_document_explicit_field_removed"]
    if omissions:
        pair = rng.choice(omissions)
        lines += ["## Same reference with one field omitted", "",
                  f'Question ? {pair["question"]}', "",
                  f'Expected answer on the original ? `{json.dumps(pair["answer"], ensure_ascii=False)}`', "",
                  f'Source row ? `{pair["positive_source"]}`', "",
                  "The reference is identical across both examples.", ""]
        for heading, side, flag in (("Original", "positive_document", "true"), ("Edited", "similar_document", "false")):
            lines += [f"### {heading}", "", f"`abstention: {flag}`", "", "~~~text", pair[side],
                      "", "Question: " + pair["question"], "~~~", ""]
    if original_nulls:
        row = rng.choice(original_nulls)
        lines += ["## Explicit source abstention", "", f'Source row — `{row["source_ref"]}`',
                  "", "`abstention: false` and `answer: null`", "", "~~~text", row["input"], "~~~", ""]
    path.write_text("\n".join(lines), encoding="utf8")


def main(raw, output, per_type):
    output.mkdir(parents=True, exist_ok=True)
    pairs = build_pairs(raw, per_type)
    explicit = list(explicit_abstentions(raw))
    results = list(parquet_rows(pairs)) + explicit
    schema = pa.schema([
        pa.field("pair_id", pa.string()), pa.field("document", pa.string()),
        pa.field("question", pa.string()), pa.field("input", pa.string()),
        pa.field("primitive", pa.string()), pa.field("abstention", pa.bool_()),
        pa.field("answer", ANSWER), pa.field("construction", pa.string()),
        pa.field("source_ref", pa.string()), pa.field("source_revision", pa.string()),
    ])
    pq.write_table(pa.Table.from_pylist(results, schema=schema), output / "answerability-preview.parquet", compression="zstd")
    write_review(output / "answerability-samples.md", pairs, explicit)
    print(json.dumps({"rows": len(results), "pairs_by_type": {k: len(v) for k, v in pairs.items()},
                      "source_explicit_abstentions": len(explicit)}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--per-type", type=int, default=150)
    args = cli.parse_args()
    main(args.raw, args.output, args.per_type)
