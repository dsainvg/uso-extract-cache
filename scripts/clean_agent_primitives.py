"""Audit canonical Agent Primitives shards and publish a reproducible clean subset."""

import argparse
import ast
import calendar
import gzip
import hashlib
import json
import math
import re
import sqlite3
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from pathlib import Path

DATASET = "saidurga001301/agent-primitives-pilot-1k"
REVISION = "0a920ddbd83caf999687e7519eb8e1ffa02dbf54"
TOKENIZER_REV = "f37d3f5c8c5484bc01dad379a595cf4c68c4e70e"
FILENAME = re.compile(r"(?P<primitive>\w+)_t(?P<tier>[1-8])(?:_part\d+)?\.parquet$")
NUMBER = r"(?P<value>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?|[+-]?\.\d+)"
UNIT = r"(?P<unit>\s*(?:%|percent\b|thousand\b|million\b|billion\b))?"
NUMERIC = re.compile(r"^" + NUMBER + UNIT + r"$", re.I)
NUMBERS = re.compile(r"(?<![\w.,])" + NUMBER + UNIT + r"(?!\w|[.,]\d)", re.I)
SCALE = {"thousand": 1000, "million": 1000000, "billion": 1000000000}
NULL_MARKERS = {"null", "noul"}
MONTH = {name.casefold(): i for i, name in enumerate(calendar.month_name) if i}
MONTH.update({name.casefold(): i for i, name in enumerate(calendar.month_abbr) if i})
MONTH_NAMES = "|".join(sorted(MONTH, key=len, reverse=True))
ISO = re.compile(r"(?<!\d)(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)")
NUMERIC_DATE = re.compile(r"(?<!\d)(\d{1,2})[./-](\d{1,2})[./-](\d{4})(?!\d)")
MONTH_FIRST = re.compile(rf"\b({MONTH_NAMES})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?[,]?\s+(\d{{4}})\b", re.I)
DAY_FIRST = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({MONTH_NAMES})\.?[,]?\s+(\d{{4}})\b", re.I)
HEADER = re.compile(r"(?im)^(?:#{1,4}\s*)?(context(?: document)?|passage|question|statement/query|answer|task|extract exact(?: final)? (?:numerical )?value|return truth value[^:]*)\s*:\s*")
SYNTHETIC_ASSERTION = re.compile(r"documented archives verify the recorded date is", re.I)
PROPERTY = re.compile(r"""(?:extract property|specification for)\s+['"]([^'"]+)['"]""", re.I)
WORD = re.compile(r"[a-z0-9]+", re.I)
STOP = set("the a an is was what which when where how why who did do does for of from to in by with on this that mentioned according exact value name following extract question given many first text provided document specified use return".split())
PRIMITIVE_WEIGHTS = {"span": 27, "bool": 18, "choice": 13, "struct": 18, "float": 8,
                     "int": 8, "str": 5, "date": 2, "null": 1}
TIER_WEIGHTS = (43, 23, 14, 8, 5, 4, 2, 1)
LIMITS = (512, 1024, 2048, 4096, 8192, 16384, 32768)


def normalize(text):
    return " ".join(text.split()).casefold()


def canonical_number(value):
    if not value:
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def normalized_number(match):
    raw = match["value"].replace(",", "")
    if len(raw) > 80:
        return None
    try:
        value = Decimal(raw)
    except InvalidOperation:
        return None
    if not value.is_finite() or value and abs(value.adjusted()) > 40:
        return None
    unit = (match["unit"] or "").strip().lower()
    with localcontext() as ctx:
        ctx.prec = 100
        if unit in ("%", "percent"):
            return value / 100, "percent"
        return value * SCALE.get(unit, 1), None


def numeric_value(raw):
    match = NUMERIC.fullmatch(raw.strip())
    return normalized_number(match) if match else None


def normalized_dates(text):
    for pattern, layout in ((ISO, "ymd"), (NUMERIC_DATE, "mdy"), (MONTH_FIRST, "Mdy"), (DAY_FIRST, "dMy")):
        for match in pattern.finditer(text):
            ymd = dict(zip(layout, match.groups(), strict=True))
            if "M" in ymd:
                month = MONTH[ymd["M"].casefold()]
            else:
                month = int(ymd["m"])
            year, day = int(ymd["y"]), int(ymd["d"])
            if pattern is NUMERIC_DATE:
                if month <= 12 and day <= 12 and month != day:
                    continue  # The source may be either month-first or day-first.
                if month > 12:
                    month, day = day, month
            try:
                yield date(year, month, day).isoformat()
            except ValueError:
                continue


def arithmetic(text):
    """Independently recompute short arithmetic expressions with explicit operands."""
    line = text.strip().splitlines()[0] if text.strip() else ""
    line = line.strip().removesuffix("?").removesuffix(".")
    match = re.fullmatch(r"Express (?:the fraction )?(.*?) as a decimal", line, re.I)
    expression = match[1] if match else re.sub(r"^(?:find|evaluate|calculate|compute|solve|what is)\s+", "", line, flags=re.I)
    expression = expression.strip().strip("$").removesuffix(".").strip()
    expression = re.sub(r"\\(?:d|t)?frac\{([+-]?\d+)\}\{([+-]?\d+)\}", r"(\1/\2)", expression)
    expression = expression.replace("×", "*").replace("÷", "/").replace("−", "-")
    if len(expression) > 80 or not re.fullmatch(r"[\d().+*/ \-]+", expression) or "**" in expression or "//" in expression:
        return None
    if not re.search(r"[+*/-]", expression.lstrip("+-")):
        return None

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(ast.get_source_segment(expression, node))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if not isinstance(node, ast.BinOp):
            raise ValueError
        left, right = evaluate(node.left), evaluate(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        raise ValueError

    try:
        return evaluate(ast.parse(expression, mode="eval").body)
    except (ValueError, SyntaxError, ZeroDivisionError):
        return None


def sections(text):
    context, question, solution = "", "", ""
    headers = list(HEADER.finditer(text))
    for i, match in enumerate(headers):
        key = match[1].lower()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        value = text[match.end():end].strip()
        if key in ("context", "context document", "passage"):
            context = value
        elif key in ("question", "statement/query", "task"):
            question = value
        elif key == "answer":
            solution = value
    return context, question, solution


def literal_present(value, context):
    key = normalize(value)
    if not key:
        return False
    needle = re.escape(key)
    left = r"(?<!\w)" if key[0].isalnum() else ""
    right = r"(?!\w)" if key[-1].isalnum() else ""
    return re.search(left + needle + right, normalize(context)) is not None


def context_support(value, context, question, tier):
    if not literal_present(value, context):
        return False
    if tier < 5:
        return True
    # Long generated inputs often concatenate unrelated paragraphs. Require
    # question-specific words around at least one occurrence of the answer.
    c = normalize(context)
    key = normalize(value)
    useful = {w for w in WORD.findall(question.casefold()) if len(w) > 2 and w not in STOP}
    useful.difference_update(WORD.findall(key))
    if not useful:
        return False
    for hit in re.finditer(re.escape(key), c):
        window = c[max(0, hit.start() - 260):hit.end() + 260]
        if len(useful.intersection(WORD.findall(window))) >= min(2, len(useful)):
            return True
    return False


def context_number(value, unit, context):
    return any(normalized_number(hit) == (value, unit) for hit in NUMBERS.finditer(context))


def structured_value(key, value, context, question, tier):
    if value is None or type(value) is bool:
        return True  # Original labels for absence and decisions are separately tracked.
    if type(value) in (int, float):
        return (type(value) is int or math.isfinite(value)) and context_number(Decimal(str(value)), None, context)
    if type(value) is str:
        if context_support(value, context, question + " " + key, tier):
            return True
        target_dates = tuple(normalized_dates(value))
        if target_dates and set(target_dates).intersection(normalized_dates(context)):
            return True
        normalized = value.replace("_", " ").replace("-", " ")
        return normalized != value and context_support(normalized, context, question + " " + key, tier)
    if isinstance(value, list):
        return bool(value) and all(structured_value(key, v, context, question, tier) for v in value)
    if isinstance(value, dict):
        return bool(value) and all(structured_value(k, v, context, question, tier) for k, v in value.items())
    return False


def clean(primitive, tier, text, target, options):
    raw = target.strip()
    if not raw or not text.strip() or "\x00" in text or "\x00" in raw:
        return None, "empty_or_invalid_text"
    if SYNTHETIC_ASSERTION.search(text):
        return None, "synthetic_answer_assertion"
    context, question, solution = sections(text)
    if primitive == "noul":
        if raw.lower() in NULL_MARKERS:
            if re.search(r"truth value|yes or no|true or false", text[-220:], re.I):
                return None, "null_on_binary_prompt"
            return ("null", None, "source_abstention", None), None
        if raw.lower() in {"0", "1", "true", "false"}:
            if not re.search(r"truth value|yes or no|true or false|statement/query", text[-1200:], re.I):
                return None, "binary_label_without_binary_prompt"
            return ("bool", raw.lower() in {"1", "true"}, "source_binary_label", None), None
        return None, "unrecognized_null_or_boolean_target"
    if primitive == "choice":
        try:
            choices = json.loads(options)
        except (TypeError, ValueError):
            return None, "invalid_options"
        if not isinstance(choices, list) or len(choices) < 2 or not all(isinstance(x, str) and x.strip() for x in choices):
            return None, "invalid_options"
        lookup = {normalize(x): x for x in choices}
        if len(lookup) != len(choices):
            return None, "duplicate_options"
        if normalize(raw) not in lookup:
            return None, "target_absent_from_options"
        return ("choice", lookup[normalize(raw)], "option_membership", choices), None
    if primitive in {"span", "str"}:
        if not context:
            return None, "missing_evidence_context"
        if not context_support(raw, context, question, tier):
            return None, "span_evidence_check_failed"
        return (primitive, raw, "literal_evidence", None), None
    if primitive == "date":
        values = tuple(normalized_dates(raw))
        if len(set(values)) != 1 or not any(pattern.fullmatch(raw) for pattern in (ISO, NUMERIC_DATE, MONTH_FIRST, DAY_FIRST)):
            return None, "invalid_or_ambiguous_date"
        value = values[0]
        if value not in set(normalized_dates(context)):
            return None, "date_not_grounded"
        return ("date", value, "calendar_normalization", None), None
    if primitive in {"int", "float"}:
        number = numeric_value(raw)
        if number is None:
            return None, "malformed_numeric_target"
        value, unit = number
        if primitive == "int" and (unit is not None or value != value.to_integral_value()):
            return None, "non_integer_target"
        if text.lstrip().startswith("Problem:"):
            problem = text.lstrip().removeprefix("Problem:").strip()
            computed = arithmetic(problem)
            if computed is None:
                return None, "unsupported_arithmetic"
            if computed != Fraction(value):
                return None, "arithmetic_answer_mismatch"
            evidence = "recomputed_arithmetic"
        elif context and context_number(value, unit, context):
            evidence = "numeric_evidence"
        else:
            answer_text = solution or (match[1] if (match := re.search(r"The answer is:\s*([^\n]+)\s*$", text, re.I)) else "")
            stated = numeric_value(answer_text.strip().removesuffix("."))
            if stated is None or stated != number:
                return None, "numeric_evidence_check_failed"
            evidence = "source_solution_consistency"
        # Preserve percentages as percentage-form labels instead of silently rescaling the target.
        with localcontext() as ctx:
            ctx.prec = 100
            rendered = canonical_number(value * 100) + "%" if unit else canonical_number(value)
        return (primitive, rendered, evidence, None), None
    if primitive == "struct":
        try:
            value = json.loads(raw)
        except ValueError:
            return None, "invalid_struct_json"
        if not isinstance(value, dict) or not value:
            return None, "invalid_struct_shape"
        required = PROPERTY.findall(question or text[-550:])
        if required and any(key not in value for key in required):
            return None, "requested_key_missing"
        if not context:
            return None, "missing_evidence_context"
        if any(not structured_value(k, v, context, question, tier) for k, v in value.items()):
            return None, "structured_evidence_check_failed"
        return ("struct", value, "structured_evidence", None), None
    return None, "outside_extraction_scope"


def batches(path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = pq.ParquetFile(path)
    names = ("input", "target", "primitive", "options", "scale")
    offset = 0
    for group in range(source.num_row_groups):
        size = source.metadata.row_group(group).num_rows
        seen = 0
        try:
            for batch in source.iter_batches(batch_size=2048, row_groups=[group], columns=list(names), use_threads=True):
                columns = [c.cast(pa.large_binary()).to_pylist() for c in batch.columns]
                for row in zip(*columns, strict=True):
                    yield offset + seen, row, 0
                    seen += 1
        except (pa.ArrowInvalid, OSError):
            yield offset + seen, None, size - seen
        offset += size


def path_parts(path):
    spec = FILENAME.fullmatch(path.name)
    if spec is None:
        raise ValueError(f"Unexpected shard name {path.name}")
    return spec["primitive"], int(spec["tier"])


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def hash_record(primitive, text, options):
    return digest(primitive + "\0" + normalize(text) + "\0" + (json.dumps(options, sort_keys=True) if options else ""))


def audit_job(job):
    raw, cache = job
    source_prim, tier = path_parts(raw)
    dest = cache / (raw.stem + ".jsonl")
    report = dest.with_suffix(".stats.json")
    records = dest.with_suffix(".records.jsonl.gz")
    if dest.exists() and report.exists() and records.exists():
        return json.loads(report.read_text())
    counter = Counter()
    reasons = Counter()
    accepted = Counter()
    output = dest.with_suffix(".tmp")
    import pyarrow.parquet as pq

    if source_prim == "code":
        total = pq.ParquetFile(raw).metadata.num_rows
        reasons["outside_extraction_scope_code"] = total
        counter["rows"] = total
        output.touch()
        with gzip.open(records, "wt", encoding="utf8"):
            pass
    else:
        temp_records = records.with_suffix(".tmp")
        with output.open("w", encoding="utf8") as f, gzip.open(temp_records, "wt", encoding="utf8", compresslevel=1) as spool:
            for idx, row, missing in batches(raw):
                if row is None:
                    reasons["unreadable_parquet_rows"] += missing
                    counter["rows"] += missing
                    continue
                counter["rows"] += 1
                try:
                    text, target, declared, options, scale = [(v or b"").decode("utf8") for v in row]
                except UnicodeError:
                    reasons["invalid_utf8"] += 1
                    continue
                if declared.casefold() != source_prim:
                    reasons["declared_primitive_conflict"] += 1
                    continue
                if scale:
                    counter["nonempty_source_scale"] += 1
                    if scale.casefold() != f"t{tier}":
                        counter["source_scale_disagreement"] += 1
                result, failure = clean(source_prim, tier, text, target, options)
                if failure:
                    reasons[failure] += 1
                    continue
                prim, value, evidence, choices = result
                key = hash_record(prim, text, choices)
                value_hash = digest(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False))
                print(json.dumps([key, value_hash, idx, prim, tier], separators=(",", ":")), file=f)
                record = {"id": key, "input": text, "target": value, "primitive": prim, "options": choices,
                          "original_target": target, "original_primitive": source_prim, "source_tier": f"t{tier}",
                          "source_scale": scale or None, "source_shard": raw.name, "source_row": idx,
                          "verification": evidence}
                print(json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False), file=spool)
                accepted[prim] += 1
                counter[evidence] += 1
        temp_records.replace(records)
    output.replace(dest)
    stat = {"file": raw.name, "primitive": source_prim, "source_tier": tier,
            "counts": dict(counter), "rejected": dict(reasons), "accepted": dict(accepted)}
    report.write_text(json.dumps(stat), encoding="utf8")
    return stat


def make_index(root, raw_files):
    db = sqlite3.connect(root / "index.sqlite")
    db.execute("pragma journal_mode=off")
    db.execute("pragma synchronous=off")
    db.execute("drop table if exists candidates")
    db.execute("""create table candidates(
        key text primary key, value text, file integer, row integer,
        primitive text, tier integer, conflict integer default 0, copies integer default 1
    ) without rowid""")
    stmt = """
        insert into candidates(key,value,file,row,primitive,tier) values(?,?,?,?,?,?)
        on conflict(key) do update set
            conflict=max(candidates.conflict, candidates.value != excluded.value),
            copies=candidates.copies+1
    """
    for index, path in enumerate(raw_files):
        with (root / "audit-v2" / (path.stem + ".jsonl")).open(encoding="utf8") as f:
            db.executemany(stmt, ((key, v, index, row, p, t) for key, v, row, p, t in map(json.loads, f)))
        db.commit()
    return db


def allocate(capacity, weights, size):
    remaining = min(size, sum(capacity.values()))
    counts = Counter()
    while remaining:
        active = {k: weights[k] for k in capacity if counts[k] < capacity[k]}
        weight = sum(active.values())
        ideal = {k: remaining * w / weight for k, w in active.items()}
        amounts = {k: min(capacity[k] - counts[k], math.floor(q)) for k, q in ideal.items()}
        allocated = sum(amounts.values())
        if not allocated:
            for k in sorted(ideal, key=lambda k: (-ideal[k], k))[:remaining]:
                amounts[k] = 1
            allocated = sum(amounts.values())
        counts.update(amounts)
        remaining -= allocated
    return counts


def plan(db, total):
    available = Counter()
    tiers = {}
    for category, tier, n in db.execute("""select primitive,tier,count(*) from candidates
                                          where conflict=0 group by primitive,tier"""):
        available[category] += n
        tiers.setdefault(category, {})[tier] = n
    quotas = allocate(available, PRIMITIVE_WEIGHTS, total)
    ledger = {(category, tier): count for category, cap in tiers.items()
              for tier, count in allocate(cap, dict(enumerate(TIER_WEIGHTS, 1)), quotas[category]).items()}
    # SHA-256 hexadecimal order is deterministic pseudo-random order within each stratum.
    chosen = {}
    for key, file, row, p, t in db.execute(
        "select key,file,row,primitive,tier from candidates where conflict=0 order by key"
    ):
        if ledger.get((p, t), 0):
            ledger[p, t] -= 1
            chosen.setdefault(file, {})[row] = key
    return chosen, available, quotas


def publish(root, raw_files, chosen, manifest):
    from bisect import bisect_left
    from contextlib import ExitStack
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    stage = root / "release-building-v2"
    stage.mkdir(exist_ok=True)
    out = root / "release"
    if out.exists():
        raise FileExistsError(out)
    published = Counter()
    original_tiers = Counter()
    target_modes = Counter()
    tier_moves = 0

    def write_batch(items, streams, all_rows):
        nonlocal tier_moves
        lengths = [len(enc.ids) for enc in tokenizer.encode_batch([x["input"] for x in items], add_special_tokens=False)]
        for record, length in zip(items, lengths, strict=True):
            tier = bisect_left(LIMITS, length) + 1
            record.update(tier=f"t{tier}", input_tokens=length)
            published[(record["primitive"], tier)] += 1
            original_tiers[record["source_tier"]] += 1
            target_modes[record["verification"]] += 1
            tier_moves += record["tier"] != record["source_tier"]
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            print(line, file=streams[tier])
            print(line, file=all_rows)

    with ExitStack() as stack:
        streams = {tier: stack.enter_context(gzip.open(stage / f"tier-{tier}.jsonl.gz", "wt", encoding="utf8", compresslevel=3))
                   for tier in range(1, 9)}
        all_rows = stack.enter_context(gzip.open(stage / "dataset.jsonl.gz", "wt", encoding="utf8", compresslevel=3))
        for index, selection in chosen.items():
            path = raw_files[index]
            items = []
            spool = root / "audit-v2" / (path.stem + ".records.jsonl.gz")
            with gzip.open(spool, "rt", encoding="utf8") as candidate_file:
                for record in map(json.loads, candidate_file):
                    index = record["source_row"]
                    if index not in selection:
                        continue
                    if record["id"] != selection[index]:
                        raise RuntimeError(f"Indexed source changed during publishing: {path.name}:{index}")
                    items.append(record)
                    if len(items) == 64:
                        write_batch(items, streams, all_rows)
                        items.clear()
            if items:
                write_batch(items, streams, all_rows)
    actual = sum(published.values())
    if actual != sum(len(v) for v in chosen.values()):
        raise RuntimeError("Published count differs from the selection")
    manifest.update({
        "published": actual, "verified_tier_counts": {f"t{t}": sum(n for (p, q), n in published.items() if q == t) for t in range(1, 9)},
        "verified_primitive_counts": {p: sum(n for (q, _), n in published.items() if q == p) for p in PRIMITIVE_WEIGHTS},
        "verified_tier_by_primitive": {f"{p}/t{t}": n for (p, t), n in sorted(published.items())},
        "source_tiers_selected": dict(original_tiers), "tier_reassignments": tier_moves,
        "verification_methods": dict(target_modes),
        "tier_tokenizer": {"model": "LiquidAI/LFM2-350M", "revision": TOKENIZER_REV, "special_tokens": False},
        "tier_limits": list(LIMITS),
    })
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    stage.rename(out)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


def main(root, total, workers):
    catalog = json.loads((root / "raw/catalog.json").read_text())
    files = [root / "raw" / Path(item["path"]).name for item in catalog]
    missing = [path.name for path, item in zip(files, catalog, strict=True)
               if not path.exists() or path.stat().st_size != item["size"]]
    if missing:
        raise ValueError(f"Missing or incomplete canonical shards: {missing}")
    cache = root / "audit-v2"
    cache.mkdir(exist_ok=True)
    reports = []
    # Isolate native decoder failures to their shard. Successful audits are resumable.
    def isolated(path):
        report = cache / (path.stem + ".stats.json")
        dest = cache / (path.stem + ".jsonl")
        records = dest.with_suffix(".records.jsonl.gz")
        if report.exists() and dest.exists() and records.exists():
            return json.loads(report.read_text())
        result = subprocess.run([sys.executable, "-B", __file__, str(root), "--audit-shard", str(path)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False)
        if result.returncode == 0:
            return json.loads(report.read_text())
        import pyarrow.parquet as pq

        total = pq.ParquetFile(path).metadata.num_rows
        source_prim, tier = path_parts(path)
        data = {"file": path.name, "primitive": source_prim, "source_tier": tier,
                "counts": {"rows": total}, "rejected": {"unreadable_parquet_shard": total},
                "accepted": {}, "worker_exit": result.returncode,
                "decoder_error": result.stderr.decode(errors="replace")[-500:]}
        print(f"Decoder failed on {path.name} ({result.returncode})", flush=True)
        dest.write_text("", encoding="utf8")
        with gzip.open(records, "wt", encoding="utf8"):
            pass
        report.write_text(json.dumps(data), encoding="utf8")
        return data

    with ThreadPoolExecutor(workers) as pool:
        for data in pool.map(isolated, files):
            reports.append(data)
            print("audited", len(reports), "/", len(files), data["file"], data["counts"]["rows"], flush=True)
    rejected = Counter()
    checked = Counter()
    for data in reports:
        rejected.update(data["rejected"])
        checked.update(data["counts"])
    with (root / "audit-by-shard.json").open("w", encoding="utf8") as out:
        json.dump(reports, out, indent=2)
    db = make_index(root, files)
    dedup = db.execute("select count(*),coalesce(sum(copies-1),0) from candidates where conflict=0").fetchone()
    conflicts = db.execute("select count(*),coalesce(sum(copies),0) from candidates where conflict=1").fetchone()
    chosen, available, quotas = plan(db, total)
    db.close()
    manifest = {
        "dataset": DATASET, "revision": REVISION, "source_directory": "data_compact",
        "shards": len(files), "scanned_rows": checked["rows"], "rejections_before_dedup": dict(rejected),
        "source_scale_checked": checked["nonempty_source_scale"],
        "source_scale_disagreements": checked["source_scale_disagreement"],
        "deduplicated_eligible_rows": dedup[0], "exact_duplicate_rows_removed": dedup[1],
        "conflicting_input_groups_removed": conflicts[0], "conflicting_rows_removed": conflicts[1],
        "eligible_by_primitive": dict(available), "target_records": total, "selection_by_primitive": dict(quotas),
    }
    if manifest["scanned_rows"] != sum(rejected.values()) + dedup[0] + dedup[1] + conflicts[1]:
        raise RuntimeError("Audit row counts do not reconcile")
    (root / "selection-summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("selection", json.dumps(manifest, ensure_ascii=False), flush=True)
    publish(root, files, chosen, manifest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--rows", type=int, default=200_000)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--audit-shard", type=Path, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.audit_shard:
        audit_job((args.audit_shard, args.root / "audit-v2"))
    else:
        main(args.root, args.rows, args.workers)
